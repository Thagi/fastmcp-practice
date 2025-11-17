import asyncio
import json
import os
import sys
from typing import Annotated, TypedDict, Literal, Any
from fastmcp import Client
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
import httpx
import uuid

def _normalize_provider(value: str | None) -> str:
    if not value:
        return "azure"
    provider = value.strip().strip('"').strip("'").lower()
    return provider or "azure"


DEFAULT_A2A_DISCOVERY_URL = "http://a2a-weather-agent:9999"


def _parse_discovery_urls(raw: str | None) -> list[str]:
    if not raw:
        return [DEFAULT_A2A_DISCOVERY_URL]
    urls = [entry.strip() for entry in raw.split(",")]
    return [url for url in urls if url]


def _format_for_console(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except TypeError:
        return str(value)


def log_tool_invocation(tool_name: str, tool_args: dict[str, Any], result: Any) -> None:
    print("\n=== Tool Invocation ===")
    print(f"Tool: {tool_name}")
    print("Arguments:")
    print(_format_for_console(tool_args))
    print("Result:")
    print(_format_for_console(result))
    print("=== End Tool Invocation ===\n")


LLM_PROVIDER = _normalize_provider(os.getenv("LLM_PROVIDER"))

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_ORG = os.getenv("OPENAI_ORG")

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8000/mcp")
A2A_DISCOVERY_URLS = _parse_discovery_urls(os.getenv("A2A_DISCOVERY_URLS"))

def require_env(vars_to_check: dict[str, str | None]):
    missing = [name for name, value in vars_to_check.items() if not value]
    if missing:
        print(f"Error: Missing required environment variables: {', '.join(missing)}")
        sys.exit(1)


def build_azure_llm():
    require_env(
        {
            "AZURE_OPENAI_API_KEY": AZURE_OPENAI_API_KEY,
            "AZURE_OPENAI_ENDPOINT": AZURE_OPENAI_ENDPOINT,
            "AZURE_OPENAI_DEPLOYMENT_NAME": AZURE_OPENAI_DEPLOYMENT_NAME,
        }
    )
    return AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        azure_deployment=AZURE_OPENAI_DEPLOYMENT_NAME,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
        temperature=0,
    )


def build_openai_llm():
    require_env(
        {
            "OPENAI_API_KEY": OPENAI_API_KEY,
            "OPENAI_MODEL": OPENAI_MODEL,
        }
    )
    kwargs = {
        "model": OPENAI_MODEL,
        "temperature": 0,
        "api_key": OPENAI_API_KEY,
    }
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    if OPENAI_ORG:
        kwargs["organization"] = OPENAI_ORG
    return ChatOpenAI(**kwargs)


if LLM_PROVIDER in {"azure", "azure-openai"}:
    ACTIVE_LLM_PROVIDER = "azure"
    require_env(
        {
            "AZURE_OPENAI_API_KEY": AZURE_OPENAI_API_KEY,
            "AZURE_OPENAI_ENDPOINT": AZURE_OPENAI_ENDPOINT,
            "AZURE_OPENAI_DEPLOYMENT_NAME": AZURE_OPENAI_DEPLOYMENT_NAME,
        }
    )
elif LLM_PROVIDER == "openai":
    ACTIVE_LLM_PROVIDER = "openai"
    require_env(
        {
            "OPENAI_API_KEY": OPENAI_API_KEY,
            "OPENAI_MODEL": OPENAI_MODEL,
        }
    )
else:
    print("Error: LLM_PROVIDER must be either 'azure' or 'openai'.")
    sys.exit(1)

class State(TypedDict):
    messages: Annotated[list, add_messages]

class A2AAgentInfo:
    def __init__(self, url: str, agent_card: dict):
        self.url = url
        self.agent_card = agent_card
        self.name = agent_card.get("name", "Unknown Agent")
        self.description = agent_card.get("description", "No description available.")
        self.skills = agent_card.get("skills", [])
    
class DynamicA2ATool:
    """A2Aエージェントを動的に呼び出すツール"""

    def __init__(self, agent_info: A2AAgentInfo):
        self.agent_info = agent_info
        self.url = agent_info.url

        if agent_info.skills:
            skill = agent_info.skills[0]
            self.name = f"a2a_{skill.get('id', 'unknown').replace(' ', '_').lower()}"
            self.description = f"{agent_info.name}: {skill.get('description', agent_info.description)}"
        else:
            self.name = f"a2a_{agent_info.name.replace(' ', '_').lower()}"
            self.description = f"{agent_info.name}: {agent_info.description}"

    @staticmethod
    def _extract_text_from_parts(parts: Any) -> str | None:
        if not parts:
            return None
        for part in parts:
            if isinstance(part, dict):
                text_value = part.get("text")
            else:
                text_value = getattr(part, "text", None)
            if text_value:
                return text_value
        return None

    @staticmethod
    def _extract_first_text(result: dict[str, Any] | None) -> str | None:
        if not isinstance(result, dict):
            return None

        artifacts = result.get("artifacts") or []
        for artifact in artifacts:
            text_value = DynamicA2ATool._extract_text_from_parts(artifact.get("parts"))
            if text_value:
                return text_value

        status = result.get("status") or {}
        message = status.get("message") if isinstance(status, dict) else {}
        return DynamicA2ATool._extract_text_from_parts(
            message.get("parts") if isinstance(message, dict) else []
        )

    @staticmethod
    def _build_payload(query: str) -> dict[str, Any]:
        request_id = str(uuid.uuid4())
        message_id = str(uuid.uuid4())
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "message/send",
            "params": {
                "message": {
                    "messageId": message_id,
                    "role": "user",
                    "parts": [
                        {
                            "kind": "text",
                            "text": query,
                        }
                    ],
                }
            },
        }

    async def ainvoke(self, query: str) -> str:
        """A2Aエージェントを呼び出す（JSON-RPC形式）"""
        payload = self._build_payload(query)
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                print(f"    Sending request to A2A agent at {self.url} with payload: {payload}")
                response = await client.post(
                    self.url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
                print(f"    Received response from A2A agent: {response.text}")
                response.raise_for_status()

                try:
                    data = response.json()
                except ValueError:
                    print("    Invalid JSON payload returned by A2A agent.")
                    return "Invalid JSON payload from A2A agent."

                print(f"    Parsed JSON response: {data}")

                error_info = data.get("error")
                if error_info:
                    error_message = error_info.get("message", "Unknown error")
                    print(f"    Error from A2A agent: {error_message}")
                    return f"Error from A2A agent: {error_message}"

                result = data.get("result") or {}
                if isinstance(result, dict) and result.get("kind") == "task":
                    print(f"    Task received, ID: {result.get('id')}")
                text_value = self._extract_first_text(result)
                if text_value:
                    print(f"    Extracted response text: {text_value}")
                    return text_value

                print("    No valid response content found.")
                return "No valid response from A2A agent."

        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response else "unknown"
            print(f"    HTTP error {status_code} from A2A agent: {exc}")
            return f"HTTP error {status_code} from A2A agent."
        except Exception as exc:
            print(f"    Exception while calling A2A agent: {exc}")
            import traceback

            traceback.print_exc()
            return f"Exception while calling A2A agent: {exc}"

class MCPToolWrapper:
    def __init__(self, client, tool_name, tool_description, input_schema):
        self.client = client
        self.name = tool_name
        self.description = tool_description
        self.args_schema = input_schema
    
    async def ainvoke(self, input_data):
        payload = input_data or {}
        response = await self.client.call_tool(self.name, payload)

        if isinstance(response, str):
            return response

        content = getattr(response, "content", None) or []
        if content:
            first_part = content[0]
            text_value = getattr(first_part, "text", None)
            if text_value:
                return text_value
            if isinstance(first_part, dict):
                text_value = first_part.get("text")
                if text_value:
                    return text_value

        return str(response)

def create_langchain_tool(client, mcp_tool):
    """FastMCPのツールをLangChainのツールに変換する"""
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field, create_model

    wrapper = MCPToolWrapper(
        client=client,
        tool_name=mcp_tool.name,
        tool_description=mcp_tool.description,
        input_schema=getattr(mcp_tool, "input_schema", None) or getattr(mcp_tool, "inputSchema", {})
    )

    input_schema = getattr(mcp_tool, "input_schema", None) or getattr(mcp_tool, "inputSchema", {}) or {}
    properties = input_schema.get("properties", {})
    required = input_schema.get("required", [])

    fields = {}
    for prop_name, prop_info in properties.items():
        schema_type = prop_info.get("type", "string")
        if schema_type == "integer":
            field_type = int
        elif schema_type == "number":
            field_type = float
        elif schema_type == "boolean":
            field_type = bool
        else:
            field_type = str
        is_required = prop_name in required
        default = ... if is_required else prop_info.get("default")
        description = prop_info.get("description") or prop_info.get("title", "")
        fields[prop_name] = (field_type, Field(default, description=description))

    if fields:
        ArgSchema = create_model(f"{mcp_tool.name}Args", **fields)
    else:
        class ArgSchema(BaseModel):
            pass

    async def tool_coroutine(**kwargs):
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in {"args", "config"}}
        return await wrapper.ainvoke(filtered_kwargs)
    
    return StructuredTool(
        name=mcp_tool.name,
        description=mcp_tool.description,
        func=lambda **kwargs: asyncio.run(tool_coroutine(**kwargs)),
        coroutine=tool_coroutine,
        args_schema=ArgSchema
    )

def create_a2a_tool(a2a_tool):
    """A2AエージェントツールをLangChainのツールに変換する"""
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class A2AQueryArgs(BaseModel):
        query: str = Field(..., description="The query to send to the A2A agent.")

    async def tool_coroutine(query: str):
        return await a2a_tool.ainvoke(query)
    
    return StructuredTool(
        name=a2a_tool.name,
        description=a2a_tool.description,
        func=lambda query: asyncio.run(tool_coroutine(query)),
        coroutine=tool_coroutine,
        args_schema=A2AQueryArgs
    )

async def discover_a2a_agents(urls: list[str]) -> list[A2AAgentInfo]:
    """A2Aエージェントを発見する"""
    agents = []

    for url in urls:
        url = url.strip()
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                agent_card_url = f"{url}/.well-known/agent.json"
                response = await client.get(agent_card_url)

                if response.status_code == 200:
                    agent_card = response.json()
                    agent_info = A2AAgentInfo(url=url, agent_card=agent_card)
                    agents.append(agent_info)
                    print(f"Discovered A2A agent: {agent_info.name} at {url}")
                    print(f"  Description: {agent_info.description}")
                    if agent_info.skills:
                        print(f"  Skills: {[skill.get('id') for skill in agent_info.skills]}")
                else:
                    print(f"Failed to fetch agent card from {agent_card_url}: HTTP {response.status_code}")
        except Exception as e:
            print(f"Error discovering A2A agent at {url}: {e}")
    
    return agents

async def setup_agent(mcp_client):
    """LangGraphエージェントをセットアップする"""

    mcp_tools = await mcp_client.list_tools()
    print(f"Discovered {len(mcp_tools)} MCP tools.")
    for tool in mcp_tools:
        print(f"  MCP Tool: {tool.name} - {tool.description}")
    
    print("Discovering A2A agents...")
    a2a_agents = await discover_a2a_agents(A2A_DISCOVERY_URLS)
    if not a2a_agents:
        print("No A2A agents discovered.")
    else:
        print(f"Discovered {len(a2a_agents)} A2A agents.")
    
    tools = [create_langchain_tool(mcp_client, tool) for tool in mcp_tools]

    for agent_info in a2a_agents:
        a2a_tool = DynamicA2ATool(agent_info)
        tools.append(create_a2a_tool(a2a_tool))
    print()

    if ACTIVE_LLM_PROVIDER == "azure":
        print(f"Connecting to Azure OpenAI at {AZURE_OPENAI_ENDPOINT}...")
        print(f"Using deployment: {AZURE_OPENAI_DEPLOYMENT_NAME}")
        print()

        llm = build_azure_llm()
    else:
        effective_base_url = OPENAI_BASE_URL or "https://api.openai.com/v1"
        print(f"Connecting to OpenAI at {effective_base_url}...")
        print(f"Using model: {OPENAI_MODEL}")
        if OPENAI_ORG:
            print(f"Using organization: {OPENAI_ORG}")
        print()

        llm = build_openai_llm()

    llm_with_tools = llm.bind_tools(tools)
    tool_registry = {tool.name: tool for tool in tools}

    def call_model(state: State) -> State:
        """LLMを呼び出してツールを利用するか応答を生成"""
        messages = state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def should_continue(state: State) -> Literal["tools", "end"]:
        """ツールを呼び出すべきか、終了すべきか判断"""
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return "end"
    
    async def call_tools(state: State) -> State:
        """ツール呼び出しを処理する"""
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", []) or []

        tool_messages = []
        for tool_call in tool_calls:
            tool_name = getattr(tool_call, "name", None)
            tool_args = getattr(tool_call, "args", None)
            tool_call_id = getattr(tool_call, "id", None)

            if tool_name is None and isinstance(tool_call, dict):
                tool_name = tool_call.get("name")
                tool_args = tool_args or tool_call.get("args")
                tool_call_id = tool_call_id or tool_call.get("id")

            if not tool_name:
                print("Tool call skipped because no name was provided.")
                continue

            tool_args = tool_args or {}
            if not isinstance(tool_args, dict):
                tool_args = {"input": tool_args}

            result = f"Tool {tool_name} not found."
            tool = tool_registry.get(tool_name)
            if tool:
                try:
                    result = await tool.ainvoke(tool_args)
                except Exception as exc:
                    result = f"Error invoking {tool_name}: {exc}"

            log_tool_invocation(tool_name, tool_args, result)

            normalized_tool_call_id = str(tool_call_id) if tool_call_id else ""
            tool_messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=normalized_tool_call_id
                )
            )
        
        return {"messages": tool_messages}
    
    workflow = StateGraph(State)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", call_tools)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent", 
        should_continue, 
        {
            "tools": "tools",
            "end": END
        }
    )
    workflow.add_edge("tools", "agent")

    app = workflow.compile()
    return app

async def main():
    print(f"Connecting to FastMCP server at {MCP_SERVER_URL}...")
    mcp_client = Client(MCP_SERVER_URL)

    async with mcp_client:
        print("Connected to FastMCP server.")

        agent = await setup_agent(mcp_client)

        print("LangGraph agent is ready. You can start chatting now!")

        while True:
            try:
                user_input = input("You: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["exit", "quit"]:
                    print("Exiting...")
                    break

                print("Processing...")

                state = await agent.ainvoke(
                    {"messages": [HumanMessage(content=user_input)]},
                    {"recursion_limit": 10}
                )
                
                final_message = state["messages"][-1]
                print(f"Agent: {final_message.content}")
            
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
