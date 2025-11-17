import asyncio
import difflib
import json
import os
import random
import re
import unicodedata
from typing import Any, AsyncIterable, Tuple

import click
import uvicorn

from a2a.server.apps import A2AStarletteApplication
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCard,
    AgentCapabilities,
    AgentSkill,
    TaskArtifactUpdateEvent,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from a2a.utils import (
    new_agent_text_message,
    new_task,
    new_text_artifact,
)

from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from starlette.routing import Route
from starlette.responses import JSONResponse


def _normalize_provider(value: str | None) -> str:
    if not value:
        return "azure"
    provider = value.strip().strip('"').strip("'").lower()
    return provider or "azure"


LLM_PROVIDER = _normalize_provider(os.getenv("LLM_PROVIDER"))

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_ORG = os.getenv("OPENAI_ORG")


def require_env(vars_to_check: dict[str, str | None]) -> None:
    missing = [name for name, value in vars_to_check.items() if not value]
    if missing:
        raise RuntimeError(
            f"WeatherAgent is missing required environment variables: {', '.join(missing)}"
        )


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
        "api_key": OPENAI_API_KEY,
        "temperature": 0,
    }
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    if OPENAI_ORG:
        kwargs["organization"] = OPENAI_ORG
    return ChatOpenAI(**kwargs)


if LLM_PROVIDER in {"azure", "azure-openai"}:
    SELECTED_LLM_PROVIDER = "azure"
    require_env(
        {
            "AZURE_OPENAI_API_KEY": AZURE_OPENAI_API_KEY,
            "AZURE_OPENAI_ENDPOINT": AZURE_OPENAI_ENDPOINT,
            "AZURE_OPENAI_DEPLOYMENT_NAME": AZURE_OPENAI_DEPLOYMENT_NAME,
        }
    )
elif LLM_PROVIDER == "openai":
    SELECTED_LLM_PROVIDER = "openai"
    require_env(
        {
            "OPENAI_API_KEY": OPENAI_API_KEY,
            "OPENAI_MODEL": OPENAI_MODEL,
        }
    )
else:
    raise RuntimeError("WeatherAgent: LLM_PROVIDER must be either 'azure' or 'openai'.")


def create_llm():
    if SELECTED_LLM_PROVIDER == "azure":
        return build_azure_llm()
    return build_openai_llm()


LLM = create_llm()

def normalize_city_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).lower()
    cleaned = re.sub(r"[^\w\s]", " ", normalized)
    cleaned = cleaned.replace("_", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


# デモ用の天気情報データ
WEATHER_DATA_SOURCE = {
    "New York": "Sunny, 25°C",
    "Los Angeles": "Cloudy, 22°C",
    "Chicago": "Rainy, 18°C",
    "Houston": "Sunny, 30°C",
    "Phoenix": "Hot, 35°C",
    "Tokyo": "Cloudy, 20°C",
    "Osaka": "Rainy, 19°C",
    "Kyoto": "Sunny, 21°C",
}

WEATHER_FORECASTS = {
    normalize_city_key(city): forecast for city, forecast in WEATHER_DATA_SOURCE.items()
}
CITY_KEY_TO_DISPLAY = {
    normalize_city_key(city): city for city in WEATHER_DATA_SOURCE.keys()
}
SUPPORTED_CITY_NAMES = tuple(WEATHER_DATA_SOURCE.keys())
WEATHER_EMOJI = ["☀️", "🌤️", "🌧️", "⛅", "🌩️", "❄️"]

CITY_ALIASES = {
    "nyc": "New York",
    "new york city": "New York",
    "la": "Los Angeles",
    "l.a.": "Los Angeles",
    "los angeles": "Los Angeles",
    "chi town": "Chicago",
    "chitown": "Chicago",
    "hou": "Houston",
    "phx": "Phoenix",
    "tokyo": "Tokyo",
    "東京": "Tokyo",
    "osaka": "Osaka",
    "大阪": "Osaka",
    "kyoto": "Kyoto",
    "京都": "Kyoto",
}
ALIAS_TO_KEY = {
    normalize_city_key(alias): normalize_city_key(target)
    for alias, target in CITY_ALIASES.items()
}


def message_to_text(message) -> str:
    if not message:
        return ""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text_value = block.get("text")
                if text_value:
                    parts.append(text_value)
        return "\n".join(parts)
    return str(content)


def _generate_candidate_chunks(normalized_query: str) -> list[str]:
    tokens = normalized_query.split()
    if not tokens:
        return []
    max_window = min(3, len(tokens))
    chunks: list[str] = []
    for size in range(max_window, 0, -1):
        for start in range(len(tokens) - size + 1):
            chunk = " ".join(tokens[start : start + size])
            chunks.append(chunk)
    if normalized_query not in chunks:
        chunks.append(normalized_query)
    return chunks


def detect_city_from_query(query: str) -> Tuple[str | None, str | None]:
    normalized_query = normalize_city_key(query)
    if not normalized_query:
        return None, None

    candidates = _generate_candidate_chunks(normalized_query)
    seen = set()

    for chunk in candidates:
        if chunk in seen:
            continue
        seen.add(chunk)

        resolved_key = None
        if chunk in ALIAS_TO_KEY:
            resolved_key = ALIAS_TO_KEY[chunk]
        elif chunk in CITY_KEY_TO_DISPLAY:
            resolved_key = chunk

        if resolved_key and resolved_key in CITY_KEY_TO_DISPLAY:
            return resolved_key, CITY_KEY_TO_DISPLAY[resolved_key]

    for key, display_name in CITY_KEY_TO_DISPLAY.items():
        if f" {key} " in f" {normalized_query} ":
            return key, display_name

    city_keys = list(CITY_KEY_TO_DISPLAY.keys())
    for chunk in candidates:
        match = difflib.get_close_matches(chunk, city_keys, n=1, cutoff=0.75)
        if match:
            matched_key = match[0]
            return matched_key, CITY_KEY_TO_DISPLAY[matched_key]

    return None, None

# 1. Agent Logic
class WeatherAgent:
    """LLM を用いて都市名を判断し、ダミー天気を返すエージェント"""

    SUPPORTED_CONTENT_TYPE = ["text/plain", "text"]

    def __init__(self, llm):
        self.llm = llm

    async def stream(self, query: str, session_id: str) -> AsyncIterable[dict[str, Any]]:
        """
        天気予報をストリーミングで返す
        """
        yield {
            "is_task_complete": False,
            "require_user_input": False,
            "content": "Analyzing your request...",
        }
        await asyncio.sleep(0.5)

        normalized_city, display_city = await self.identify_city(query)
        weather_info = WEATHER_FORECASTS.get(normalized_city or "")

        if normalized_city and weather_info:
            emoji = random.choice(WEATHER_EMOJI)
            response_text = (
                f"The current weather in {display_city} is: {weather_info} {emoji}"
            )
        else:
            supported_cities = ", ".join(SUPPORTED_CITY_NAMES)
            response_text = (
                "I couldn't determine a supported city from your request. "
                f"Please ask about one of: {supported_cities}."
            )
        
        yield {
            "is_task_complete": True,
            "require_user_input": False,
            "content": response_text,
        }

    async def identify_city(self, query: str) -> Tuple[str | None, str | None]:
        llm_key, llm_display = await self._identify_city_with_llm(query)
        if llm_key:
            return llm_key, llm_display
        return detect_city_from_query(query)

    async def _identify_city_with_llm(self, query: str) -> Tuple[str | None, str | None]:
        supported = ", ".join(SUPPORTED_CITY_NAMES)
        system_prompt = (
            "You map user weather requests to one canonical city. "
            f"Supported cities: {supported}. "
            "Respond ONLY with JSON like {\"city\": \"Tokyo\"}. "
            "If none apply, respond with {\"city\": \"unknown\"}."
        )
        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=query),
                ]
            )
        except Exception as exc:
            print(f"LLM city identification failed: {exc}")
            return None, None

        text = message_to_text(response).strip()
        if not text:
            return None, None

        json_payload = text
        if "{" in text and "}" in text:
            start = text.index("{")
            end = text.rindex("}") + 1
            json_payload = text[start:end]

        try:
            data = json.loads(json_payload)
        except json.JSONDecodeError:
            return None, None

        city_value = data.get("city") or data.get("city_name")
        if not city_value:
            return None, None

        normalized = normalize_city_key(city_value)
        if normalized in {"", "unknown", "none", "n/a"}:
            return None, None

        if normalized in CITY_KEY_TO_DISPLAY:
            return normalized, CITY_KEY_TO_DISPLAY[normalized]

        if normalized in ALIAS_TO_KEY:
            resolved = ALIAS_TO_KEY[normalized]
            return resolved, CITY_KEY_TO_DISPLAY[resolved]

        return None, None

# 2. Agent Executor
class WeatherAgentExecutor(AgentExecutor):
    """
    A2Aサーバーと連携するエージェントエグゼキュータ
    """

    def __init__(self, llm):
        self.agent = WeatherAgent(llm)
    
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        query = context.get_user_input()
        if not query:
            raise ValueError("WeatherAgentExecutor requires a user query.")
        task = context.current_task

        if not context.message:
            raise Exception("No user message found in context.")
        
        if not task:
            task = new_task(context.message)
            await event_queue.enqueue_event(task)
        
        context_id = task.context_id

        async for event in self.agent.stream(query, context_id):
            if event["is_task_complete"]:
                await event_queue.enqueue_event(
                    TaskArtifactUpdateEvent(
                        taskId=task.id,
                        contextId=context_id,
                        artifact=new_text_artifact(
                            name="weather_result",
                            description="Weather forecast result",
                            text=event["content"],
                        ),
                        append=False,
                        lastChunk=True,
                    )
                )
                await event_queue.enqueue_event(
                    TaskStatusUpdateEvent(
                        taskId=task.id,
                        contextId=context_id,
                        status=TaskStatus(state=TaskState.completed),
                        final=True,
                    )
                )
            elif event["require_user_input"]:
                await event_queue.enqueue_event(
                    TaskStatusUpdateEvent(
                        taskId=task.id,
                        contextId=context_id,
                        status=TaskStatus(
                            state=TaskState.input_required,
                            message=new_agent_text_message(
                                event["content"],
                                context_id,
                                task.id,
                            )
                        ),
                        final=True,
                    )
                )
            else:
                await event_queue.enqueue_event(
                    TaskStatusUpdateEvent(
                        taskId=task.id,
                        contextId=context_id,
                        status=TaskStatus(
                            state=TaskState.working,
                            message=new_agent_text_message(
                                event["content"],
                                context_id,
                                task.id,
                            ),
                        ),
                        final=False,
                    )
                )
    
    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("Cancellation not implemented for WeatherAgentExecutor.")

# 3. Server Setup
async def health_check(request):
    return JSONResponse({"status": "ok"})

def build_agent_card(host: str, port: int) -> AgentCard:
    """エージェントのメタデータであるAgentCardを構築する"""
    return AgentCard(
        name="WeatherAgent",
        description="Provides weather forecasts for specified cities.",
        url=f"http://{host}:{port}/",
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=True, pushNotifications=False),
        defaultInputModes=WeatherAgent.SUPPORTED_CONTENT_TYPE,
        defaultOutputModes=WeatherAgent.SUPPORTED_CONTENT_TYPE,
        skills=[
            AgentSkill(
                id="get_weather",
                name="Get Weather Forecast",
                description="Fetches the current weather forecast for a given city.",
                tags=["weather", "forecast"],
                examples=[
                    "What's the weather like in New York?",
                    "Give me the weather forecast for Los Angeles.",
                    "How's the weather in Chicago today?",
                ]
            )
        ]
    )

@click.command()
@click.option("--host", "host", default="0.0.0.0", help="Server host")
@click.option("--port", "port", default=9999, help="Server port")
def main(host: str, port: int):
    print("Starting A2A Weather Agent server...")
    print(f"Server is running at http://{host}:{port}/")
    print(f"Agent Card URL: http://{host}:{port}/.well-known/agent.json")
    
    handler = DefaultRequestHandler(
        task_store=InMemoryTaskStore(),
        agent_executor=WeatherAgentExecutor(LLM),
    )

    server = A2AStarletteApplication(
        agent_card=build_agent_card(host, port),
        http_handler=handler,
    )

    app = server.build()
    app.routes.append(Route("/health", endpoint=health_check, methods=["GET"]))
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    main()
