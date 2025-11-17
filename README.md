# FastMCP + A2A SDK 連携デモ

FastMCP で実装した MCP サーバーと MCP クライアント、さらに a2a_sdk で実装した Weather Agent を組み合わせ、LangGraph/ChatGPT エージェントから FastMCP のツールと A2A エージェントを同時に呼び出すデモ用アプリケーションです。Podman Compose で 3 つのサービスをまとめて起動でき、Azure OpenAI を LLM バックエンドとして利用します。

## ディレクトリ構成

- `server/` – FastMCP 製 MCP サーバー。加算/減算/乗算ツールと `/health` ルートを提供。
- `client/` – LangGraph ベースの MCP クライアント。FastMCP ツールと発見した A2A Agent を LangChain の StructuredTool に変換し、Azure OpenAI (Chat Completions) から利用できるようにします。
- `a2a-weather-agent/` – a2a_sdk 製の Weather Agent。`.well-known/agent.json` でメタデータを公開し、JSON-RPC (`message/send`) で天気予報を返します。
- `podman-compose.yml` – 上記 3 つのコンテナをまとめて起動する Compose 定義。
- `.env.example` – クライアントが参照する Azure OpenAI 用環境変数のサンプル。

## コンポーネント詳細

### MCP サーバー (`server/`)

- `FastMCP()` で Starlette ベースの MCP エンドポイントを公開します。
- `/health` ルートと `add/multiply/subtract` 3 つのツールを提供します。
- `server/Dockerfile` は Python 3.11-slim をベースに `fastmcp` と `starlette` をインストールし、`python server.py` を実行します。

### A2A Weather Agent (`a2a-weather-agent/`)

- `a2a.server` 一式を利用したストリーミング Agent です。`.well-known/agent.json` でスキル (`get_weather`) や URL を公開します。
- `weather_agent.py` では `WeatherAgent` が疑似天気データを返し、`WeatherAgentExecutor` が Task イベントを生成します。自然文から都市名（英語/日本語表記・エイリアス）を推定し、LLM なしで適切な天気情報を返します。
- `A2AStarletteApplication` に `/health` ルートを追加し、ポート 9999 で待ち受けます。
- 依存関係は `a2a-sdk`, `fastapi`, `uvicorn`, `httpx`, `click` です。

### LangGraph MCP クライアント (`client/`)

- `client/client.py` は FastMCP クライアントでツール一覧を取得し、入力スキーマを Pydantic モデルに変換して LangChain の `StructuredTool` にラップします。
- `.well-known/agent.json` を巡回して A2A Agent を動的に発見し、JSON-RPC (`message/send`) でタスク結果を取得する `DynamicA2ATool` を生成します。
- LangGraph の `StateGraph` で `agent` (LLM 呼び出し) と `tools` (ツール実行) の 2 ノードを構築し、Azure OpenAI (`AzureChatOpenAI`) にバインドされた LLM から自動的に MCP/A2A ツールを呼び分けます。
- CLI は無限ループでユーザー入力を受け取り、`exit`/`quit` で終了します。

## セットアップ

### 前提

- Podman 4.x 以上と `podman-compose` (Docker Compose v2 互換 CLI)。
- もしくは Python 3.11 と `pip` (ローカル実行用)。
- Azure OpenAI (Chat Completions) のエンドポイント/デプロイメント/キーが必要です。

### 環境変数

`.env.example` をコピーして `.env` を作成し、以下の値を設定してください。

| 変数 | 説明 |
| --- | --- |
| `LLM_PROVIDER` | `azure` (既定) か `openai` を指定。|
| `AZURE_OPENAI_API_KEY` | Azure OpenAI を使う場合の API キー。|
| `AZURE_OPENAI_ENDPOINT` | 例: `https://<resource-name>.openai.azure.com/` (Azure のみ)。|
| `AZURE_OPENAI_DEPLOYMENT_NAME` | Azure で利用する ChatGPT モデルのデプロイ名。|
| `AZURE_OPENAI_API_VERSION` | Azure API バージョン。既定 `2024-02-15-preview`。|
| `OPENAI_API_KEY` | OpenAI を使う場合の API キー。|
| `OPENAI_MODEL` | 例: `gpt-4o-mini` (OpenAI のみ)。|
| `OPENAI_BASE_URL` | 任意。OpenAI 互換エンドポイント URL。未設定時は `https://api.openai.com/v1`。|
| `OPENAI_ORG` | 任意。OpenAI Organization ID。|
| `MCP_SERVER_URL` | (任意) FastMCP サーバーの URL。デフォルト `http://mcp-server:8000/mcp` |
| `A2A_DISCOVERY_URLS` | (任意) カンマ区切りの A2A Agent ベース URL。デフォルト `http://a2a-weather-agent:9999` |

`LLM_PROVIDER=openai` とした場合は Azure 系の変数は不要です（空のままで構いません）。逆に `azure` のままにする場合は OpenAI 系を設定する必要はありません。指定したプロバイダに必要な変数が揃っていなければ起動時にエラーになります。
上記の LLM 関連変数は MCP クライアントと A2A Weather Agent の双方が参照します。

### Podman Compose での実行

1. `.env` をリポジトリ直下に配置します。
2. ルートディレクトリで `podman-compose up --build` を実行します。
3. ヘルスチェック完了後、`mcp-client` コンテナが `client.py` を起動し CLI を待ち受けます。`podman attach mcp-client` で入出力を共有できます。
4. 対話を終了する場合は CLI で `exit`/`quit` を入力するか、`podman-compose down` で全コンテナを停止します。

### ローカル (非コンテナ) 実行

1. **MCP サーバー**
   ```bash
   cd server
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   python server.py
   ```
   2. **A2A Weather Agent** (別ターミナル)
      ```bash
      cd a2a-weather-agent
      python -m venv .venv && source .venv/bin/activate
      pip install -r requirements.txt
      export LLM_PROVIDER=azure  # OpenAI を使う場合は openai を指定
      export AZURE_OPENAI_API_KEY=...
      export AZURE_OPENAI_ENDPOINT=...
      export AZURE_OPENAI_DEPLOYMENT_NAME=...
      export AZURE_OPENAI_API_VERSION=2024-02-15-preview
      # OpenAI を利用する場合は代わりに OPENAI_* を設定
      python weather_agent.py --port 9999
      ```
3. **LangGraph クライアント** (別ターミナル)
   ```bash
   cd client
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   export LLM_PROVIDER=azure  # OpenAI を使う場合は openai を指定
   export AZURE_OPENAI_API_KEY=...
   export AZURE_OPENAI_ENDPOINT=...
   export AZURE_OPENAI_DEPLOYMENT_NAME=...
   export AZURE_OPENAI_API_VERSION=2024-02-15-preview
   export MCP_SERVER_URL=http://localhost:8000/mcp
   export A2A_DISCOVERY_URLS=http://localhost:9999
   python client.py
   ```
   OpenAI モデルを利用する場合は `LLM_PROVIDER=openai` を設定し、代わりに `OPENAI_API_KEY` と `OPENAI_MODEL`（必要なら `OPENAI_BASE_URL`, `OPENAI_ORG`）をエクスポートしてください。

## 典型的なフロー

1. Weather Agent が `/.well-known/agent.json` を公開し、A2A Discovery から検出されます。
2. LangGraph クライアントが FastMCP サーバーのツール一覧を取得し、LangChain StructuredTool に変換します。
3. ユーザーが CLI に質問すると、Azure OpenAI (ChatGPT) が Tool Calls を生成し、LangGraph の `tools` ノードが MCP ツールないし A2A ツールを実行します。
4. ツール結果は `ToolMessage` として LLM に戻され、最終的な応答が CLI に表示されます。

## カスタマイズのヒント

- **MCP ツールの追加**: `server/server.py` に新しい `@app.tool` 関数を追加すると、自動的にクライアントへ伝搬されます。
- **A2A Agent の拡張**: `.env` の `A2A_DISCOVERY_URLS` に新しい Agent の URL を追加すると、LangGraph クライアントが自動で StructuredTool を生成します。
- **LLM/ツール制御**: `client/client.py` の `setup_agent` 内で LangGraph の遷移ロジックや `recursion_limit` を調整できます。
- **監視**: それぞれのコンテナは `/health` エンドポイントを持つため、Podman/Compose でヘルスチェックを拡張できます。

これらのコンポーネントを基に、FastMCP と A2A SDK を組み合わせた複合エージェントの動作検証や PoC を素早く構築できます。
