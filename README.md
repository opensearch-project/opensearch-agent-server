# OpenSearch Agent Server

A multi-agent orchestration server for OpenSearch Dashboards with context-aware routing and Model Context Protocol (MCP) integration.

## Overview

OpenSearch Agent Server enables intelligent agent-based interactions within OpenSearch Dashboards by:

- **Multi-Agent Orchestration** — Routes requests to specialized agents based on context
- **OpenSearch Integration** — Connects to OpenSearch via MCP for real-time data access
- **AG-UI Protocol** — Implements OpenSearch Dashboard's agent UI protocol with SSE streaming
- **Flexible LLM Support** — Works with AWS Bedrock, Ollama, or other LLM providers
- **Production Ready** — Includes authentication, rate limiting, error recovery, and observability

## Demo
https://github.com/user-attachments/assets/d465d805-40c9-4158-8e4b-0805c675df45

## Architecture

```
OpenSearch Dashboards (AG-UI)
            ↓
    OpenSearch Agent Server
    ├── Router (context-based)
    ├── Agent Registry
    │   ├── ART Agent (strands-agents)
    │   └── Default Agent
    └── OpenSearch MCP Server
            ↓
    OpenSearch Cluster
```

## Features

- **Context-Aware Routing** — Automatically selects the appropriate agent based on request context
- **Streaming Responses** — Real-time SSE streaming for interactive user experiences
- **Tool Execution** — Agents can execute tools and visualize results in the dashboard
- **Authentication & Authorization** — JWT-based auth with configurable policies
- **Rate Limiting** — Protects backend services from overload
- **Error Recovery** — Automatic retry with exponential backoff
- **Observability** — Structured logging with request tracking

## Prerequisites

- **Python 3.12+**
- **OpenSearch 2.x** (local or remote cluster)
- **LLM Provider** (choose one):
  - AWS Bedrock (requires AWS credentials)
  - Ollama (local installation)

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/opensearch-project/opensearch-agent-server.git
   cd opensearch-agent-server
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -e .
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

## Configuration

Create a `.env` file with the following settings:

```bash
# OpenSearch Connection
OPENSEARCH_URL=https://localhost:9200
OPENSEARCH_USERNAME=admin
OPENSEARCH_PASSWORD=admin

# Authentication (set to false for local development)
AG_UI_AUTH_ENABLED=false

# CORS (allow OpenSearch Dashboards origin)
AG_UI_CORS_ORIGINS=http://localhost:5601

# LLM Provider — uncomment the section for the provider you want to use:

# Option 1: AWS Bedrock
# AWS_ACCESS_KEY_ID=your_access_key
# AWS_SECRET_ACCESS_KEY=your_secret_key
# AWS_REGION=us-east-1
# BEDROCK_MODEL=us.anthropic.claude-sonnet-4-20250514-v1:0
# BEDROCK_SMALL_MODEL=us.anthropic.claude-haiku-4-5-20251001-v1:0

# Option 2: Ollama
# OLLAMA_HOST=http://localhost:11434
# OLLAMA_MODEL=llama3
# OLLAMA_SMALL_MODEL=llama3

# Logging
AG_UI_LOG_FORMAT=human
AG_UI_LOG_LEVEL=INFO

# Optional: additional skill paths. Use your OS's PATH separator
# (`:` on macOS/Linux, `;` on Windows). If unset, the agent auto-discovers
# skills in ~/.config/opensearch-agent-server/skills/ when that directory exists.
# NOTE: setting this disables the default location — include it explicitly
# if you still want those skills loaded.
# AG_UI_SKILL_PATHS=/path/to/skills-a:/path/to/skills-b

# Optional: per-run limits (defaults shown)
# AG_UI_MAX_RUN_TIMEOUT_SECONDS=600
# AG_UI_MAX_TOOL_CALLS_PER_RUN=50
```

### Run limits

The operator, not the caller, decides how long one agent run may take and how many tools it may call. Both limits are enforced by the server for runs through `POST /runs` (AG-UI streaming) and `POST /invoke`:

| Setting | Default | Effect |
|---|---|---|
| `AG_UI_MAX_RUN_TIMEOUT_SECONDS` | `600` | Maximum wall-clock time for one run, in seconds. |
| `AG_UI_MAX_TOOL_CALLS_PER_RUN` | `50` | Maximum tool calls one run may make. |

**Run time.** `/invoke` accepts an optional `timeout` in seconds. A `timeout` above the maximum is lowered to the maximum, not rejected, so existing clients keep working; an omitted `timeout` uses the maximum. A `timeout` that is not a positive number (for example `0`, `-5`, `"600"` or `true`) returns `400`. A run that does not finish in time returns `408` from `/invoke`, and on `/runs` the stream ends with a `RUN_ERROR` event with code `RUN_TIMEOUT`. On `/invoke` the agent runs in a worker thread, so a tool call already in progress at the deadline may still finish in the background after the `408`. The existing `/runs` stream limits still apply too: `AG_UI_MAX_GENERATOR_WAIT_TIME` (default 1800s) and `AG_UI_MAX_CONSECUTIVE_TIMEOUTS` (default 1800 checks of 0.1s, so 180s without any event). Keep `AG_UI_MAX_RUN_TIMEOUT_SECONDS` below `AG_UI_MAX_GENERATOR_WAIT_TIME`, or the stream ends at the wait limit without a `RUN_TIMEOUT` event; the server logs a startup warning when it is not. ART runs can take longer than 600s; raise `AG_UI_MAX_RUN_TIMEOUT_SECONDS` for them (`.env.example` sets 1740).

**Tool calls.** When a run asks for more tool calls than the limit, the extra calls are cancelled and the agent stops instead of running until the timeout. `/invoke` returns `422` with `"error_type": "ToolCallLimitExceeded"`, and on `/runs` the stream ends with a `RUN_ERROR` event with code `TOOL_CALL_LIMIT_EXCEEDED` instead of `RUN_FINISHED`. The count covers the tool calls of the agent that handles the request. A tool that runs its own sub-agent (such as the ART hypothesis, evaluation and user-behavior agents) counts as one call, and that sub-agent's own tool calls are not counted; they are bounded by the run time limit only.

### Loading additional skills

The default agent ships with bundled skills (e.g., `ppl-reference`). You can also load skills from external open-source registries such as [`opensearch-project/opensearch-agent-skills`](https://github.com/opensearch-project/opensearch-agent-skills) without forking this repo.

Two ways to add external skills:

**1. Default location (zero config):** clone into `~/.config/opensearch-agent-server/skills/`.

```bash
git clone https://github.com/opensearch-project/opensearch-agent-skills.git \
  ~/.config/opensearch-agent-server/skills/opensearch-agent-skills
```

**2. Custom paths:** set `AG_UI_SKILL_PATHS` to one or more directories, separated like `PATH` (`:` on POSIX, `;` on Windows). When set, the default location is not scanned.

```bash
export AG_UI_SKILL_PATHS=/opt/team-skills:/opt/official-skills
```

**Verify skills loaded:**

```bash
tail -f agent-quickstart/.logs/agent-server.log | grep skill_loader
```

You should see one `skill_loader.loaded` event per skill found.

**Name collisions:** if a user skill has the same `name:` (in its `SKILL.md` frontmatter) as a bundled skill, the bundled version wins and the user version is skipped — logged as `skill_loader.duplicate` at WARN level. To override, rename your skill's `name` field to something unique.

**Trust model:** skill files become part of the system prompt the LLM sees, so loading a skill is effectively trusting its author. Only point `AG_UI_SKILL_PATHS` at directories you control. The default `~/.config/opensearch-agent-server/skills/` is per-user and fine for single-user setups, but is inappropriate on shared or multi-tenant hosts — on those deployments, use an operator-controlled directory that end users cannot write to.

## Quick Start

```bash
./scripts/quickstart.sh
```

This clones, builds, and starts everything in one command:

1. Clones [search-relevance](https://github.com/opensearch-project/search-relevance) and [OpenSearch Dashboards](https://github.com/opensearch-project/OpenSearch-Dashboards) (with the [dashboards-search-relevance](https://github.com/opensearch-project/dashboards-search-relevance) plugin)
2. Bootstraps OSD and starts OpenSearch via `./gradlew run`
3. Starts MCP Server (port 3001), OSD (port 5601), and Agent Server (port 8001)
4. Creates a workspace with a local data source and loads demo data
5. Runs a smoke test against all services

**Prerequisites:** Java 21+, Node.js 20+, Python 3.12+, [uv](https://astral.sh/uv), yarn, jq, curl

**Access the Chat:** Open http://localhost:5601 and click the chat icon in the header.

## PyPI Installation

If you already have an OpenSearch cluster running and don't need the full quickstart setup, you can install and run the agent server directly from PyPI:

```bash
pip install opensearch-agent-server
```

Configure your environment:

```bash
export OPENSEARCH_URL=https://localhost:9200
export OPENSEARCH_USERNAME=admin
export OPENSEARCH_PASSWORD=admin
export AG_UI_AUTH_ENABLED=false
```

Start the agent server and MCP server together:

```bash
opensearch-agent-server --with-mcp
```

This starts both the OpenSearch MCP Server (port 3001) and the Agent Server (port 8001) in a single process. Both stop together on `Ctrl+C`.

```bash
# Verify
curl http://localhost:8001/health    # {"status": "ok"}
curl http://localhost:8001/agents    # list registered agents
```

You can also customize the MCP server port and config:

```bash
opensearch-agent-server --with-mcp --mcp-port 3002 --mcp-config ./custom_mcp.yml
```

### Manual Setup

To run each component separately:

**Terminal 1 - OpenSearch**
```bash
# Start OpenSearch on port 9200
docker run -d -p 9200:9200 -p 9600:9600 \
  -e "discovery.type=single-node" \
  -e "OPENSEARCH_INITIAL_ADMIN_PASSWORD=Admin1234!" \
  opensearchproject/opensearch:latest

# Verify
curl http://localhost:9200 -u admin:Admin1234!
```

**Terminal 2 - Agent Server**
```bash
cd opensearch-agent-server
cp .env.example .env
# Edit .env with your settings
source .venv/bin/activate
python run_server.py

# Server starts on http://localhost:8001
```

**Terminal 3 - OpenSearch Dashboards**
```bash
cd OpenSearch-Dashboards
# Ensure config/opensearch_dashboards.yml has chat.agUiUrl configured
yarn start --no-base-path

# Dashboard opens on http://localhost:5601
```

**Access the Chat**
- Open http://localhost:5601
- Click the chat icon in the top-right header
- Start asking questions about your data!

## Usage

### Start the Server

```bash
python run_server.py
```

Or using uvicorn directly:

```bash
uvicorn server.ag_ui_app:app --host 0.0.0.0 --port 8001
```

The server will start on `http://localhost:8001`

### Verify Installation

```bash
# Check server health
curl http://localhost:8001/health

# List available agents
curl http://localhost:8001/agents

# Test agent interaction (requires OpenSearch running)
curl -X POST http://localhost:8001/runs \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Show me recent logs",
    "context": [{"appId": "discover"}]
  }'
```

### Integration with OpenSearch Dashboards

1. **Start OpenSearch** (port 9200)
   ```bash
   # Using Docker
   docker run -d -p 9200:9200 -p 9600:9600 \
     -e "discovery.type=single-node" \
     -e "OPENSEARCH_INITIAL_ADMIN_PASSWORD=Admin1234!" \
     opensearchproject/opensearch:latest

   # Or use your local OpenSearch installation
   ```

2. **Start OpenSearch Agent Server** (port 8001)
   ```bash
   cd opensearch-agent-server
   source .venv/bin/activate
   python run_server.py
   ```

3. **Configure OpenSearch Dashboards**

   Edit `config/opensearch_dashboards.yml`:

   ```yaml
   # OpenSearch connection
   opensearch.hosts: ["http://localhost:9200"]
   opensearch.ssl.verificationMode: none

   # Enable new UI header (required for chat button)
   uiSettings:
     overrides:
       "home:useNewHomePage": true

   # Enable context provider (sends page context to agent)
   contextProvider:
     enabled: true

   # Enable chat with opensearch agent server
   chat:
     enabled: true
     agUiUrl: "http://localhost:8001/runs"
   ```

4. **Start OpenSearch Dashboards** (port 5601)
   ```bash
   cd OpenSearch-Dashboards
   yarn start --no-base-path
   ```

5. **Access the Chat Interface**
   - Open http://localhost:5601 in your browser
   - Look for the chat icon in the top-right header
   - Click to open the assistant panel
   - Start chatting with your data!

## Development

### Install Development Dependencies

```bash
pip install -e ".[dev]"
```

### Run Tests

```bash
pytest
```

### Code Formatting

```bash
ruff format .
ruff check .
```

### Project Structure

```
opensearch-agent-server/
├── src/
│   ├── agents/                    # Agent implementations
│   │   ├── art/                   # ART (Search Relevance Testing) agent
│   │   │   ├── art_agent.py       # ART orchestrator agent
│   │   │   └── specialized_agents.py  # Hypothesis, evaluation, UBI sub-agents
│   │   ├── base.py                # Agent protocol / base types
│   │   └── default_agent.py       # General OpenSearch assistant
│   ├── orchestrator/              # Routing and registry
│   │   ├── router.py              # Context-based routing
│   │   └── registry.py            # Agent registry
│   ├── server/                    # FastAPI application
│   │   ├── ag_ui_app.py           # Main FastAPI app and lifespan
│   │   ├── cli.py                 # CLI entry point (opensearch-agent-server command)
│   │   ├── agent_orchestrator.py  # Orchestrator: routes requests to agents
│   │   ├── run_routes.py          # AG-UI protocol endpoints
│   │   ├── config.py              # Configuration management
│   │   └── ...                    # Middleware, auth, rate limiting, etc.
│   ├── tools/                     # Agent tools (local computation)
│   │   └── art/                   # ART-specific tools
│   │       └── experiment_tools.py  # Experiment results aggregation
│   └── utils/                     # Shared utilities
│       ├── mcp_connection.py      # OpenSearch MCP client
│       ├── logging_helpers.py     # Structured logging
│       ├── monitored_tool.py      # Tool instrumentation wrapper
│       └── ...                    # Persistence, activity monitor, etc.
├── tests/
│   ├── helpers/                   # Shared test helpers
│   ├── integration/               # Integration tests
│   └── unit/                      # Unit tests
├── run_server.py                  # Entry point
├── pyproject.toml                 # Project metadata and dependencies
└── .env.example                   # Environment template
```

## API Endpoints

### Health Check
```
GET /health
```
Returns server health status.

### List Agents
```
GET /agents
```
Returns available agents and their capabilities.

### Create Run (AG-UI Protocol)
```
POST /runs
```
Creates a new agent run with streaming responses via SSE.

### Get Run Status
```
GET /runs/{run_id}
```
Returns the status of a specific run.

## Troubleshooting

### OpenSearch Connection Issues

- Verify OpenSearch is running: `curl http://localhost:9200`
- Check credentials in `.env`
- Disable SSL verification for local development

### LLM Provider Issues

- **AWS Bedrock**: Ensure AWS credentials are configured
- **Ollama**: Verify Ollama is running: `ollama list`

### Port Conflicts

If port 8001 is in use, modify the startup command:
```bash
uvicorn server.ag_ui_app:app --host 0.0.0.0 --port 8002
```

## Contributing

Contributions are welcome! Check out our:

- [Contributing Guidelines](CONTRIBUTING.md) — how to report bugs, request features, and submit pull requests
- [Developer Guide](DEVELOPER_GUIDE.md) — how to set up your environment and add a new agent

## License

This project is licensed under the Apache License 2.0 - see the LICENSE file for details.

## Acknowledgments

- Built with [strands-agents](https://github.com/anthropics/strands-agents) for multi-agent orchestration
- Implements [AG-UI Protocol](https://github.com/opensearch-project/ag-ui-protocol) for OpenSearch Dashboards
- Uses [Model Context Protocol (MCP)](https://github.com/modelcontextprotocol) for OpenSearch integration
