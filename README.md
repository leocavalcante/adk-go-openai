# ADK Go + OpenAI-compatible Model Example

This project demonstrates how to use Google's Agent Development Kit (ADK) for Go with an OpenAI-compatible API. In this example, we connect to a LiteLLM proxy that provides access to various models through the OpenAI API format.

## Overview

- **`openai/openai.go`**: Custom `model.LLM` implementation that wraps the official OpenAI Go SDK to work with any OpenAI-compatible endpoint
- **`agent.go`**: Main entrypoint that creates a simple greeting agent using ADK Go
- **`.env`**: Configuration file with API credentials and base URL

## Features

- Works with any OpenAI-compatible API (LiteLLM, Ollama, LocalAI, etc.)
- Full ADK launcher integration (console and web UI modes)
- Conversation history support
- Tool calling support (function declarations)
- Non-streaming mode (streaming yields single response)

## Prerequisites

- Go 1.22 or later
- Access to an OpenAI-compatible API endpoint

## Setup

1. Configure environment variables:

```bash
cp .env.example .env
# Edit .env with your credentials
```

The `.env` file should contain:

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="http://your-litellm-proxy:8000/v1"
```

2. Install dependencies:

```bash
go mod download
```

3. Build the agent:

```bash
go build -o adk-agent agent.go
```

## Usage

### Console Mode

```bash
source .env
./adk-agent
```

Then type your questions interactively.

### Piped Input

```bash
source .env
echo "What is 2+2?" | ./adk-agent
```

### Web UI Mode

```bash
source .env
./adk-agent web
```

Then open http://localhost:8080 in your browser.

## Architecture

The implementation bridges ADK Go's `model.LLM` interface with the OpenAI API:

1. **Request conversion**: ADK's `genai.Content` and `genai.Part` structures are converted to OpenAI's message format
2. **API call**: The official `github.com/openai/openai-go/v3` client calls the OpenAI-compatible endpoint
3. **Response conversion**: OpenAI responses are converted back to ADK's `model.LLMResponse` format

### Key Conversions

- `genai.Content` with role "user"/"model" → OpenAI messages with role "user"/"assistant"
- `Part.Text` → OpenAI message content string
- `Part.FunctionCall` → OpenAI tool_calls
- `Part.FunctionResponse` → OpenAI tool messages
- `genai.FunctionDeclaration` → OpenAI function tool definitions

## Example with LiteLLM

This example can be used with a LiteLLM proxy to access various models. LiteLLM provides a unified OpenAI-compatible interface to 100+ LLMs from different providers.

```bash
# Configure your LiteLLM endpoint
export OPENAI_BASE_URL="http://your-litellm-server:8000/v1"
export OPENAI_API_KEY="your-api-key"
```

```go
// Use any model supported by your LiteLLM instance
m := openai.NewModel("gemini-2.5-pro")  // or gpt-4, claude-3, etc.
```

The model name is passed to the LiteLLM proxy, which routes it to the appropriate backend (Google AI, OpenAI, Anthropic, etc.).

## Limitations

- Streaming mode is implemented as a single non-streaming API call (future improvement: use OpenAI streaming API)
- Multimodal content (images, audio) is not yet supported
- Response schema/structured output is not yet supported

## Dependencies

- `google.golang.org/adk` - Agent Development Kit for Go
- `github.com/openai/openai-go/v3` - Official OpenAI Go SDK
- `google.golang.org/genai` - Google genai types (transitive dependency)

## License

This is an example project demonstrating ADK Go integration with OpenAI-compatible APIs.
