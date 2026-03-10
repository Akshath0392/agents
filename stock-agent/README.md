# Stock Market Agent (BSE + NSE)

A conversational CLI agent that fetches live Indian stock market prices from **BSE** and **NSE**, powered by a configurable LLM backend (Anthropic, OpenAI, or Google).

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

```bash
# Anthropic (default)
export ANTHROPIC_API_KEY=sk-ant-...

# Or OpenAI
export LLM_PROVIDER=openai
export OPENAI_API_KEY=sk-...

# Or Google
export LLM_PROVIDER=google
export GOOGLE_API_KEY=AI...
```

### 3. Run

```bash
python main.py
```

## Usage Examples

```
Stock Market Agent (BSE + NSE)
LLM Provider: anthropic | Model: claude-sonnet-4-5-20250929
Ask about any BSE or NSE listed stock. Type 'quit' to exit.

You: What is the price of TCS on BSE?
You: What is Reliance trading at on NSE?
You: Compare Infosys on BSE and NSE
You: quit
Goodbye!
```

## Configuration

| Environment Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | LLM provider to use (`anthropic`, `openai`, `google`) | `anthropic` |
| `LLM_MODEL` | Override the default model ID | Provider-specific default |
| `ANTHROPIC_API_KEY` | API key for Anthropic | — |
| `OPENAI_API_KEY` | API key for OpenAI | — |
| `GOOGLE_API_KEY` | API key for Google | — |

### Default Models

| Provider | Default Model |
|---|---|
| Anthropic | `claude-sonnet-4-5-20250929` |
| OpenAI | `gpt-4o` |
| Google | `gemini-2.0-flash` |

## Project Structure

```
agents/stock-agent/
├── config.py          # Environment-based configuration
├── tools.py           # Tool schemas + BSE/NSE implementations
├── llm.py             # Unified LLM client (Anthropic, OpenAI, Google)
├── agent.py           # Provider-agnostic agent loop
├── main.py            # CLI entry point
├── requirements.txt   # Python dependencies
├── CLAUDE.md          # Project context for Claude Code
└── README.md          # This file
```

## Supported Exchanges

- **BSE** (Bombay Stock Exchange) — via the [`bse`](https://pypi.org/project/bse/) library
- **NSE** (National Stock Exchange) — via [`jugaad-data`](https://pypi.org/project/jugaad-data/)

The LLM picks the appropriate exchange based on your query. If you don't specify one, it defaults to BSE.

## Dependencies

- `anthropic` — Anthropic Claude API client
- `openai` — OpenAI API client
- `google-genai` — Google Generative AI client
- `bse` — BSE stock data
- `jugaad-data` — NSE stock data
