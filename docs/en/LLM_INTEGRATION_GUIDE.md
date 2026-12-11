# LLM Integration Guide

## Overview

FAIRiAgent supports the following LLM providers:

- `ollama` for local models
- `openai`
- `qwen`
- `deepseek`
- `gemini`
- `anthropic`
- `zhipu`

The same workflow can be used across providers. The main differences are how API keys and model names are configured.

## Core Environment Variables

Use these variables in `.env` or your shell:

```bash
LLM_PROVIDER=qwen
FAIRIFIER_LLM_MODEL=qwen-flash
LLM_API_KEY=your_api_key_here
FAIRIFIER_LLM_BASE_URL=http://localhost:11434
```

Notes:

- `FAIRIFIER_LLM_BASE_URL` is used for `ollama`, and for `qwen`, `deepseek` and `zhipu` when their provider-specific base-URL variable is unset. `openai` ignores it; set `OPENAI_API_BASE_URL` instead.
- `gemini` and `anthropic` use their official SDK/API endpoints and ignore `FAIRIFIER_LLM_BASE_URL`.
- `LANGSMITH_API_KEY` does not turn tracing on by itself. Also set `LANGCHAIN_TRACING_V2=true` (or `LANGSMITH_TRACING` / `LANGSMITH_ENABLE`).

## Provider Examples

### Ollama

```bash
LLM_PROVIDER=ollama
FAIRIFIER_LLM_MODEL=qwen3:30b
FAIRIFIER_LLM_BASE_URL=http://localhost:11434
```

### OpenAI

```bash
LLM_PROVIDER=openai
FAIRIFIER_LLM_MODEL=gpt-5.4
LLM_API_KEY=your_openai_api_key
```

### Qwen

```bash
LLM_PROVIDER=qwen
FAIRIFIER_LLM_MODEL=qwen-flash
LLM_API_KEY=your_dashscope_api_key
# Optional fallback alias used by the app:
# DASHSCOPE_API_KEY=your_dashscope_api_key
```

### DeepSeek

```bash
LLM_PROVIDER=deepseek
FAIRIFIER_LLM_MODEL=deepseek-v4-pro
LLM_API_KEY=your_deepseek_api_key

# Optional fallback alias used by the app:
# DEEPSEEK_API_KEY=your_deepseek_api_key
# Optional base URL (default https://api.deepseek.com):
# DEEPSEEK_API_BASE_URL=https://api.deepseek.com
```

`deepseek-v4-pro` is the model used when `FAIRIFIER_LLM_MODEL` is unset.

### Gemini

```bash
LLM_PROVIDER=gemini
FAIRIFIER_LLM_MODEL=gemini-3.1-pro-preview

# Preferred aliases:
GOOGLE_API_KEY=your_google_api_key
# or
GEMINI_API_KEY=your_google_api_key

# Generic key also works:
# LLM_API_KEY=your_google_api_key
```

### Anthropic

```bash
LLM_PROVIDER=anthropic
FAIRIFIER_LLM_MODEL=claude-sonnet-4-6
LLM_API_KEY=your_anthropic_api_key
```

### Zhipu (GLM)

```bash
LLM_PROVIDER=zhipu
FAIRIFIER_LLM_MODEL=glm-5.2
LLM_API_KEY=your_zhipu_api_key

# Optional fallback alias used by the app:
# ZHIPU_API_KEY=your_zhipu_api_key
```

### Local OpenAI-compatible server (vLLM)

`vllm`, `sglang` and `lmdeploy` are aliases for `openai`. Point the client at the server with `OPENAI_API_BASE_URL`; `FAIRIFIER_LLM_BASE_URL` has no effect for this provider. On a local address the API key may be left empty.

```bash
LLM_PROVIDER=vllm
FAIRIFIER_LLM_MODEL=Qwen/Qwen3.8-27B
OPENAI_API_BASE_URL=http://127.0.0.1:8001/v1
```

The shipped preset `evaluation/config/model_configs/vllm_qwen3.8-27b.env.template` takes the other route: `LLM_PROVIDER=qwen` with `QWEN_API_BASE_URL=http://127.0.0.1:8001/v1`. The `qwen` provider needs a non-empty `LLM_API_KEY`; any value works for a local server.

## Install Requirements

Install the project dependencies first:

```bash
pip install -r requirements.txt
```

Gemini support also relies on `langchain-google-genai`, which is already included in `pyproject.toml`.

## Quick Test

```bash
cp env.example .env
# edit .env

python run_fairifier.py process examples/quickstart/earthworm_4n_paper_bioRxiv.md
```

For the web UI (settings alongside runs):

```bash
python run_fairifier.py webui
```

Supported LLM providers (configure via `.env` or the web UI where exposed):

- Qwen
- Gemini
- OpenAI
- Ollama
- Anthropic
- DeepSeek
- Zhipu

Kimi K3 is an OpenAI-compatible model name, not a separate provider. The client does not send `reasoning_effort=medium` to it when thinking is enabled. Set `LLM_REASONING_EFFORT` if you want an explicit depth.

## Recommended Defaults

- Structured extraction: keep `LLM_TEMPERATURE=0.3`
- `LLM_ENABLE_THINKING` defaults to `true` for models that accept a thinking or reasoning control. Set it to `false` for models with no thinking API, and for a frozen historical non-think protocol.
- Development and local testing:
  - `qwen-flash`
  - `gemini-3.1-pro-preview`
  - local Ollama models if you want offline/local runs
- Tracing requires both an API key and `LANGCHAIN_TRACING_V2=true`

## Sampling and Reasoning Controls

| Variable | Default | Purpose |
|---|---|---|
| `LLM_TOP_P` | unset (provider default) | Nucleus sampling |
| `LLM_TOP_K` | unset | Top-k; sent via `extra_body` for OpenAI-compatible APIs |
| `LLM_TIMEOUT` | `180` | Per-call HTTP timeout in seconds (OpenAI-compatible providers) |
| `LLM_REPEAT_PENALTY` | unset | Ollama `repeat_penalty` |
| `LLM_PRESENCE_PENALTY` | unset | Ollama `presence_penalty` |
| `LLM_REASONING_EFFORT` | unset | Reasoning depth when the provider supports it (for example `low`/`medium`/`high`) |
| `LLM_USE_RESPONSES_API` | `auto` | `true`/`false`/`auto`; `auto` uses the Responses API on official `api.openai.com` |
| `FAIRIFIER_MAPPING_LLM_MODEL` | empty (main model) | Smaller model on the same provider/endpoint for ISA mapping and record review |
| `FAIRIFIER_OLLAMA_NUM_CTX` | `0` (server default) | Ollama per-request context window |

See the LLM Parameters section of `env.example` for commented examples.

## Troubleshooting

### Provider not recognized

Use one of:

- `ollama`
- `openai`
- `qwen`
- `gemini`
- `anthropic`
- `deepseek`
- `zhipu`

Aliases normalized internally:

- `google` -> `gemini`
- `claude` -> `anthropic`
- `glm`, `zhipuai` -> `zhipu`
- `vllm`, `sglang`, `lmdeploy` -> `openai`

### Gemini API key not found

Set one of:

- `GOOGLE_API_KEY`
- `GEMINI_API_KEY`
- `LLM_API_KEY`

### Qwen API key not found

Set one of:

- `LLM_API_KEY`
- `DASHSCOPE_API_KEY`

### Zhipu API key not found

Set one of:

- `LLM_API_KEY`
- `ZHIPU_API_KEY`

### DeepSeek API key not found

Set one of:

- `LLM_API_KEY`
- `DEEPSEEK_API_KEY`

### Base URL confusion

- `ollama`: uses `FAIRIFIER_LLM_BASE_URL`
- `openai` (and `vllm`/`sglang`/`lmdeploy`): uses `OPENAI_API_BASE_URL`, otherwise `https://api.openai.com/v1`; `FAIRIFIER_LLM_BASE_URL` is ignored
- `qwen`: uses `QWEN_API_BASE_URL`, otherwise DashScope's OpenAI-compatible endpoint
- `zhipu`: uses OpenAI-compatible endpoint with default base URL built-in
- `deepseek`: uses `https://api.deepseek.com` unless `DEEPSEEK_API_BASE_URL` is set
- `gemini` and `anthropic`: official SDK/API path, no custom base URL needed

## Related Pages

- [Main Docs Index](../README.md)
- [Chinese LLM Guide](../zh/LLM_INTEGRATION_GUIDE.md)
- [Chinese Quick Start](../zh/guides/QUICKSTART.md)
- [Mem0 Quick Start](../MEM0_QUICKSTART.md)
