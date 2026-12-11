# LLM 集成指南

## 概述

FAIRiAgent 当前支持以下 LLM 提供商：

- `ollama`：本地模型
- `openai`
- `qwen`
- `deepseek`
- `gemini`
- `anthropic`
- `zhipu`

不同提供商共享同一套 FAIRiAgent workflow，主要差别在于 API Key、模型名和少量 provider-specific 配置。

## 核心环境变量

推荐在 `.env` 中配置：

```bash
LLM_PROVIDER=qwen
FAIRIFIER_LLM_MODEL=qwen-flash
LLM_API_KEY=your_api_key_here
FAIRIFIER_LLM_BASE_URL=http://localhost:11434
```

说明：

- `FAIRIFIER_LLM_BASE_URL` 用于 `ollama`；`qwen`、`deepseek`、`zhipu` 在未设置各自的 base URL 变量时也会使用它。`openai` 忽略它，请改用 `OPENAI_API_BASE_URL`。
- `gemini` 和 `anthropic` 使用官方 SDK/API，不依赖自定义 base URL。
- 只设置 `LANGSMITH_API_KEY` 不会打开 tracing。还需要 `LANGCHAIN_TRACING_V2=true`（或 `LANGSMITH_TRACING` / `LANGSMITH_ENABLE`）。

## 各提供商配置示例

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

# 也可以使用别名：
# DASHSCOPE_API_KEY=your_dashscope_api_key
```

### DeepSeek

```bash
LLM_PROVIDER=deepseek
FAIRIFIER_LLM_MODEL=deepseek-v4-pro
LLM_API_KEY=your_deepseek_api_key

# 也可以使用别名：
# DEEPSEEK_API_KEY=your_deepseek_api_key
# 可选 base URL（默认 https://api.deepseek.com）：
# DEEPSEEK_API_BASE_URL=https://api.deepseek.com
```

未设置 `FAIRIFIER_LLM_MODEL` 时，DeepSeek 默认模型是 `deepseek-v4-pro`。

### Gemini

```bash
LLM_PROVIDER=gemini
FAIRIFIER_LLM_MODEL=gemini-3.1-pro-preview

# 推荐使用以下别名之一：
GOOGLE_API_KEY=your_google_api_key
# 或
GEMINI_API_KEY=your_google_api_key

# 通用方式也可以：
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

# 也可以使用别名：
# ZHIPU_API_KEY=your_zhipu_api_key
```

### 本地 OpenAI 兼容服务（vLLM）

`vllm`、`sglang`、`lmdeploy` 都是 `openai` 的别名。用 `OPENAI_API_BASE_URL` 指向服务地址；`FAIRIFIER_LLM_BASE_URL` 对这个 provider 不起作用。本地地址可以不填 API key。

```bash
LLM_PROVIDER=vllm
FAIRIFIER_LLM_MODEL=Qwen/Qwen3.8-27B
OPENAI_API_BASE_URL=http://127.0.0.1:8001/v1
```

随仓库提供的预设 `evaluation/config/model_configs/vllm_qwen3.8-27b.env.template` 走另一条路：`LLM_PROVIDER=qwen` 加 `QWEN_API_BASE_URL=http://127.0.0.1:8001/v1`。`qwen` provider 要求 `LLM_API_KEY` 非空，本地服务填任意值即可。

## 安装

先安装项目依赖：

```bash
pip install -r requirements.txt
```

Gemini 支持依赖 `langchain-google-genai`，该依赖已经加入项目配置。

## 快速测试

```bash
cp env.example .env
# 编辑 .env

python run_fairifier.py process examples/quickstart/earthworm_4n_paper_bioRxiv.md
```

如需 Web 界面（与运行流程同机）：

```bash
python run_fairifier.py webui
```

支持的 LLM 提供商（通过 `.env` 或 Web 界面中已暴露的配置项设置）：

- Qwen
- Gemini
- OpenAI
- Ollama
- Anthropic
- DeepSeek
- Zhipu

Kimi K3 是 OpenAI 兼容接口上的模型名，不是单独的 provider。思考开关打开时，客户端也不会向它发送 `reasoning_effort=medium`。需要明确推理深度时设置 `LLM_REASONING_EFFORT`。

## 推荐设置

- 结构化抽取建议保持 `LLM_TEMPERATURE=0.3`
- `LLM_ENABLE_THINKING` 对支持思考或推理控制的模型默认为 `true`。没有思考接口的模型，以及已冻结的历史非思考协议，设为 `false`。
- 开发测试可优先考虑：
  - `qwen-flash`
  - `gemini-3.1-pro-preview`
  - 本地 Ollama 模型
- tracing 需要同时具备 API key 和 `LANGCHAIN_TRACING_V2=true`

## 采样与推理控制

| 变量 | 默认值 | 作用 |
|---|---|---|
| `LLM_TOP_P` | 未设置（provider 默认） | nucleus 采样 |
| `LLM_TOP_K` | 未设置 | top-k；OpenAI 兼容接口通过 `extra_body` 传入 |
| `LLM_TIMEOUT` | `180` | 单次调用 HTTP 超时（秒，OpenAI 兼容 provider） |
| `LLM_REPEAT_PENALTY` | 未设置 | Ollama `repeat_penalty` |
| `LLM_PRESENCE_PENALTY` | 未设置 | Ollama `presence_penalty` |
| `LLM_REASONING_EFFORT` | 未设置 | provider 支持时的推理深度（如 `low`/`medium`/`high`） |
| `LLM_USE_RESPONSES_API` | `auto` | `true`/`false`/`auto`；`auto` 在官方 `api.openai.com` 上启用 Responses API |
| `FAIRIFIER_MAPPING_LLM_MODEL` | 空（使用主模型） | ISA 映射和记录复核使用的较小模型，同一 provider/端点 |
| `FAIRIFIER_OLLAMA_NUM_CTX` | `0`（服务端默认） | Ollama 单次请求的上下文窗口 |

带注释的示例见 `env.example` 的 LLM Parameters 一节。

## 常见问题

### 提供商名称不识别

请使用以下之一：

- `ollama`
- `openai`
- `qwen`
- `gemini`
- `anthropic`
- `deepseek`
- `zhipu`

内部还支持以下别名：

- `google` -> `gemini`
- `claude` -> `anthropic`
- `glm`、`zhipuai` -> `zhipu`
- `vllm`、`sglang`、`lmdeploy` -> `openai`

### Gemini API Key 未生效

请设置以下任一变量：

- `GOOGLE_API_KEY`
- `GEMINI_API_KEY`
- `LLM_API_KEY`

### Qwen API Key 未生效

请设置以下任一变量：

- `LLM_API_KEY`
- `DASHSCOPE_API_KEY`

### Zhipu API Key 未生效

请设置以下任一变量：

- `LLM_API_KEY`
- `ZHIPU_API_KEY`

### DeepSeek API Key 未生效

请设置以下任一变量：

- `LLM_API_KEY`
- `DEEPSEEK_API_KEY`

### base URL 应该怎么理解

- `ollama`：使用 `FAIRIFIER_LLM_BASE_URL`
- `openai`（以及 `vllm`/`sglang`/`lmdeploy`）：使用 `OPENAI_API_BASE_URL`，不设置时走 `https://api.openai.com/v1`；忽略 `FAIRIFIER_LLM_BASE_URL`
- `qwen`：使用 `QWEN_API_BASE_URL`，不设置时走 DashScope 的 OpenAI-compatible 端点
- `zhipu`：走 OpenAI 兼容模式，默认 base URL 已经内置，无需额外配置
- `deepseek`：默认 `https://api.deepseek.com`，可用 `DEEPSEEK_API_BASE_URL` 覆盖
- `gemini` 和 `anthropic`：走官方 SDK/API 路径，不需要自定义 base URL

## 相关文档

- [文档首页](../README.md)
- [中文快速开始](guides/QUICKSTART.md)
- [Mem0 快速开始（中文）](guides/MEM0_QUICKSTART.md)
- [英文 LLM 指南](../en/LLM_INTEGRATION_GUIDE.md)
