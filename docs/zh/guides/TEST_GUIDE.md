# 🧪 测试运行指南

## 📋 准备工作

### 1. 环境配置

#### 创建 `.env` 文件
```bash
cd /path/to/FAIRiAgent
cp env.example .env
```

#### 编辑 `.env` 文件
```bash
# LangSmith 配置（可选；需同时设置开关和 API key 才会开启追踪）
LANGCHAIN_TRACING_V2=true
LANGSMITH_API_KEY=your_actual_langsmith_api_key
LANGSMITH_PROJECT=fairifier-test
LANGSMITH_ENDPOINT=https://api.smith.langchain.com

# LLM 配置
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:8b
LLM_BASE_URL=http://localhost:11434

# FAIR-DS API（必需）
FAIR_DS_API_URL=http://localhost:8083
```

### 2. 检查依赖服务

#### a. 检查 Ollama 是否运行
```bash
curl http://localhost:11434/api/tags
# 应该返回模型列表

# 确保有 qwen3:8b 模型
ollama list | grep qwen3

# 如果没有，拉取模型
ollama pull qwen3:8b
```

#### b. 检查 FAIR-DS API 是否运行
```bash
# 检查包列表
curl http://localhost:8083/api/package
# 应该返回 JSON 格式的 packages 列表

# 检查术语
curl http://localhost:8083/api/terms | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'Total terms: {d.get(\"total\", 0)}')"
# 应该返回 terms 总数

# 搜索特定术语
curl "http://localhost:8083/api/terms?label=temperature"
# 返回匹配的术语
```

如果返回错误，需要启动 FAIR-DS API。

### 3. 激活环境
```bash
mamba activate FAIRiAgent
cd /path/to/FAIRiAgent
```

---

## 📝 创建测试文档

### 方法 1: 使用示例文档（推荐）
```bash
# 检查是否有示例文档
ls examples/inputs/

# 使用不依赖 MinerU 的 Markdown + Excel 快速开始
ls -lh examples/quickstart/earthworm_4n_paper_bioRxiv.md \
  examples/quickstart/Diagonal_RNAseq_Earthworms.xlsx
```

### 方法 2: 创建新的测试文档
```bash
cat > examples/inputs/my_test_doc.txt << 'EOF'
Title: Microbial Diversity Analysis in Alpine Soil Ecosystems

Authors: Dr. John Smith, Dr. Jane Doe, Prof. Alice Johnson

Abstract: This study investigates the microbial community composition and diversity 
in alpine grassland soils across different elevation gradients in the Swiss Alps. 
We employed shotgun metagenomics sequencing to characterize bacterial and archaeal 
populations at three distinct altitude zones (2000m, 2500m, and 3000m).

Keywords: metagenomics, alpine ecology, soil microbiome, microbial diversity, 
elevation gradient, Swiss Alps, bacterial communities

Study Site: 
- Location: Grindelwald region, Swiss Alps
- Coordinates: 46.62°N, 8.04°E
- Elevation range: 2000-3000 meters above sea level
- Habitat: Alpine grassland

Sampling Design:
- Three elevation zones: Low (2000m), Mid (2500m), High (3000m)
- Three replicate sites per zone
- Total samples: 9 soil cores
- Sampling depth: 0-10 cm
- Sampling period: Summer 2024

Environmental Parameters:
- Temperature range: 5-15°C (summer)
- pH range: 5.5-6.5
- Soil type: Alpine brown soil
- Vegetation: Mixed alpine grasses and herbs

Methods:
- DNA extraction: DNeasy PowerSoil Kit (Qiagen)
- Sequencing platform: Illumina NovaSeq 6000
- Sequencing type: Shotgun metagenomics
- Read length: 2x150bp paired-end
- Coverage: ~10 Gbp per sample
- Quality filtering: Trimmomatic (Q>20)
- Assembly: metaSPAdes v3.15
- Taxonomic classification: Kraken2 + Bracken
- Functional annotation: KEGG, COG databases

Expected Outcomes:
- Characterization of microbial community structure
- Analysis of diversity patterns along elevation gradient
- Identification of cold-adapted microbial taxa
- Functional potential of alpine microbiomes
EOF
```

---

## 🚀 运行测试

### 基本运行（启用 LangSmith）

```bash
# 确保在项目根目录
cd /path/to/FAIRiAgent

# 激活环境
mamba activate FAIRiAgent

# 设置 LangSmith 环境变量（如果没有 .env 文件）
export LANGCHAIN_TRACING_V2=true
export LANGSMITH_PROJECT=fairifier-cli-test
export LANGSMITH_USE_FAIR_NAMING=false  # 默认 true 时项目名为 fairifier-cli-<provider>-<model>-<时间戳>
export LANGSMITH_API_KEY=your_key_here

# 运行 CLI
python -m fairifier.cli process examples/inputs/my_test_doc.txt
```

### 带详细输出的运行

```bash
# 使用 verbose 模式查看详细日志
python -m fairifier.cli process examples/inputs/my_test_doc.txt --verbose

# 指定输出目录
python -m fairifier.cli process examples/inputs/my_test_doc.txt \
  --output-dir output_test_$(date +%Y%m%d_%H%M%S) \
  --verbose
```

### 使用项目 ID 运行

```bash
# 指定项目 ID 方便追踪
python -m fairifier.cli process examples/inputs/my_test_doc.txt \
  --project-id alpine_soil_test_001 \
  --output-dir output_alpine_test \
  --verbose
```

---

## 🔍 查看输出

### CLI 输出示例

你会看到类似这样的输出（节选，省略了部分步骤）：

```
======================================================================
🚀 FAIRifier - Automated FAIR Metadata Generation
======================================================================
📄 Document: examples/inputs/my_test_doc.txt
📁 Output: output_alpine_test
🤖 LLM: qwen3:8b (ollama)
🌐 FAIR-DS API: http://localhost:8083
📊 LangSmith: ✅ Enabled (Project: fairifier-cli-test)
======================================================================

🔄 Starting processing (Project ID: alpine_soil_test_001)

======================================================================
📋 Step: DocumentParser
   Parse and extract information from document
======================================================================
▶️  Executing DocumentParser...
📄 📖 Reading document: examples/inputs/my_test_doc.txt
📄 ✅ Read 2847 characters from text file
📄 🤖 Using LLM for intelligent, adaptive extraction...
📄 ✅ LLM extracted: ['title', 'authors', 'abstract', 'keywords', ...]
📄 ✅ Parsing completed!
   - Title: True
   - Authors: 3
   - Keywords: 7
   - Location: Swiss Alps, Grindelwald region
   - Coordinates: 46.62°N, 8.04°E
   - Confidence: 92%

🔍 Calling Critic to evaluate DocumentParser output...
📊 Critic Decision: ACCEPT (confidence: 0.92)
   Feedback: Document parsing looks good. All critical information extracted.
✅ DocumentParser completed successfully

======================================================================
📋 Step: KnowledgeRetriever
   Retrieve FAIR-DS knowledge and ontology terms
======================================================================
▶️  Executing KnowledgeRetriever...
🔍 🌐 Fetching metadata from FAIR-DS API...
🔍    📡 GET /api/packages...
🔍    📡 GET /api/terms...
🔍 ✅ Retrieved from API: 45 packages, 523 terms
🔍 🏗️  Retrieved FAIR-DS hierarchical structure (FAIR-DS-API):
🔍    📊 investigation: 15 terms, 5 packages
🔍    📊 study: 25 terms, 12 packages
🔍    📊 assay: 35 terms, 18 packages
...

🔍 Calling Critic to evaluate KnowledgeRetriever output...
📊 Critic Decision: ACCEPT (score: 0.85)
✅ KnowledgeRetriever completed successfully

[继续显示其他步骤...]

======================================================================
📊 Processing Results
======================================================================

🎯 Confidence Scores:
  ✅ critic: 0.88
  ✅ structural: 0.81
  ✅ validation: 1.00
  ✅ overall: 0.90

📋 quality_metrics:
  - field_completion_ratio: 0.92
  - evidence_coverage_ratio: 0.85
  - avg_field_confidence: 0.88

📈 Status: COMPLETED
⏱️  Duration: 45.23 seconds

💾 Saving artifacts...
  ✓ deliverables/metadata.json (15.2 KB)
  ✓ logs/processing_log.jsonl (8.3 KB)
  ✓ logs/llm_responses.json (25.1 KB)

💡 Tip: Check llm_responses.json to see LLM's thinking process. All LLM calls (including Critic evaluations) are automatically logged.

======================================================================
✨ Processing complete!
📁 Output saved to: output_alpine_test
======================================================================
```

### 输出文件

检查生成的文件：

```bash
ls -lh output_alpine_test/

# 查看元数据 JSON
cat output_alpine_test/deliverables/metadata.json | jq '.'

# 查看处理日志
cat output_alpine_test/logs/processing_log.jsonl | jq '.'

# 查看 LLM 响应
cat output_alpine_test/logs/llm_responses.json | jq '.[0]'

# 查看工作流报告
cat output_alpine_test/reports/workflow_report.json | jq '.execution_summary'
```

---

## 🔎 在 LangSmith 中查看

### 1. 访问 LangSmith Dashboard
```
https://smith.langchain.com/
```

### 2. 选择你的项目
- 点击左侧 "Projects"
- 找到 `fairifier-cli-test` 项目

### 3. 查看 Traces
你会看到完整的执行链：
```
<文档名> | <provider>:<model> | <MinerU 或 PyMuPDF>
├─ ReadFile
├─ IndexSources
├─ SectionMapReduce
├─ Orchestrate
│  ├─ DocumentParser → LLM.ExtractDocumentInfo
│  ├─ Critic
│  ├─ PlanWorkflow（输出 special_instructions）
│  ├─ KnowledgeRetriever
│  ├─ Critic
│  ├─ EntityStructurePlanner ∥ JSONGenerator → LLM.GenerateMetadataJSON
│  └─ Critic
├─ IsaMatrixCompiler
├─ AutoRepair
└─ Finalize
```

ISAValueMapper 在 Orchestrate 内运行，没有单独的 span，它的 LLM 调用显示为 Orchestrate 下的子 run。

### 4. 深入分析
- 点击任何步骤查看详细信息
- 查看 LLM 的 prompt 和 response
- 检查执行时间和 token 使用
- 查看错误和警告

---

## 🐛 Debug 技巧

### 1. 查看详细日志
```bash
# 使用 verbose 模式
python -m fairifier.cli process document.txt --verbose 2>&1 | tee run.log

# 检查日志
grep "❌" run.log  # 查找错误
grep "⚠️" run.log   # 查找警告
grep "Critic" run.log  # 查找 Critic 评估
```

### 2. 查看 LLM 响应
```bash
# 查看所有 LLM 交互（现在包括所有 LLM 调用，包括 Critic 评估）
cat output_*/logs/llm_responses.json | jq '.[] | {operation, prompt_length, timestamp, response: .response[0:200]}'

# 查看特定操作
cat output_*/logs/llm_responses.json | jq '.[] | select(.operation == "extract_document_info")'

# 查看 Critic 评估
cat output_*/logs/llm_responses.json | jq '.[] | select(.operation | startswith("critic_"))'

# 查看所有操作类型
cat output_*/logs/llm_responses.json | jq '[.[] | .operation] | unique'
```

### 3. 检查执行历史
```bash
# 每个 agent 的尝试次数和成功/失败（工作流报告）
cat output_*/reports/workflow_report.json | jq '.execution_summary.agents_executed, .retry_analysis'

# 每次尝试的 Critic 决策（processing_log.jsonl 中的 critic_evaluation 事件）
cat output_*/logs/processing_log.jsonl | jq 'select(.event == "critic_evaluation") | {
  agent: .agent_name,
  attempt: .attempt,
  decision: .critic_evaluation.decision,
  score: .critic_evaluation.score,
  improvements: .critic_evaluation.improvement_ops
}'
```

### 4. 检查 Critic 反馈
```bash
# 查看所有 Critic 评估
cat output_*/logs/processing_log.jsonl | jq 'select(.event == "critic_evaluation") |
  select(.critic_evaluation != null) |
  {
    agent: .agent_name,
    decision: .critic_evaluation.decision,
    issues: .critic_evaluation.issues,
    suggestions: .critic_evaluation.suggestions
  }'
```

---

## 🔧 常见问题

### 问题 1: FAIR-DS API 连接失败
```
❌ FAIR-DS API client not available
```

**解决方案：**
```bash
# 检查 FAIR-DS 是否运行
curl http://localhost:8083/api/package

# 如果没有运行，启动 FAIR-DS
# (根据你的 FAIR-DS 安装方式)

# 查看 Swagger UI 文档
# http://localhost:8083/swagger-ui/index.html
```

### 问题 2: Ollama 模型不可用
```
Error: model 'qwen3:8b' not found
```

**解决方案：**
```bash
# 拉取模型
ollama pull qwen3:8b

# 或使用其他模型
export LLM_MODEL=llama2:7b
```

### 问题 3: LangSmith 未追踪
```
📊 LangSmith: ⚠️  Enabled but no API key
```

**解决方案：**
```bash
# 设置 API key
export LANGSMITH_API_KEY=your_actual_key

# 或在 .env 文件中设置
echo "LANGSMITH_API_KEY=your_key" >> .env
```

### 问题 4: 内存不足
```
Error: Out of memory
```

**解决方案：**
```bash
# 使用更小的模型
export LLM_MODEL=qwen3:4b

# 或减少文档大小
head -c 5000 large_document.pdf > small_doc.txt
```

---

## 📊 测试不同场景

### 场景 1: 基因组学研究
```bash
cat > examples/inputs/genomics_test.txt << 'EOF'
Title: De novo Genome Assembly of Tetraploid Earthworm

Authors: Smith et al.

Abstract: Whole genome sequencing and assembly of Eisenia fetida 4n strain...

Methods: PacBio Sequel II, Illumina HiSeq, MAKER annotation pipeline...
EOF

python -m fairifier.cli process examples/inputs/genomics_test.txt --verbose
```

### 场景 2: 生态学野外调查
```bash
cat > examples/inputs/ecology_test.txt << 'EOF'
Title: Biodiversity Survey of Alpine Meadows

Location: Swiss National Park
Coordinates: 46.7°N, 10.2°E

Methods: Quadrat sampling, species identification, environmental measurements...
EOF

python -m fairifier.cli process examples/inputs/ecology_test.txt --verbose
```

### 场景 3: 方法学论文
```bash
cat > examples/inputs/methods_test.txt << 'EOF'
Title: Novel Protocol for Environmental DNA Extraction from Soil Samples

Abstract: We present an optimized method for extracting high-quality environmental 
DNA from various soil types...

Protocol Steps:
1. Sample collection and preservation
2. DNA extraction procedure
3. Quality control
...
EOF

python -m fairifier.cli process examples/inputs/methods_test.txt --verbose
```

---

## ✅ 成功标志

运行成功应该看到：

1. ✅ 所有步骤都显示 "ACCEPT" 或最多 1-2 次 "RETRY"
2. ✅ 整体置信度 > 0.75
3. ✅ 生成的 `deliverables/metadata.json` 包含本次运行抽出的字段
4. ✅ 所有字段都有 `evidence` 和 `confidence`
5. ✅ LangSmith 显示完整的 trace

---

## 🔄 重试机制和决策优先级

### Critic 决策类型

工作流中的 Critic Agent 会评估每个步骤的输出质量，并做出以下决策：

- **ACCEPT**: 分数 ≥ accept_threshold (通常 0.65-0.70) → 继续下一步
- **RETRY**: revise_min ≤ 分数 < accept_threshold (通常 0.40-0.65) → 需要改进，重试
- **ESCALATE**: 分数 < revise_min (通常 < 0.40) → 检测到严重问题，需要人工审查

### 重试优先级逻辑

工作流遵循以下优先级顺序（从高到低）：

1. **用户配置的 `max_step_retries`** (最高优先级)
   - 如果还有重试机会（retry_count < max_step_retries），无论 Critic 返回 RETRY 还是 ESCALATE，都会使用重试
   - 这确保了用户在环境变量中设置的最大重试次数总是被尊重

2. **Critic 决策**
   - 达到最大重试次数后，工作流会更严格地尊重 Critic 的 ESCALATE 决策
   - 但如果存在可用输出，工作流仍可能继续（标记为需要人工审查）

3. **输出质量检查**
   - 如果达到最大重试次数但存在可用输出，工作流会继续并设置 `needs_human_review` 标志

### 查看重试和决策信息

```bash
# 查看每次尝试的 Critic 决策
cat output_*/logs/processing_log.jsonl | jq 'select(.event == "critic_evaluation") | {
  agent: .agent_name,
  attempt: .attempt,
  decision: .critic_evaluation.decision,
  score: .critic_evaluation.score
}'

# 是否需要人工审查
cat output_*/reports/workflow_report.json | jq '.execution_summary.needs_human_review'

# 查看所有 Critic 评估（从 llm_responses.json）
cat output_*/logs/llm_responses.json | jq '.[] | select(.operation | startswith("critic_")) | {
  operation,
  timestamp,
  response_length: (.response | length)
}'
```

---

## 📚 下一步

1. **分析结果** - 检查生成的元数据质量
2. **调整配置** - 根据需要调整置信度阈值
3. **测试更多文档** - 尝试不同类型的研究文档
4. **查看 LangSmith** - 深入分析 LLM 决策过程
5. **优化 Prompts** - 根据结果改进 prompts

---

## 🎯 快速测试命令（一键运行）

```bash
mamba activate FAIRiAgent

# 预检通过后再跑。Markdown 快速开始不需要 MinerU。
mamba run -n FAIRiAgent python run_fairifier.py validate-document --env-only
mamba run -n FAIRiAgent python run_fairifier.py process \
  examples/quickstart/earthworm_4n_paper_bioRxiv.md --verbose
```

输出在 CLI 打印的 `output/<时间戳>/` 下，元数据是 `deliverables/metadata.json`。LangSmith 需要同时设置 `LANGSMITH_API_KEY` 和 `LANGCHAIN_TRACING_V2=true`，不是这条命令的前提。
