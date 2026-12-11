# FAIRiAgent 系统架构与工作流

本文件详细说明 **FAIRiAgent** 的系统架构、Agent 节点设计、交互逻辑以及开发者相关的配置指南。

---

## 1. 系统架构图

本系统使用基于 **LangGraph 的多 Agent 工作流**，具有感知 API 限制的评估机制与智能自我校正机制：

```mermaid
flowchart TD
    subgraph INPUT["📥 输入层"]
        A[📄 PDF 文档]
        M[🔧 MinerU 解析器]
        A --> M
    end
    
    subgraph ORCHESTRATOR["🎯 编排器 (LangGraph)"]
        direction TB
        
        subgraph PARSE["步骤 1: 文档解析"]
            B[🔍 文档解析器 Agent<br/>LLM 信息提取]
            C1[🧑⚖️ 评估器 Critic]
            B --> C1
        end
        
        subgraph BIO["步骤 2: 生物信息学处理 (可选)"]
            G[🧬 生物元数据 Agent<br/>容器化工具分析]
        end
        
        subgraph PLAN["步骤 3: 规划生成"]
            D[📋 规划器 Planner<br/>生成定制指导指令]
        end
        
        subgraph RETRIEVE["步骤 4: 知识检索"]
            E[🧠 知识检索器 Agent<br/>FAIR-DS API + 本地 KB]
            C2[🧑⚖️ 评估器 Critic]
            E --> C2
        end
        
        subgraph ENTITY["步骤 5: 实体结构"]
            E2[🧱 实体结构规划器<br/>基数 + 范围 + 链接]
        end

        subgraph GENERATE["步骤 6: JSON 生成"]
            F[📝 JSON 生成器 Agent<br/>ISA-Tab 格式映射]
            C3[🧑⚖️ 评估器 Critic]
            F --> C3
        end
        
        subgraph MAP["步骤 7: ISA 值映射"]
            H[🔗 ISA 值映射器 Agent<br/>计划投影与字段契约]
        end
    end

    subgraph POST["🧮 矩阵编译与收尾"]
        K[🧮 ISA 矩阵编译器<br/>确定性列×行]
        AR[🔧 自动修复]
        FN[🏁 收尾 Finalize]
    end
    
    subgraph EXTERNAL["🌐 外部服务"]
        API[🗄️ FAIR-DS API<br/>59个程序包, 892个术语]
        FAIR[📊 FAIR-DS 验证器<br/>ShEx 模式验证]
    end
    
    subgraph OUTPUT["📤 输出层"]
        J[📊 FAIR 元数据 JSON]
        R[📋 工作流执行报告<br/>置信度 + 证据链]
    end
    
    M --> B
    C1 -->|接受 ACCEPT| G
    C1 -->|重试 RETRY| B
    G --> D
    D --> E
    API -.->|程序包, 术语| E
    E -.->|api_capabilities| C2
    C2 -->|接受 ACCEPT| E2
    C2 -->|接受 ACCEPT| F
    C2 -->|重试 RETRY| E
    E2 --> H
    C3 -->|接受 ACCEPT| H
    C3 -->|重试 RETRY| F
    H --> K
    K --> AR
    AR --> FN
    FN --> J
    J --> R
    FAIR -.->|验证| J
    
    style A fill:#e3f2fd,stroke:#1565c0
    style J fill:#c8e6c9,stroke:#2e7d32
    style C1 fill:#fff9c4,stroke:#f9a825
    style C2 fill:#fff9c4,stroke:#f9a825
    style C3 fill:#fff9c4,stroke:#f9a825
    style API fill:#e8f5e9,stroke:#43a047
    style R fill:#f3e5f5,stroke:#8e24aa
```

---

## 2. Agent 节点与模块说明

1. **文档解析器 (Document Parser)**：利用大语言模型提取研究文档中的结构化信息。
   - PDF 读取时补回 MinerU 遗漏的首页原生文本，并记录页码和位置。原始转换文件保持不变；检索和取值校验使用补全后的工作文本。
   - 连接 **Critic 评估** → ACCEPT（接受） / RETRY（最多重试2次）。
2. **生物元数据 Agent (BioMetadataAgent)** *（根据输入条件触发）*：通过 **quay.io/biocontainers** 的容器化工具（如 Samtools, Bcftools）直接从原始生物学文件（BAM, VCF, FASTQ）中补充缺失的元数据。
3. **规划器 (Planner)**：分析文档研究领域，为各个子 Agent 生成特定的提取指导原则。
4. **知识检索器 (Knowledge Retriever)**：检索 FAIR-DS API（包含 59 个程序包，892 个术语）和本地知识库。
   - 动态反馈 **API 能力限制**（如包不支持等），使 Critic 能够进行感知的多维评估。
   - 连接 **Critic 评估** → ACCEPT / RETRY / ESCALATE。
5. **实体结构规划器 (EntityStructurePlanner)**：在填写字段值之前建立并独立审核五级实体图，包括因子基数、ISA 范围和唯一父级链接。来源元数据表可以经代理选择、再经确定性校验的表计划提供权威记录身份，避免把不完整设计展开成错误的笛卡尔积。行结构由该节点拥有，下游代理不得合并或发明实体。
   首次规划与范围复核读取同一份完整工作文本，先读取后部章节再固定实体图。
6. **JSON 生成器 (JSON Generator)**：按已选中的 FAIR-DS 字段契约提取文档级取值；逐实体的取值由 ISA 值映射器负责。
   - **与实体结构规划器并行**：默认情况下步骤 5 和步骤 6 并发执行，在 ISA 值映射器之前汇合；生成器看不到的计划映射字段随后补入。`FAIRIFIER_PARALLEL_PLAN_AND_JSON=false` 恢复串行顺序，`FAIRIFIER_JSONGEN_PER_ENTITY=true` 恢复逐实体生成（同样在规划器之后执行）。
   - **递归分批拆分**：在检测到生成内容被截断时，自动将字段数量进行二分拆分（16→8→4→2→1）以避免超出上下文限制。
   - 连接 **Critic 评估** → ACCEPT / RETRY。
   - **跨层回滚 (ρ 机制)**：当 JSON 硬性验证失败时，直接回滚至知识检索节点，携带反馈重新检索。
7. **ISA 值映射器 (ISA Value Mapper)**：把有来源支持的值投影到已锁定的实体图上，验证字段、取值和证据范围。随后由确定性的 ISA 矩阵编译器（`IsaMatrixCompilerNode`）作为 ISA 列×行的唯一写入者编译 JSON/Excel 矩阵，再进入自动修复和收尾阶段。大表分批映射，每批最多 16 个实体、12 列、16,000 个预计输出字符。实体 ID、父级信息和字段定义完整传入，文献证据另设预算。缺行、标识冲突或输出截断会要求检查，已成功批次保留。分批不改变实体数量或联系人记录。
   部分填写的列逐记录复核，每批最多 8 列、64 个单元格。原文片段按字段交替分配预算，优先于生成的提示和计划摘要。截断的复核响应不得改写单元格；服务失败后停止后续复核调用，保留已完成的判断。映射或记录复核期间出现的 LLM 服务失败会记为错误，工作流随后以 failed 状态结束，而不是保存结果列为空的工作簿。
   论文表格按列标题标注的行展开。从表格读取的值必须是该记录自身所在行与列的单元格，单位取自列标题。
   从来源表复制到实体计划的取值按列用可校验的规则规范化：日期须整列按同一格式解析，单位须有原文引句，缺失值术语和取值映射须通过字段契约，本体 ID 取自 OLS4 候选。
   受控词汇和摘要值也按记录复核，包括已填满的列。有候选提取值但整列为空时，同样触发复核，包括候选值与原文逐字一致的情形。通过复核的值仅在对应单元格保留，后续原文匹配沿用该验证结果；字段取值约束仍然执行。JSON 和 Excel 保留已选字段列，缺失或被拒绝的可选值留空；保留列不等于成功提取其数值。复核记录不写入 ISA 行。
   引文校验连接因换行拆开的英文小写词段，并还原 MinerU 的数值微单位前缀、度数符号和带标签的下标；保留单位大小写、数值、正负号、下标标签和行内连字符。
   候选列表外的数值须完整出现在该记录通过原文验证的引句中；不得通过删除正负号、上下界、指数或误差获得匹配。
   一致性检查按实体计划中的实验组比较记录；引用属性的分组未知时，保留全局检查。同一单元格出现冲突值仍不通过。
8. **评估器 Agent (Critic Agent)**：在大多数关键节点之后充当 LLM-as-Judge 裁判，按照评分规则对产物进行打分。
   矩阵复核接收全部输出列及所选 package 的字段定义和取值约束。非标识属性相同不等于实体重复；不得为区分行而移动字段或改变取值规则。实体计划或矩阵验证失败仍须处理。

工作流完成状态或 LLM Critic 分数本身并不是交付物质量结论。

通过提示词生成结构化输出时，提示中包含完整 JSON Schema，包括嵌套记录的类型和约束。DeepSeek JSON 输出保留配置中的 thinking 模式和输出预算；格式回退只移除 JSON 格式参数。

DeepSeek 适配器使用服务端支持的 `max_tokens` 参数。开启 thinking 时，实体规划请求 65,536 个输出 token，复核请求 32,768 个，均包含推理消耗；关闭 thinking 时分别为 32,768 和 8,192。实际请求上限由各服务商适配器落实。已报告记录的独立复核会保留逐项拒绝理由。之后的规划只修当前错误点名的对象，并按原有 id 并回主计划。修复结果里的空列表表示不改，不是删除。没有被点名的对象保持原样。每次重试只携带最新候选的校验错误，较早候选中已解决的错误不会挤占当前反馈。

JSON 读取器仅在解码器明确报告字符串内的非法转义时，为原文反斜杠补上转义并记录该操作；不补全截断对象或缺失值。

原文中不同名称指向同一材料时，须经独立复核确认关联。别名关联绑定具体提案、材料父级和原文，不能覆盖已有的材料身份冲突，也不能据此选择任意物理重复样本。

材料提案通过结构和原文检查后，独立复核认可的结果逐项生成记录，不因另一条结果失败而整批丢弃。父级被拒绝时，其下属记录也不能保留；未解决记录仍使整份计划校验失败。在均未通过的候选中，具有有效原文审查记录的结果优先于仅报错较少的草稿。

已报告结果采用独立的 Assay 输入契约，区分汇总结果、拟合结果和定性结果。原文明确描述的制备过程和材料身份可以形成 ObservationUnit 和 Sample 记录，不虚构容器、分装或重复次数。每条结果引用已声明的 Sample，并提供原文引句。材料身份的歧义在同类身份记录之间判断，不把同名的物理重复当作额外材料身份。独立复核检查材料角色、父级关联、结果粒度和字段含义；程序验证标识、原文值和字段取值约束。通过复核的分析结果不增加物理重复实验，导出的描述注明结果类型和实验设计中未报告的信息。复核记录绑定原文、记录及其父级，任一改变后须重新复核；复核记录保留在实体计划中，不写入 metadata sheets 的数据行。

---

## 3. 自我修正与重试逻辑

- **重试次数**：每个 Agent 最多 2 次（可通过 `.env` 中 `max_step_retries` 调整）。
- **全局重试上限**：所有 Agent 总计的最大重试次数（通过 `max_global_retries` 调整）。
- **无进展自动退出**：如果连续 2 次重试分数没有提升，工作流将接受现有输出但会打上 `review` 标签，以防止死循环。
- **退步即停**：某次重试得分比上一次低出 `FAIRIFIER_RETRY_MIN_SCORE_DELTA`（默认 0.02）以上时立即结束循环，并恢复得分最高的那次输出。
- **实体计划尝试次数**：实体结构规划器在硬性校验前最多规划 3 次（`FAIRIFIER_ENTITY_PLAN_MAX_ATTEMPTS`，取值限定在 1–5）；之后每次尝试都会收到上一次的校验错误。
- **跨层回滚 (ρ)**：JSON 生成的校验失败会把反馈送回知识检索器，而不是只重试 JSON 映射。
- **反馈去重**：历史指导意见限制在 10 项以内，避免 Token 堆积。

### 固定契约与计划单元格

节点顺序是固定的；模型不会增加、重排或删除节点。契约的四个部分由代码负责（`fairifier/utils/workflow_contract.py`）：

- **跳过条件。** 只有 `BioMetadataAgent` 可以被跳过，且仅限枚举条件 `no_bio_files`，由运行状态计算得出。规划器给出的枚举之外的 `skip_if` 在解析时丢弃。
- **完成契约。** 每个节点的输出都经过确定性检查（所选程序包存在于 FAIR-DS、实体计划通过校验门、已确认的值带有证据等）。检查结果只作记录，不改变重试、路由或 `needs_human_review`。有限次重试后仍无效的实体计划会被保留并标记为待复核，仍用于写出元数据和工作簿。内层 ReAct 预算（`REACT_LOOP_MAX_ITERATIONS`、`REACT_LOOP_MAX_TOOL_CALLS`）不变。
- **节点轨迹。** `reports/workflow_trace.json` 逐节点记录执行或跳过、尝试次数、最后得分、契约结果以及内层循环预算的使用情况。
- **填写任务。** 实体计划可用后，每个计划实体与其层级所选字段组成一个单元格，编译进 `reports/fill_tasks.json`。收尾时根据最终 ISA 矩阵把每个单元格标记为 `filled`、`blank`（行存在但列为空）或 `row_missing`；汇总中包含 `fill_rate` 和各层级计数。生成阶段按自身的分组标签输出字段，之后才把行展开到计划实体上，因此汇总还记录 `first_pass.multirow_entity_alignment`（首轮多行字段中 `entity_id` 与某个计划实体一致的比例），作为这一粒度差异的诊断指标。它不是填写状态。

填写率是无需标准答案的覆盖度指标，不说明已填写的值是否正确；取值准确性仍由评估框架衡量。

---

## 4. 状态持久化与 Checkpointers

FAIRiAgent 提供状态持久化，允许在发生中断后继续执行。
- `none`: 无状态。
- `memory`: 仅保存在内存中（用于开发和测试）。
- `sqlite`: 写入持久的 SQLite 数据库（默认路径为 `output/.checkpoints.db`，适用于生产）。

### 资源管理 Python 代码示例

```python
from fairifier.graph import FAIRifierLangGraphApp

# 推荐在脚本中使用上下文管理器以自动释放连接
with FAIRifierLangGraphApp() as workflow:
    result = await workflow.run(document_path, project_id)
```

---

## 5. 本地临时扩展 (Provisional Extensions)

您可以通过 Python 脚本向本地知识库 (`kb/` 目录) 添加自定义术语：

```python
from fairifier.services.local_knowledge import initialize_local_kb, LocalTerm
from pathlib import Path

local_kb = initialize_local_kb(Path("kb"))
local_kb.add_term(LocalTerm(
    name="custom_field",
    label="Custom Field",
    description="项目特定的元数据字段",
    source="local",
    status="provisional",
    confidence=0.7
))
```

---

## 6. 输出文件与格式

生成的产物保存在 `output/<project_id>/` 下，并按用途分为：

- `deliverables/`：`metadata.json`、`isa_values.json` 和
  `metadata_fairds.xlsx`。
- `logs/`：`full_output.log`、`processing_log.jsonl`、`llm_responses.json`
  及其他运行轨迹。
- `reports/`：运行配置、校验、工作流和自动修复报告。
- `workspace/`：保留的原始材料与中间工作数据。

run 根目录只在工作流第一次实际写文件时创建；四类功能子目录也只在第一次写入
对应产物时按需创建。因此目录不存在表示本次 run 没有生成这一类产物，而不是缺失
了预置结构。API 必须先通过请求配置校验并完成项目登记，之后才允许落盘，从而避免
被拒绝或未真正启动的请求遗留空的 `fairifier_<timestamp>` 目录。

主要产物：

1. **`deliverables/metadata.json`**：FAIR-DS JSON。ISA 矩阵编译完成后包含 `isa_values` 和 `isa_matrix_id`。
2. **`deliverables/isa_values.json`**：列×行形式的 ISA 旁路文件，在 ISA 值映射或自动修复之后与 `metadata.json.isa_values` 保持同步。
3. **`logs/processing_log.jsonl`**：实时结构化事件，包含可用的 Critic 评估。
4. **`logs/llm_responses.json`**：全部 LLM 请求与响应。
5. **`reports/runtime_config.json`**：本次运行使用的环境与配置。
6. **`reports/auto_repair_trace.json`**：自动模式应用补丁时的确定性修复记录。
7. **`reports/workflow_report.json` / `reports/workflow_report.txt`**：质量、检索、执行和性能遥测。`performance` 记录工作流墙钟时间、分阶段耗时、观测到的输入/输出 token、可配置的美元估算，以及仅用于报告的延迟、token 和成本门槛。提供商没有给出的用量或价格记为 `insufficient_data`，不会被当成 0。
8. **`reports/validation_report.txt`**：ShEx/校验器报告（可选）。
9. **`reports/entity_plan.json`**：实体计划及其校验结果，包含第 2 节所述的复核记录。
10. **`reports/workflow_trace.json`** 和 **`reports/fill_tasks.json`**：节点轨迹与计划单元格的填写状态（见第 3 节）。

成本估算使用本次运行的费率：`FAIRIFIER_LLM_INPUT_COST_PER_MILLION_USD`、`FAIRIFIER_LLM_OUTPUT_COST_PER_MILLION_USD`，以及可选的 `FAIRIFIER_COMPUTE_COST_PER_HOUR_USD`。`-1` 表示未知；只有端点确实免费或本地运行时才使用 `0`。门槛变量是 `env.example` 中的 `FAIRIFIER_PERFORMANCE_MAX_*`。这些门槛只作诊断，不改变工作流完成状态。

保留的来源材料在 `workspace/source_workspace/`，不在 run 根目录。

---

## 7. 开发者追踪与调试

配置 LangSmith 进行调试：
```bash
export LANGCHAIN_TRACING_V2="true"
export LANGSMITH_API_KEY="your_api_key"
export LANGSMITH_PROJECT="fairifier-testing"
```
或者通过 LangGraph Studio 在本地启动：
```bash
langgraph dev
# 访问本地 Studio 可视化界面 http://localhost:8123
```
