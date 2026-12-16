# 拓展二 · 企业财务问答 Agent

输入公司 CIK 与英文问题，模型根据检索结果决定继续调用工具或结束，并给出带来源的英文回答。作答与评分均通过本机 Ollama 完成。仓库仅提供代码和说明，课程材料、逐题输出与评分保存在仓库外。

## 安装与运行环境

```powershell
git clone https://github.com/skdfndh/DataMining-2026.git
cd DataMining-2026
```

- Python 3.11，需 SQLite 支持 FTS5 和 porter 分词。所有 Python 代码仅依赖标准库。
- 本地 Ollama 和 `qwen3:4b`，实测版本为 Ollama 0.40.18。先运行 `ollama list` 确认模型可用，缺少模型时可执行 `ollama pull qwen3:4b`。
- 从课程云盘获取 FinanceQA.zip。解压至仓库的同级目录，保留 FinanceQA/agent_workspace 和 FinanceQA/evaluation_only 的相对位置。请使用全新的数据目录复现，程序不会覆盖已有实验。

在仓库根目录启动 PowerShell，以下命令按本机 Ollama 进程的实际监听端口构建地址。其他系统可以直接将 OLLAMA_HOST 设为本机 HTTP 服务根地址。不要包含 /v1 或 /api。

```powershell
$env:FINANCE_WORKSPACE = (Resolve-Path '../FinanceQA/agent_workspace').Path
$env:FINANCE_MODEL = 'qwen3:4b'
$listener = Get-Process ollama | ForEach-Object { Get-NetTCPConnection -State Listen -OwningProcess $_.Id -ErrorAction SilentlyContinue } | Select-Object -First 1
if (!$listener) { throw '请先启动本机 Ollama' }
$env:OLLAMA_HOST = 'http://127.0.0.1:' + $listener.LocalPort
```

## 准备与训练

```powershell
python extension/evidence.py
python extension/verify.py
python extension/agent.py train --run v3
python extension/verify.py train --run v3
```

第一步用 9 份本地 HTML 建立全文索引，保存到 agent_workspace/artifacts。第二步检查检索隔离与数值计算。后两步依次对 37 道训练题作答和核验。仅试跑时用 `python extension/agent.py train --run sample --limit 5` 和 `python extension/judge.py train --run sample`。全量核验要求题数完整。

## 方法固定与正式测试

检查训练结果后，按顺序执行以下命令。每条命令成功后再进入下一步。

```powershell
python extension/agent.py freeze
python extension/finalize.py freeze
python extension/finalize.py train
python extension/judge.py train --run final
python extension/verify.py train --run final --tag first
python extension/agent.py test --run v3
python extension/finalize.py test
python extension/verify.py test --run final
python extension/judge.py test --run final
python extension/verify.py test --run final --tag first
```

冻结文件保存模型摘要、模型配置、提示词、源代码、数据库、年报与索引的哈希。测试时重新比对。19 题逐题新建对话，初始记忆为空，不继承前题的模型消息。整批预测写完后，另一个进程才调用课程评测器。不得使用测试参考答案或评分反馈优化作答方法。首次结果应单独保留。

## 工具与数据口径

| 操作 | 模型选择的参数 | 程序行为 |
| --- | --- | --- |
| report | 英文查询词 | 按 CIK 限定年报，用 SQLite FTS5 和 BM25 检索，优先近期材料，保留最多五段及文件名、片段序号 |
| metrics | earnings、costs、balance 或 cash | 以固定参数化 SQL 查询 10-K，限定公司、币种、单位、财年末与合并口径，输出百万美元 |
| change | 同上 | 计算相邻年度的差额和增长率，上期非正时不计算增长率 |
| finish | 已有证据 | 结束检索并生成回答 |

每题先由模型选择工具，再根据第一轮返回决定结束或调用另一种工具，最多两次工具调用。财务数值按期末日期组织，流量项目仅使用带年度 frame 的记录。同一口径优先最新披露，最近披露同日数值冲突时舍弃该期。标签不完整时可能遗漏信息。年报表格经文本化后可能丢失表头关联，财务数字应结合原始证据复核。

改进版还增加了数值核验。对命中营收、利润、投资等关键词的题目，程序会独立查询同口径年报，在生成回答前提供相邻年度增减方向，再将起止值和差额附在回答后。该步骤由程序触发，单独记录为 `validation`，与模型选择的工具调用分开统计。核验仅针对可匹配的结构化指标，不能证明产品线数据、因果解释或整段自然语言都正确。

[finalize.py](finalize.py) 在任何正式测试前单独冻结。它在已有年度值时复核部分英文金额变化句，针对前后两处金额都可解析但涨跌方向相反的句子，以及同时包含美元金额、增长词和百分比的部分句子，移除相应表述、记录原句，并在上期为正且本期非负时按同一财务标签计算同比。这些规则只覆盖特定英文格式，不能纠正所有语义或数值错误。公司合计和单项产品不可混用。

## 文件与验证

- [agent.py](agent.py) 包含决策循环、提示词和冻结逻辑。[evidence.py](evidence.py) 管理索引和数据工具。[local.py](local.py) 负责本机模型通信。
- [judge.py](judge.py) 在本机临时分配回环端口，将课程 evaluate.py 的请求转给独立无历史的模型会话。保留教师提供的评测程序和原始提示词，限定 JSON 输出结构。作答与评测共用同一模型权重，支持率仅衡量该检查器对证据的判定。
- [verify.py](verify.py) 核对题号、非空回答、工具边界、调用次数、模型用量、冻结状态与评测分母。检查时请保持 Python 断言开启。
- `agent_workspace/outputs/{split}_v3/` 包含预测、工具调用日志和运行配置。JSONL 日志包含真实工具参数、返回值、错误、模型输入输出 token 数和耗时。回答末尾的 Retrieved 列出部分检索来源，不能视作对每个陈述的逐字核验。
- `agent_workspace/outputs/{split}_final/` 保存程序复核后的正式预测、含复核记录的完整日志和方法摘要。草稿与正式结果沿用同一次模型调用，勿重复统计。
- `evaluation_outputs/{split}_final_first/` 包含格式检查、课程评分和检查器用量。在评测接口失败时，仅对原预测追加不同的 `--tag`，并用相同标签核验。不可覆盖已有评分。

未使用额外的训练记忆、外部搜索或付费模型接口。不要将数据目录、测试参考答案、评测请求或逐题日志提交至公开仓库。

## 正式测试后的补充实验（仅训练集）

[quality.py](quality.py) 复用 `train_final` 的回答与检索日志，按财年重新查证结构化金额，并从本地年报索引补查债务、产品销售和运输量表格。作答阶段不再调用模型，评分仍由独立的课程检查器执行。原有冻结代码和首次测试结果保持不变。

沿用上文的环境变量，先完成训练集正式版和索引构建，再在仓库根目录执行以下命令。

```powershell
python extension/test_quality.py -v
python extension/quality.py --run quality
python extension/judge.py train --run quality
```

回放只接受运行名。重复实验时请为回放和评分同时换用新的运行名。输出位于 `agent_workspace/outputs/train_quality/`。其中 `predictions.json` 供课程检查器读取，`audit.json` 记录被替换的原句、结构化证据、表格片段和引用匹配，`replay.json` 记录输入输出摘要和回放耗时。原始模型调用仍查 `train_final/events.jsonl`。回放耗时不含原始生成和独立评分。

补充实验只将最新财年和上一财年都可用的同口径数值用于同比。缺失值不补零。表格解析仅覆盖指定布局，无法识别时不生成表格结论。正文中的 seq 编号需能唯一定位到检索片段才补入来源列表。引用覆盖率按出现次数统计，只衡量来源能否定位。它和课程检查器给出的支持率都无法替代对财务事实的逐句核验。

### 对照实验：财务比率与变动原因

用同一份 `train_final` 输入，分别运行上面的默认命令和下列命令。两次输出分别放在 `train_quality` 和 `train_ratios`。可按题号比较两份预测，在新增的 `audit.json` 字段 `ratios.rows`、`table` 和 `driver` 中核对计算原值、表格证据与原因出处。

```powershell
python extension/quality.py --ratios --run ratios
python extension/judge.py train --run ratios
```

| 问题 | 计算方法 | 核验条件 |
| --- | --- | --- |
| 收入增长是否放缓 | 分别计算前后两期同比增长率 | 同一收入标签连续三个财年，基数为正 |
| 营业利润率、净利率 | 营业利润或净利润除以合并收入 | 同一财年末，收入为正，亏损保留负号 |
| 铁路营业比率 | 用 100% 减去营业利润率估算 | 仅适用于营业利润和收入均对应铁路业务的口径 |
| 运输单位收入 | 百万美元收入除以千单位运量，再乘 1,000 | 运量表年份一致且两期运量为正 |

百分点变动先用未舍入数值相减再保留两位小数。年报展示的百分比可能已舍入，估算值和披露值应分别解读。对要求解释原因的利润问题，程序在当年年报中查找明确提到两年、利润与营业费用关系的原句。无法匹配时保留原有回答，已有解释仍需人工核查。

### 消融实验：第二轮工具决策

第一轮检索年报后，下一步只允许结束、查询年度值或计算变化。此时检索词不会传给任何剩余工具。[routing.py](routing.py) 固定训练集首轮日志、原提示词和模型配置，在本机重新请求第二轮决策，并实际执行模型选择的财务查询。第一轮为财务查询时，第二轮仍可能需要检索词，这类题保留原策略并单列排除记录。

| 模式 | 第二轮输出 | 额外开销 |
| --- | --- | --- |
| full | 工具、财务分组、检索词 | 原格式对照 |
| compact | 结束或工具与分组的组合选项 | 无 |
| gated | 先用组合选项，继续时用原格式复核 | 复核调用计入成本 |
| two_fields | 独立的工具和财务分组 | 无 |

在完成训练集正式版、启动本机模型并设置环境变量后运行。复现时使用空的运行目录名。

```powershell
python -m unittest discover -s extension -p "test_*.py"
python extension/routing.py --run routing_ablation
```

脚本在 `agent_workspace/outputs/train_routing_ablation/` 写入配置 `config.json`、逐次请求用量和工具结果 `events.jsonl`、各方案汇总 `summary.json`。每道题轮换四组的执行顺序。用 `matched` 检查有效动作及财务工具返回值与原训练日志完全相同的题数。结束动作忽略无效参数。原决策一致性仅衡量是否改变检索行为，无法说明原选择一定正确。

比较时分别报告输入、输出 token、模型调用次数及模型请求累计用时。时间受本机负载和缓存影响。该实验不重新生成最终答案、不运行评分器，成本范围只覆盖参与对照的第二轮决策。正式版推理入口及冻结记录保持原样。
