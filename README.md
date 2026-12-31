# Budgeted Evidence Translation

**多语言多跳问答中的预算约束证据翻译** · 论文《多语言多跳问答的证据译向与预算分配》

当候选段落来自多种语言时，译成英语还是译成问题语言？如果翻译额度有限，应先翻译哪些段落？我们固定候选证据及其顺序，比较四个阅读器的答案和支持句，按实际请求核算选段预译与最终翻译的总费用。

**Abstract.** We study the target language and cost of evidence translation for multilingual multi-hop QA. On 960 questions in 24 languages, translating evidence into the question language improves answer F1 by 4.91–8.61 points over translation into English. Among questions with improved answers, support F1 stays flat or falls in 60.09–73.36% of cases. We also account for translation during passage selection and replay policies under shared batch budgets. Frozen predictions allow offline verification on CPU.

## 实验发现

| 阅读器 | 全部英译 F1 | 全部译至问题语言 F1 | 差值（点） | 等源等费用 410 题差值（点） | 答案改善题中支持句 F1 未升 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B | 16.15 | 24.76 | +8.61 | +12.08 | 165/232 |
| Qwen2.5 3B | 19.29 | 25.31 | +6.02 | +7.39 | 134/223 |
| Qwen2.5 7B | 29.21 | 34.12 | +4.91 | +5.13 | 157/214 |
| Mistral 7B | 18.13 | 24.25 | +6.12 | +6.59 | 158/248 |

![四个阅读器在全样本和等源子集的译向增益及 95% 置信区间](results/figures/fig1.png)

Qwen2.5 1.5B 上，完整 RALA 向阅读器提供的译文平均涉及 292.35 个源词元。合并筛选预译和最终翻译后，每题费用增至 477.23。原文路由平均消耗 294.65 个源词元，节省 38.3%，答案 F1 下降 0.62 点。首遍引用选段还需要第二次阅读，源词元与阅读耗时分别统计。

![不同翻译预算下的批次回放](results/figures/fig3.png)

## 快速运行

系统以问题和固定顺序的多语候选段落为输入。阅读器先读原文并返回短答案与支持句编号。按引用顺序选取至多两个段落，无有效引用时按中心化相似度选一个非英语段。批次规则按待译源词元数核算预算，为选中的题替换相应段落的译文并再次作答，其余题沿用首遍结果。实验将两次预测冻结后回放预算决策，在确定动作后计算整批得分。

下载仓库并解压，或克隆仓库后，双击 [演示.html](demo/演示.html) 即可离线查看。点击「一键讲解」可播放约 52 秒的六步演示，也可随时暂停或逐步查看。网页和命令行演示使用 Mistral 7B 的冻结预测。网页内嵌两道题的证据和 960 题的预算回放数据，打开时无需安装依赖。

- 「单题追踪」默认打开第 822 题。切换「原文」「首遍引用选译」「全译」或点选引用，可查看实际送入阅读器的证据、支持句 F1 和源词元开销。第 245 题可作为全译有效的对照。
- 「批次预算」用滑块设置题均 0–300 个源词元。每种策略的整批上限为 960 × 题均预算。题均 100 时，短段优先覆盖 612 题，消耗 95,750 个源词元，答案 F1 为 18.4418。题均 150 时，文字失配优先覆盖 752 题，消耗 143,897 个源词元，答案 F1 为 19.0119。

以下命令均在仓库根目录执行，推荐使用 Python 3.9–3.12 和独立虚拟环境。先校验随附网页与源码、冻结数据是否一致，再运行两档预算回放。

~~~sh
python -m pip install -r requirements.txt
python -m demo.build --check
python -m demo.run --budget 100
python -m demo.run --budget 150
~~~

修改 [网页源码](demo/web) 后，运行 `python -m demo.build` 重新生成单文件网页。运行 `python -m demo.run` 可启动桌面界面，需要 Tk 和中文字体。

## 在 CPU 上复核论文

~~~sh
python -m pip install -r requirements-analysis.txt
python -m analysis.reproduce
~~~

脚本核验 [221 份冻结输入](data/frozen_inputs.json) 的 SHA-256，复算 108 份预测中的 103,680 对答案与支持句 F1，另核对原文路由的 960 条记录。程序使用本地冻结数据，在临时目录完成统计和预算检查后，将 10 份分析结果、6 张表和 4 幅图写入 [results](results)。复核时请启用默认 Python 断言。

如需与随附结果对照，可在运行前将 `BET_RESULTS` 设为独立输出目录的绝对路径。绘图会自动查找中文字体，原图使用宋体和 Times New Roman，可用 `BET_FONT` 指定中文字体文件。仅复算核心对照与预算回放时，运行 `python -m analysis.submission`。

| 论文图表 | 计算依据 | 输出 |
|---|---|---|
| 图 1、表 1 | 配对译向差与完整引用率 | [分组检验](results/tests.csv) · [全译结果](results/tables/table1.csv) |
| 表 2 | 按答案 F1 是否提高分组的支持句升平降与提高率 | [逐题汇总](results/paired_changes.json) · [计数](results/tables/table2.csv) |
| 表 3 | 金标定位与翻译范围 | [费用和得分](results/tables/table3.csv) |
| 图 2、表 4 | 角色特征置换、路由消融与预译去重 | [置换](results/figures/fig2.png) · [路由对比](results/tables/table4.csv) |
| 图 3 | 四个阅读器的三种排序策略与 100 次随机排序均值 | [批次回放](results/replay.csv) |
| 表 5 | 题均 100 个源词元下，短段优先与三种分配策略的比较 | [短段优先](results/replay.csv) · [分配策略](results/cold_frontier.json) · [同预算比较](results/tables/table5.csv) |
| 图 4、表 6 | 输出归一化与参考答案串可见性 | [归一化](results/figures/fig4.png) · [可见性](results/tables/table6.csv) |

H6 在三个次级阅读器上各检验 9 项对照，完成 27/27 项。H7 在四个阅读器上分别将完整 RALA 与五种基线比较，按每 100 个源词元的总分和相对原文的增益计算，两种口径各完成 20/20 项。综合报告中的 `complete=false` 对应另 6 份缺失的探索性预测，涉及 `explore` 下 12 项对照。可在 `families` 中分别查看 `H6`、`H7_gross` 和 `H7_gain`。

[原始研究计划](docs/PREREGISTRATION_V3.md) · [执行范围与偏离](docs/RESEARCH_LOG_V3.md) · [假设检验及缺项](results/confirmatory_interim.json)

## 训练与重新推理

[`src`](src) 提供数据准备、翻译、路由、分配、推理与评价模块。[`configs/allocation`](configs/allocation) 和 [`models/routing`](models/routing) 保存策略配置与分类器。[`runs`](runs) 保存各数据划分、逐题记录和推理元数据。[`analysis`](analysis) 生成统计结果。[`scripts`](scripts) 提供下载、训练及补充对照入口。

### 重训选择器

训练会写入模型、配置及运行目录，以下步骤请在独立工作副本中执行。完整的模型选择使用 PyTorch 拟合线性基线。以下命令从 `train24` 的 920 题和 `dev338` 的 338 题重训选择器，校准使用 `train24` 的 Qwen2.5 1.5B 记录。冻结分类器使用 scikit-learn 1.6.1。

~~~powershell
python -m pip install -r requirements-analysis.txt torch==2.4.1
python -m scripts.train.train_ra_alloc
python -m scripts.train.calibrate_ra_alloc --model qwen15b
$env:PILOT_RUN = 'val24'
python -m analysis.native_router --roles-only
~~~

只重训已选定的梯度提升分类器时，在训练命令末尾追加 `--lams` 并留空参数列表，即可仅用分析依赖跳过线性候选。

### 配置 GPU 推理环境

原实验使用 Python 3.9.25、PyTorch 2.4.1+cu121 和 Transformers 4.46.3。1.5B 阅读器用半精度，其他三个用 NF4。Windows CUDA 12.1 环境下，建议新建虚拟环境，先安装 CUDA 版 PyTorch，再安装推理依赖。模型修订与校验逻辑见 [基础模型](src/common/models.py) 和 [阅读器下载脚本](scripts/download/download_models_v3.py)。

~~~powershell
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-inference.txt
~~~

- `RXTRACE` 默认为项目根目录，其下 `cache/models/nllb`、`cache/models/e5`、`.runtime/qwen` 分别放置 NLLB-200-distilled-600M、multilingual-e5-small 和 Qwen2.5-1.5B-Instruct。
- `BET_MODEL_CACHE` 默认为项目的 `cache`，其下 `qwen3b`、`qwen7b`、`mistral7b` 存放其余阅读器。可分别运行 `python -m scripts.download.download_models_v3 mistral7b` 等下载命令。推理从本地加载权重。

### 单题重新作答

论文第 3.5 节的 [第 822 题](demo/case.json) 使用仓库随附的候选段落和冻结译文。将 `BET_MODEL_CACHE` 设为包含 `mistral7b` 子目录的权重根目录，或将权重放在默认的 `cache/mistral7b` 下。以下命令调用本地 Mistral 7B，先读原文，再按首遍引用选段并读取译文。终端显示两遍的答案、支持句编号、所选段落和源词元数。

~~~powershell
$env:PILOT_RUN = 'val24'
python -m src.inference.answer_v3 --model mistral7b_4bit --policies none self_para_q --items-file demo/case.json
~~~

### 从原始数据重新抽样和翻译

将对应修订的六个 Parquet 分片放入 `data/xhotpotqa_v1_1_audited`，保留 [上游 RELEASE_MANIFEST.json 的本地副本](data/manifest.json)。抽样种子为 20261219。下面是 PowerShell 示例。

~~~powershell
$env:PILOT_RUN = 'local-validation'
python -m src.data.prepare_v3 --split validation --n-per-lang 40
python -m src.translation.translate_v3
python -m src.routing.roles_v2
python -m src.inference.answer_v3 --model mistral7b_4bit --policies none self_para_q all_q
~~~

训练划分使用独立运行名和 `--split train --n-per-lang 40 --exclude-en`。显卡、库版本和批大小会影响重新推理结果。

### 先导校准与补充对照

在独立副本中从仓库根目录运行以下命令。前两条 Python 命令分别检查 48 题先导记录，最后一条检查三个阅读器各六组英语对照。脚本补齐缺失的预测并复用已有的合格记录。先导预测写入 `runs/extension/<模型>/pilot_none.json`，验证预测写入 `runs/replication18/preds_v3_<模型>/`。

从头生成时，先将目标预测移出副本。重跑先导还需移出同目录的 `pilot_checkpoint.json`。重跑英语对照还需移出 `runs/val24` 和 `runs/replication18` 中该阅读器的 `qa_cache_v3_<模型>.json`。CPU 复现使用冻结预测与校验值。

先导门控对各阅读器使用独立 48 题的不确定度第 25 小值作为阈值。验证题首遍分数达到阈值时英译静态双段，否则沿用原文答案。

~~~powershell
$env:PILOT_RUN = 'pilot01'
python -m scripts.reproduce.pilot_none --model qwen3b_4bit
python -m scripts.reproduce.pilot_none --model mistral7b_4bit
python -m scripts.reproduce.replication18
~~~

## 数据与引用

主数据为 Barati、Ghafouri 与 Minaei-Bidgoli 的 XHotpotQA，配置 `xhotpotqa_v1_1_audited`，修订 `1d29e7918cf1acc045726c70fddba82371833090`。候选经分层抽样、重排与机器翻译，随附派生数据按 CC BY-SA 4.0 共享。镜像和多语重构取自 Yang 等的 HotpotQA distractor 验证集，统计时剔除主样本重合题。引用数据请同时保留上游署名、版本、变更说明和许可。模型各自适用上游条款。代码许可由作者另行确定。

[上游说明与 BibTeX](docs/dataset/UPSTREAM_README.md) · [XHotpotQA](https://huggingface.co/datasets/Iman998/XhotpotQA) · [HotpotQA](https://aclanthology.org/D18-1259/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
