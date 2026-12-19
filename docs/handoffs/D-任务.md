# D：消融与评估（独立部分交付）

日期：2026-12-19
范围：`src/evaluation/`、`src/baselines/selection/`、`configs/ablation/`、`tests/evaluation/`、`tests/baselines/`、`docs/handoffs/D-任务.md`
状态：校验器、E2 简单选择/集成、E3/E4 配置与运行器、统计汇总接口均已完成并用 synthetic 测试复核；**没有任何真实实验结果**，E2/E3/E4 未在真实 OpenBMI 数据上运行。

## 完成内容

未改动公共数据、模型、训练或 C 的选择器代码；所有上游接口按现有 `src/selection`、`src/training` 与 `docs/CONTRACTS.md` 对齐。

| 文件 | 作用 |
| --- | --- |
| `src/evaluation/metrics.py` | 只用 NumPy 实现 `confusion` / `bacc` / `kappa` / `roc_auc`（二分类 0=左、1=右）；指标不可定义时抛 `UndefinedMetric` 并给出原因，不填 0 |
| `src/evaluation/validate.py` | 五组只读检查（试次键、嵌套预算、被试隔离、权重来源、选择日志）、`validate_bundle`，以及只读 CLI `python -m src.evaluation.validate <manifest.json>` |
| `src/evaluation/scoring.py` | `score_predictions(rows)`：校验单目标第二日预测并计算 BAcc/Kappa/AUC；不可定义时值为 `None` 且 `undefined` 写明原因 |
| `src/evaluation/statistics.py` | 按被试先平均种子 `aggregate_seeds`；配对差 `paired_bootstrap_ci`、`wilcoxon_signed_rank`、`holm_adjust`、`paired_comparison_table`；适配退化比例 `degradation_ratio`；事后选择遗憾 `selection_regret`；`missingness_report`；`write_summary_csv` |
| `src/evaluation/experiments.py` | E3/E4 运行器 `run_c_ablation`：读取 JSON 配置并调用 C 的 `selection.batch.run_fold`，为 `shuffle` 写出 `permutation.json`，记录 `run_meta.json`；`shuffle_permutation` 与 C 的 RNG 语义一致 |
| `src/baselines/selection/__init__.py` | E2 简单规则：`fixed_selection`（C0–C3）、`history_best_selection`（历史组同预算平均 BAcc 最佳）、`day1_oof_selection`（首日折外 BAcc 最佳）、`run_e2_selections`（一折 E2 选择日志）；`equal_weight_ensemble`（按完整试次键对齐 C0–C3 概率并等权平均，缺项/重复/y_true 冲突报错）；`selected_predictions`（按锁定候选或集成取第二日预测） |
| `configs/ablation/e3_supervision.json` | E3：`cross_day` / `same_day` / `shuffle` 三个实验 |
| `configs/ablation/e4_design.json` | E4：`full`、`no_penalty`、`drop_score`、`drop_disagreement`、`drop_separation`、`drop_drift` |
| `tests/evaluation/`、`tests/baselines/` | 共 29 + 7 个 synthetic 测试（连同其余角色测试合计 83 个），不产生任何真实结果 |
| `docs/handoffs/D-任务.md` | 本交接 |

### 校验器规则摘要（`validate.py`）

- **试次键**（`check_predictions`）：必需列 `run_id,dataset,subject,session,trial_id,y_true,p_left,p_right,y_pred`；`(dataset,subject,session,trial_id)` 唯一；概率有限且在 `[0,1]`、左右和≈1（容差 1e-5）；`y_true,y_pred∈{0,1}`；`y_pred` 与 `argmax(p_left,p_right)`（并列取 0）一致；`session` 不得为 `unknown`；单文件只能有一个 `run_id`。
- **嵌套预算**（`check_budgets`）：每类 5/10/20/50 共 `2*budget` 个试次且左右各半；预算内 `trial_id` 唯一；低预算逐级是高预算子集；同一 `trial_id` 标签一致；`session` 必须等于协议首日；可传入首日允许试次集合拦截非首日试次；留出被试的首日预算允许存在，封存终测被试禁止出现。
- **被试隔离**（`check_isolation`）：划分清单自身一致（开发/封存不重叠，外层留出、历史、源训练均来自开发组且源训练排除留出与封存；核心名单字段不得为空列表）；历史成绩 `records` 只能含历史被试且排除留出/封存；`selection_log` 的 subject 必须是本折外层留出；检查点 `source_subjects` 不含留出/封存且不含目标被试；`split.history_sources` 中每个历史伪目标的来源排除外层留出、自身与封存；预测行不得出现封存被试或名单外被试。
- **权重来源**（`check_weight_provenance`）：按（数据集、主干、`split_id`、`pretrain_seed`、源训练名单）分组；组内所有候选 `source_weight_digest` 一致、`input_spec` 一致；候选齐全与不重复按目标上下文（`subject/target_subject`、`budget_per_class`，可来自元数据或 manifest 附带字段）分别检查，因此同一外层折多个目标共用源检查点时不会误报重复；C0 的 `weight_digest == source_weight_digest`；若有源检查点，按同键匹配并要求其 `weight_digest` 等于候选记录的 `source_weight_digest`。
- **选择日志**（`check_selection_log`）：复用 C `run_fold` 写出的列；核对 `score_Ck = gain_Ck - penalty*sd_Ck`（容差 1e-6）、`sd≥0`、`penalty/threshold≥0`；所选候选须等于「最高 score 且严格大于 threshold，否则 C0」；`feature_version∈{v1,v2}` 与 `drop` 匹配；`supervision∈{cross_day,same_day,shuffle}`；禁止出现含 `bacc/day2/day_2/oracle/posthoc/post_hoc/y_true/y_pred` 的列，避免从第二日分数反推选择。

### manifest 结构（校验 CLI）

`python -m src.evaluation.validate manifest.json`，相对路径相对 manifest 所在目录：

```json
{
  "split": "split.json",
  "budget_table": "budget_table.json",
  "predictions": ["pred/predictions.csv"],
  "records": "records.json",
  "selection_log": "selection_log.csv",
  "checkpoints": ["ckpt/ckpt_C0.meta.json", "ckpt/ckpt_C1.meta.json", "ckpt/ckpt_C2.meta.json", "ckpt/ckpt_C3.meta.json"],
  "source_checkpoints": ["ckpt/source.meta.json"],
  "day1_session": "sess01"
}
```

`budget_table.json` 采用字段约定：`subjects -> <subject> -> {session, budgets: {"5": {trial_ids, y}, ...}}`；`split.json` 需含 `split_id, dev_subjects, sealed_subjects, outer_held_out, history_subjects, source_subjects`，可选 `history_sources`。这些是 D 侧读取约定，尚未与 A 定稿。

### E2/E3/E4 与统计的输入输出

- **E2 简单规则**：输入为 C 的 `Calibration`（历史组 + 目标首日预算行）与历史成绩 `records`；输出 `selection_log.csv`（独立规则日志列：`run_id, owner, selection_rule, subject, split_id, checkpoint_id, budget_per_class, candidate, feature_version`，历史/首日规则另存 `history_bacc_C*` / `day1_bacc_C*`）。并列时取更小候选索引。固定候选不读取任何后续日信息；历史组最佳只使用历史被试同预算第二日 BAcc；首日 OOF 最佳只用目标首日预算内折外预测。等权集成按 `(dataset, subject, session, trial_id)` 对齐四候选概率，任一候选缺项或重复即报错，不按行号拼接。
- **E3/E4 运行器**：`run_c_ablation(history, targets, records, held_out=..., config=..., output_dir=..., run_id=..., seed=...)` 直接调用 C 的 `run_fold`，每个实验写出 `selection_log.csv`、`run_meta.json`；`shuffle` 额外写出 `permutation.json`（按被试排序后的历史名单记录实际置换索引与置换后对应被试，已用 C `fit` 对照确认语义一致）。`drop=separation/drift` 需要 v2 `Calibration`（含 `separation` 与 `drift`），运行器在写任何产物前检查；v1 数据只运行 `full/no_penalty/drop_score/drop_disagreement`。
- **统计**：`aggregate_seeds` 对每个（上下文、被试、方法）先平均种子，缺失指标不计入均值并记录 `*_n/*_missing`，重复种子组合报错；`paired_comparison_table` 以 `method - baseline` 做被试级配对，输出均值差、固定种子的 95% 百分位 bootstrap 区间、Wilcoxon 双侧检验、Holm 校正、退化比例（严格低于基线减 tolerance 的被试比例）和缺失配对数；`selection_regret` 仅作诊断，不进入选择输入。

## OpenBMI 协议核对

- 本次**未读取任何真实 OpenBMI 文件**，未处理封存终测名单或标签；所有样例均为注明 synthetic 的单元测试数据。
- 代码规则按当前协议：只用开发组历史与首日预算；两天只用 `EEG_MI_train`，首日校准、第二日评分；每类预算 5/10/20/50；试次只来自首日；外层留出与封存隔离；C0–C3 同源权重；第二日只按锁定选择评分，事后最佳仅作诊断。
- 真实数据、划分、检查点、预测与选择日志路径待 A、B、C 产物就绪后运行。

## 实际验证

环境：Windows 11，Git Bash。2026-12-19 用 `D:\Anaconda\python.exe` 复核：**Python 3.14.6**、torch 2.16.0+cpu、mne 1.13.2、statsmodels 0.15.0、numpy 2.5.5、scipy 1.18.1、scikit-learn 1.9.1，均可正常导入。

在仓库根目录执行（均已验证，退出码 0）：

```bash
"D:/Anaconda/python.exe" -B -m unittest discover -s tests -v
```

结果：`Ran 83 tests in 7.616s ... OK`（含本角色 29 个 evaluation 测试、7 个 baselines 测试，以及数据、模型、训练、选择器测试）。测试中仅出现一条 PyTorch `padding='same'` 的 `UserWarning`，不影响结果。

```bash
"D:/Anaconda/python.exe" -B -m unittest discover -s tests/evaluation -t . -v
"D:/Anaconda/python.exe" -B -m unittest discover -s tests/baselines -t . -v
"D:/Anaconda/python.exe" -B -m unittest tests.test_selection_batch -v
"D:/Anaconda/python.exe" -B -m src.evaluation.validate --help
```

结果：
- evaluation：`Ran 29 tests in 0.610s ... OK`；
- baselines：`Ran 7 tests in 0.010s ... OK`；
- 选择器批处理：`Ran 3 tests in 1.650s ... OK`；
- 校验器 CLI 帮助正常输出。

测试覆盖要点：
- 手算指标：BAcc 0.75、Kappa 0.5、AUC 0.875（含并列 0.5 权重）、极值 1/0/0.5、单类与单标签不可定义、非法输入报错；第二日评分接口复算同样的 0.75 / 0.5 / 0.875，缺失时不为 0。
- 校验器：手算小结果包通过；逐条反例覆盖重复试次键、y_pred 与概率不符、概率和不为 1、封存被试进入预测/预算、session=unknown、预算不嵌套/类别不平衡/非首日/重复试次、留出者进入历史成绩、历史被试进入选择日志、检查点来源含留出、伪目标自身进入来源、开发与封存重叠、核心划分名单字段为空、C2 源摘要不一致、C0 权重被改、源检查点摘要不匹配、缺候选、`input_spec` 不一致、缺 `pretrain_seed`、缺源检查点、score 公式不符、候选规则不符、threshold 回退、事后分数列、非法特征版本/drop、checkpoint_id 不匹配、非法预算、重复选择行、`penalty=0` 消融通过、缺组成部分；同一外层折多目标共用源检查点通过，同目标同预算重复候选报错；CLI 往返（含 `utf-8-sig` BOM）返回 0，破坏预测返回 1。
- E2：手算固定候选/首日 OOF 最佳/历史组最佳（含并列取小索引、缺失记录、历史含留出者、重复历史被试报错）；等权集成按试次键对齐（打乱行序结果不变）、缺项/缺候选/重复键/y_true 冲突报错；`selected_predictions` 支持候选与集成；一折 E2 写出 7 行规则日志且不覆盖已有文件。
- E3/E4：加载并校验两份配置；`shuffle_permutation` 与 C `fit` 的 shuffle 结果一致；运行器在 synthetic 历史/目标/records 上通过 C `run_fold` 写出 E3 三组、E4 六组选择日志并全部通过 `check_selection_log`；shuffle 置换文件与 meta 文件内容核对；`no_penalty` 的 score 等于 gain；已有产物目录不覆盖；v1 输入运行含 separation/drift 的 E4 配置在写产物前报错。
- 统计：种子平均与缺失计数（缺失不填 0）、bootstrap 常数/可复现、Wilcoxon 全零与对称样例、Holm 手算 `[0.01,0.04,0.03] -> [0.03,0.06,0.06]`、退化比例、选择遗憾、配对表缺失成对计数与 Holm、按状态缺失报告、CSV 独占写入与 None 写空。

另做过两项**合成联调**（不改仓库产物，全部通过）：
- 用 `src.selection.Calibration` 与 `run_fold` 实际写出的 `selection_log.csv` 交给 `check_selection_log` 检查；默认 v1、cross_day 以及 v2 下 cross_day / same_day / shuffle 与 `drop`、`penalty=0` 组合均通过。
- 用 B 的 `train_source` / `train_candidate` 在 synthetic 张量上跑 2 轮生成真实格式的源/候选元数据，交给 `check_weight_provenance` 与 `check_isolation` 检查通过，确认读取 B 当前元数据字段（`source_weight_digest`、`weight_digest`、`seeds.pretrain_seed`、`input_spec` 等）无需改造。

## 结果与解释

- **没有任何分类结果或 E2/E3/E4 真实数字**；所有通过的测试与运行器输出都是 synthetic。
- 模块输入：A 的划分清单与首日预算表、B 的检查点元数据与逐试次 `predictions.csv`、C 的 `Calibration` 历史/目标行、历史成绩 `records` 与 `selection_log.csv`；E2/E3/E4 依赖这些真实产物后才能产生结果。
- 模块输出：校验 `Report`（`ok`、逐条 `code/where/message`）；指标与统计汇总表；E2 简单规则日志；E3/E4 的 `selection_log.csv`、`permutation.json`、`run_meta.json`。
- 原理（给同学）：选择器只能看到历史被试的跨日成绩和留出被试的首日信息，所以评估前先用程序逐项核对「谁进了源训练/选择器训练」「预算是否从 5 逐级包含到 50」「四个候选是否真的从同一个源检查点出发」「选择日志是否只由首日特征按公式算出」。E2 的简单规则只用首日信息或历史成绩；E3 换监督来源并用实际置换核对打乱是否可复现；E4 只拨动 C 提供的开关。统计先在同一被试内平均多个种子，再把每个被试作为一个配对单位，避免把同一种子的试次或会话当成独立被试。

## 交给谁

- **交 A（核对结果来源与字段）**：请确认 `split.json` 与 `budget_table.json` 的字段约定；请提供开发组外层折、历史名单、源训练名单、首日每类预算 `trial_id` 与第二日评分试次范围。校验器可直接读取真实 `predictions.csv` 与元数据做隔离与来源检查。
- **交 B（复算对照与预测格式）**：确认候选检查点元数据含 `source_weight_digest`、`weight_digest`、`seeds.pretrain_seed`（当前 `train_candidate` 已写入）；E2 集成需要同一目标、同一预算与同一试次的 C0–C3 第二日预测文件，建议在 manifest/结果包中附带 `subject`/`budget_per_class` 上下文；预测概率列序严格 0=左、1=右。
- **交 C（复算消融）**：E3/E4 直接调用 `src.selection.batch.run_fold`，`selection_log.csv` 现有列直接复用；E4 的 `drop=separation/drift` 依赖 C 的 `Calibration` 含 `separation` 与 `drift`（v2）；请确认真实历史/目标 `Calibration` 如何按折、预算、种子提供，以及 `records` 目录约定。
- **验收条件**：接收人可在自己环境重跑 `tests/evaluation`、`tests/baselines` 命令；真实产物就绪后，先用 `python -m src.evaluation.validate` 检查结果包，再运行 E2/E3/E4。

## 剩余问题

1. **没有真实数据与上游产物**：仓库无 `data/`，A 的开发/终测划分与首日预算、B 的真实源/候选检查点与第二日预测、C 的真实历史成绩与选择日志尚未产出；因此没有 E2/E3/E4 真实日志、真实逐试次预测、结果表和失败分析。
2. **`split.json` / `budget_table.json` 与真实产物目录结构为 D 侧暂定约定**，待 A 定稿对齐；真实路径确定后还需由 D 组装一个读取真实产物的端到端编排入口（当前已提供各步骤函数与配置，不声称有可直接运行的真实实验命令）。
3. **E3/E4 配置中的超参数（`alpha/repeats/penalty/threshold`）是结构性初始值**，不是调参结果，需在开发组数据上确认后冻结；`shuffle` 的实际置换已记录，但真实运行仍需 C 的 `Calibration` 产物。
4. 校验器只核对产物之间的一致性，不能证明上游名单在现实中真实完整。当前预测文件只检查 `session` 非空且不为 `unknown`，未强制其等于第二日；权重来源按 `pretrain_seed`、目标与预算分组，若将来同一源检查点下复用多个微调种子并放入同一清单，需要扩展分组键。
5. 真实数据到位后的失败分析、论文/报告表格与最终冻结终测仍待完成；本交接不得作为任何分类性能证据。

## PR 草稿

标题：`feat(evaluation): D 的校验器、E2 简单对照、E3/E4 运行器与统计接口`

内容：
- 新增 `src/evaluation/metrics.py`（手写 BAcc/Kappa/AUC，不可定义抛异常并说明原因）与 `src/evaluation/validate.py`（五组只读校验、`validate_bundle` 与只读 CLI `python -m src.evaluation.validate <manifest.json>`，通过退出 0 否则 1）。
- 新增 `src/evaluation/scoring.py`（第二日单目标预测评分）、`src/evaluation/statistics.py`（被试内先平均种子、配对 bootstrap 区间、Wilcoxon、Holm、退化比例、选择遗憾、缺失报告、CSV 汇总）、`src/evaluation/experiments.py`（读取配置调用 C `run_fold`，写 E3/E4 日志、shuffle 实际置换与运行元数据）。
- 新增 `src/baselines/selection/`（固定候选、历史组同预算最佳、首日 OOF 最佳、等权概率集成与锁定预测选择）和 `configs/ablation/e3_supervision.json`、`configs/ablation/e4_design.json`。
- 新增 synthetic 测试：`tests/evaluation/` 29 个、`tests/baselines/` 7 个；全量 `unittest discover -s tests` 共 83 个测试通过（含需要 torch 的模型/训练测试）。
- 未改动公共数据、模型、训练或 C 的选择器代码；不提交数据、权重或本机路径配置。
- 限制：无真实 OpenBMI 结果；E2/E3/E4 的真实运行待 A/B/C 产物；划分清单字段待 A 确认；配置超参数待开发组冻结。

由 D 本人执行提交、推送与 PR，本文件仅作描述草稿。
