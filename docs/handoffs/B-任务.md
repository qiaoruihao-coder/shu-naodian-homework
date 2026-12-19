> 历史交接记录。本文的旧数据参数和预实验成绩不代表 OpenBMI 正式结果。当前任务以 [主实验协议](../OPENBMI.md) 和对应角色任务书为准。

# B：模型与训练（首次交付）

日期：2026-12-12
范围：`src/models/`、`src/training/`、`configs/models/`、`tests/`
状态：接口检查通过；**没有任何真实实验结果**，源训练尚未在真实划分上运行。

## 完成内容

实现了 EEGNet-8,2 主干、C0–C3 冻结规则、共享源训练/候选适配/预测/特征接口与命令行入口，
以及传统基线 FBCSP + LDA。

| 文件 | 作用 |
| --- | --- |
| `src/models/eegnet.py` | PyTorch 版 EEGNet-8,2，输入 `(N,1,C,T)`，输出 logits `(N,2)` |
| `src/models/freeze.py` | C0–C3 冻结规则、BatchNorm 运行统计量固定、模块级 train/eval 切换 |
| `src/models/fbcsp.py` | FBCSP + LDA 基线：9 个 4 Hz 频带 → 每带 CSP → 对数方差 → 标准化 + LDA |
| `src/models/__init__.py` | 对外入口 `build_model` / `apply_candidate` / `freeze_bn_running_stats` / `FBCSPLDA` |
| `src/training/inputs.py` | 输入检查（类别、采样率、通道数、NaN）与下标检查 |
| `src/training/checkpoint.py` | 检查点保存/读取、元数据、权重/产物摘要（sha256） |
| `src/training/trainer.py` | `train_source` / `train_candidate` / `predict_proba` / `extract_features`；早停指标可切换 |
| `src/training/baseline.py` | `train_fbcsp`：在给定下标上拟合基线并保存 pickle + 元数据 |
| `src/training/train.py` | 统一命令行入口：`source` / `adapt` / `fbcsp` / `predict` 四个子命令 |
| `configs/models/eegnet_source.json` | 源训练配置（模型、输入定义、超参数） |
| `configs/models/eegnet_candidates.json` | C0–C3 候选配置（可训练范围与超参数） |
| `configs/models/fbcsp_lda.json` | 传统基线配置（频带、m 个空间滤波器、LDA 收缩） |
| `tests/test_models_eegnet.py` | 形状、概率列序、冻结范围、BN 冻结、max_norm、输入校验 |
| `tests/test_training_interface.py` | 检查点摘要稳定性、C0/C1/C2 权重变化范围、共用源摘要、早停指标 |
| `tests/test_fbcsp.py` | 频带合法性、特征维度、可分数据可学、概率列序、确定性、产物与元数据 |

### 官方来源与差异

- 论文：Lawhern et al., EEGNet, arXiv:1611.08024v4；
  doi:10.1088/1741-2552/aace8c。
- 官方代码：`https://github.com/vlawhern/arl-eegmodels` 的 `EEGModels.py`
  （政府部分 CC0 1.0，其余 Apache-2.0），本文档与代码均按该文件的 `EEGNet` 函数核对。

| 项目 | 官方（Keras） | 本实现（PyTorch） | 说明 |
| --- | --- | --- | --- |
| 第 1 层时间卷积 | `Conv2D(F1,(1,kernLength),same)` | `Conv2d(1,F1,(1,64),padding="same")` | 一致；默认 `kernLength=64` 对应 128 Hz |
| 空间卷积 | `DepthwiseConv2D((Chans,1),D)` | `Conv2d(F1,F1*D,(C,1),groups=F1)` | 一致 |
| 第 2 块 | `SeparableConv2D(F2,(1,16),same)` | 深度 `(1,16)` + 1x1 逐点 | 一致 |
| 池化 | `(1,4)`、`(1,8)` | `AvgPool2d((1,4))`、`(1,8)` | 一致 |
| 权重约束 | `max_norm(1.)`、`max_norm(0.25)` | `apply_constraints()` 每次更新后调用 | 数学定义一致；PyTorch 无对应层 |
| 输出 | `softmax` | logits，softmax 在 `predict_proba` | 交叉熵需要 logits，避免两处各写一遍 |
| BatchNorm | 默认 `eps=1e-3, momentum=0.99` | 显式设成同值 | PyTorch 默认 `1e-5/0.1`，不显式指定会引入未记录差异 |
| Dropout | `Dropout(0.5)` 默认 | 0.5，可配置 | 官方提醒 `SpatialDropout2D` 在 SMR 上掉点，未采用 |

默认参数量（实测输出）：58 通道 / 512 点（0–4 s @128 Hz）时 2 546 个；
63 通道 / 512 点时 2 626 个；58 通道 / 256 点时 2 290 个。

## 实际验证

环境：`C:\Users\13916\anaconda3\envs\BCI\python.exe`，Python 3.13.15，torch 2.14.0+cpu，
mne 1.13.2，**无 CUDA**。工作副本：`D:\BCI\shu-naodian-homework`。

### 1. 接口测试（synthetic，全部通过）

```powershell
cd D:\BCI\shu-naodian-homework
C:\Users\13916\anaconda3\envs\BCI\python.exe -m unittest discover -s tests -t . -v
```

结果：`Ran 38 tests ... OK`，退出码 0。覆盖：前向形状、概率列序=类别序、
C0/C1/C2/C3 可训练参数集合、BN `running_mean` 一步训练后不变、max_norm 生效、
越界标签 / 缺采样率 / 采样率不符 / NaN / 通道数不符均报错、检查点摘要可复算、
C0 权重与源完全一致、四个候选的 `source_weight_digest` 相同、
早停指标可切换（`val_loss` / `val_auc` / `val_bacc`）且每轮三项都记录、
AUC 与平衡准确率在可分 / 全错 / 全并列三组手算样例上正确、
FBCSP 的频带合法性 / 特征维度 / 可分数据可学 / 概率列序 / 确定性与产物元数据、
内层选参只用训练集（把训练集之外的标签翻转后，选出的 m 与预测完全不变）、
每类样本少于内层折数时报错。

### 2. 真实数据小规模自检（不是实验）

用 `sourcedata` 的 sub-001/ses-01 真实 BDF，取前 120 s 切成 60 个 2 s 窗，
8–30 Hz 带通 + 平均参考 + 重采样到 128 Hz；**标签是人为交替生成的**，
只验证管线与接口，不产生任何准确率结论。

```powershell
C:\Users\13916\anaconda3\envs\BCI\python.exe -m src.training.train source --data <tmp>\data.npz --split <tmp>\split.json --config <tmp>\cfg_source.json --out <tmp>\runs\src_01
C:\Users\13916\anaconda3\envs\BCI\python.exe -m src.training.train adapt --data <tmp>\data.npz --source-checkpoint <tmp>\runs\src_01\best.pt --candidate C2 --cal <tmp>\cal.json --config <tmp>\cfg_cand.json --out <tmp>\runs\c2_01
C:\Users\13916\anaconda3\envs\BCI\python.exe -m src.training.train predict --data <tmp>\data.npz --checkpoint <tmp>\runs\c2_01\best.pt --split <tmp>\split.json --out <tmp>\runs\c2_01_pred --features
```

三条命令退出码均为 0，产物：`best.pt` + `best.pt.meta.json` + `history.json` +
`config_used.json` + `train.log`；`predictions.csv` 列序为
`run_id,dataset,subject,session,trial_id,y_true,p_left,p_right,y_pred`；
`features.npy` 形状 `(10, 128)`。C2 适配日志显示可训练参数 6 个（`block2.*` 与 `fc.*`）。

自检中核对到的数据规格（已写进配置注释）：

- **依据**：数据集自带脚本 `code/pre-processed/preprocessed.m`，逐行核对：
  `pop_select` 去掉 `ECG/HEOR/HEOL/VEOU/VEOL` → 64 减 5 = 59；
  `pop_reref(EEG, 43)` 以第 43 导为参考、该导不再作为独立通道 → 58；
  `pop_eegfiltnew(0.5–40 Hz)` + `pop_eegfiltnew(49–51 Hz 陷波)`；
  `pop_epoch([0 4])` → 每试次 4 秒；`pop_resample(EEG, 250)` → **250 Hz**。
- **derivatives**（`.mat`）：`data` 形状 `(58, 1000, 200)` = **58 通道 / 250 Hz / 4 s（1000 点）/ 200 试次**，
  `labels` 为 `(1, 200)`，取值 1/2。153 个文件里 148 个是 200 试次，4 个是 199，1 个是 195，
  **不能把试次数写死 200**。
- **sourcedata**（`.bdf`）：**64 通道 / 1000 Hz**（`task-motorimagery_eeg.json` 的 `SamplingFrequency` 也是 1000），
  59 个 EEG + 1 个 ECG + 4 个眼电。
- **对 A 的硬约束**：derivatives 已经带通、陷波、去基线、重参考，**不得再滤一次波**；
  **队内 2026-12-12 决定改用 0–4 s 全窗**（`tmin=0.0, tmax=4.0`）：4 s × 128 Hz = **512 点**。
  注意全窗包含提示出现瞬间，可能混入视觉诱发成分，报告必须注明这一局限。
  重采样与裁剪属 A 的预处理，B 只校验并报错。

### 3. FBCSP + LDA 基线（协议 B 已定稿）

**协议（写死在 `configs/models/fbcsp_lda.json` 的 `selection` 段）**：
频带固定 4–40 Hz 共 9 段；`m_filters` 只在**外层训练集内部**用分层 5 折交叉验证从
`{1,2,3,4}` 里选（指标为平衡准确率，同分取更小的 m）；选完在全部训练样本上重拟合；
LDA 收缩固定 `auto`（Ledoit–Wolf），特征标准化只用训练集统计量；**测试集不参与任何选择**。

命令（在真实 derivatives 数据上跑通，退出码 0）：

```powershell
C:\Users\13916\anaconda3\envs\BCI\python.exe -m src.training.train fbcsp `
  --data <data.npz> --split <split.json> `
  --config configs/models/fbcsp_lda.json --out runs/B/fbcsp_01 --features
```

产物：`fbcsp.pkl` + `fbcsp.pkl.meta.json`（含 `artifact_digest`、`split_id`、输入定义、`selection`）、
`fbcsp.pkl.select_log.json`（各 m 的内层分数与被选中值）、
`pred/predictions.csv`（列序与 EEGNet 完全一致）、`pred/features.npy`（9 频带 × 2m 维）。

**自检（不是协议结果，不能引用）**：sub-001 在 0–4 s 全窗、128 Hz、自拟 50/50 划分下，
内层 5 折分数为 m=1 0.500 / m=2 0.520 / m=3 0.510 / m=4 0.530，选定 m=4，特征 72 维。

窗口敏感性检查（6 名被试，ses-01，自拟 50/50，m 由内层 3 折选）：

| 设置 | 测试平衡准确率均值 | 高于 0.5 的人数 |
| --- | --- | --- |
| 0–4 s @250 Hz | 0.673 | 5/6 |
| **0–4 s @128 Hz（队内决定采用）** | **0.672** | 5/6 |
| 0.5–2.5 s @128 Hz（旧方案） | 0.630 | 5/6 |

逐被试看，全窗在 3 人上更好（最高 +0.18），3 人略降（最多 −0.04），
sub-004 三种设置都在 0.46–0.47（该被试本次未做出）。因此队内决定采用 0–4 s 全窗，
并统一 128 Hz（与 250 Hz 差异可忽略，且能保持官方 `kern_length=64`）。

另外两项旧观察仍成立（0.5–2.5 s、旧划分）：训练 1.000 / 测试 0.530，说明 100 个训练样本下
FBCSP 明显过拟合；ses-01+02 → ses-03 训练 0.938 / 测试 0.495，跨会话接近随机。

以上都**不构成 E1 或任何正式结果**；正式数字必须等 A 的划分，并至少 3 个种子重复。

## 结果与解释

本次**没有**分类结果、没有 E1/E5 数字，也没有跑真实划分的源训练。

模块怎么用（给同组同学看的简短说明）：

- 输入：`X` 为 `(试次, 通道, 时间点)` 的 float32 数组，`y` 为 0/1（0=左手，1=右手），
  外加 `fs` 和 A 给的划分下标。模型内部只把它加一维通道变成 `(N,1,C,T)`。
- 输出：`predict_proba` 给出 `(N,2)` 概率，**第 0 列是左手、第 1 列是右手**，
  与 `CLASS_ORDER` 严格一致；`extract_features` 给出分类头之前的特征，供 C 的选择器用。
- 原理：EEGNet 先用 64 点时间卷积学频率相关的波形，再用深度卷积在**每个时间滤波器内部**
  学空间权重（等价于为每个频带学一组 CSP 式的空间滤波器），第二块用可分离卷积把各频带
  的特征重新组合，最后线性分类。`max_norm` 约束限制空间滤波器与分类头的权重范数，
  这是官方实现里防止小样本过拟合的关键一项，缺了它就不是官方 EEGNet。
- C0–C3：C0 全冻结（等于源模型），C1 只训分类头，C2 放开最后一个特征块 `block2` 加分类头，
  C3 全网络。所有候选共用同一源检查点，并用 `source_weight_digest` 互相核对；
  适配阶段 BN 的 `running_mean/var` 不再更新，保证候选之间不用不同的数据统计量。

## 交给谁

### 交给 A（运行源训练）

需要的输入：

1. `data.npz`：`X` `(N,C,T)` float32、`y` `(N,)` int（0/1）、`subject`、`session`、
   `trial_id`、`fs`。若你直接给数组，也可以调 `src.training.train_source(X=..., y=..., ...)`。
2. `split.json`：`{"split_id", "train_idx", "val_idx", "test_idx"}`。**划分必须由你给**，
   B 不会自己切数据；`val_idx` 用于源训练早停，`test_idx` 留给评估端。
3. 预处理版本：derivatives 已带通 0.5–40 Hz、陷波 49–51 Hz、去基线、以第 43 导重参考，
   **不要重复滤波**；只需裁 0–4 s 并重采样到 128 Hz（512 点）。`n_channels=58`、`fs=128` 已按
   `code/pre-processed/preprocessed.m` 核实，若你决定改用 sourcedata，请先告诉我，我改配置。

命令（已验证可跑的形态，参数路径换成你的真实划分文件）：

```powershell
C:\Users\13916\anaconda3\envs\BCI\python.exe -m src.training.train source `
  --data <你的 data.npz> --split <你的 split.json> `
  --config configs/models/eegnet_source.json --out runs/A/src_01
```

验收条件：`runs/A/src_01/best.pt.meta.json` 里 `source_subjects` 不含任何外层留出被试、
`split_id` 与你的划分一致、`weight_digest` 已记录；把该摘要回填给 B，B 用它跑 C1–C3。

### 交给 C（检查模型）

- 入口：`build_model` / `predict_proba` / `extract_features`；概率列序固定 0=左、1=右。
- 需要你确认的点：特征维度 `F2*T/32`（128 Hz、2 s 时是 128 维）是否满足选择器特征需求；
  C2 的「最后一个特征模块」命名为 `block2`，换 Conformer 时需重新指定并重测。

### 交给 D（检查比较条件）

- 四个候选的差异只有可训练参数范围与学习率，源检查点、校准样本、预处理必须一致；
  检查点里 `source_weight_digest` 相同才算同源。
- FBCSP + LDA 是**独立基线**，没有 C0–C3 的"同源"概念，比对时按"同预算、同划分、同测试集"对齐；
  它的 `predictions.csv` 列序与 EEGNet 完全一致，可以直接按 trial 键合并。
- `results.csv` 的指标由 D 计算，B 只产出 `predictions.csv`，不预先写任何分数。

## 剩余问题

1. **会话日期待核实**：derivatives 的通道数、采样率、滤波链已按 `preprocessed.m` 核实（58 / 250 Hz / 4 s），
   但它是"第几次采集"与"哪一天"的对应关系还没有证据，跨日结论必须先核对。
   另外 2C 的被试数：`preprocessed.m` 与 `transform.py` 都写 51，数据集 README 写 52/53，需 A 定稿。
2. **128 Hz 归属**：重采样属于 A 的预处理；B 只在模型端报错，不会偷偷重采样。
   若团队决定保持 250 Hz，需同时把 `kern_length` 改成 125（官方建议取采样率一半）并重测。
3. **本机没有 git**（首次提交时）：`code_version` 记为 `unknown(no-git)`。请在有 git 的环境设置
   `GIT_COMMIT` 环境变量或在装好 git 后重跑，否则「代码版本」这一项无法对应。
   首次内容是通过 GitHub API 取回的，对应远端 `main` 的 `3459d52`。
4. **尚未实现**：Conformer/E5、E1 汇总、真实首日折外预测。
   这些都依赖 A 的划分与预算样本，等接口到位再做。
5. **FBCSP 协议已定稿（方案 B）**：内层 5 折只在训练集内选 `m_filters`，LDA 固定
   `shrinkage="auto"`。若之后有人要改频带范围或收缩方式，必须同步改配置与本节，
   并重跑全部对照，否则基线不可比。
6. 超参数（学习率、轮数、dropout、FBCSP 频带）全部是初始值，必须在开发组数据上确认后固定并写回配置，
   当前数字不能当成结论。

## PR 草稿

标题：`feat(models): EEGNet-8,2 主干与 C0–C3 共享训练接口`

内容：

- 新增 `src/models/eegnet.py`：按 `vlawhern/arl-eegmodels` 的 `EEGModels.py` 复现 EEGNet-8,2，
  含 `max_norm(1.0)/(0.25)` 约束与 Keras 一致的 BN 超参；输出 logits。
- 新增 `src/models/freeze.py`：C0–C3 冻结范围、BN 运行统计量固定；最后特征模块由模型声明。
- 新增 `src/training/`：输入校验、检查点（含权重摘要与元数据）、源训练/候选适配/概率与特征接口、
  早停指标可配置（`val_loss`/`val_auc`/`val_bacc`，每轮三项都记录）、
  统一命令行入口 `python -m src.training.train {source,adapt,fbcsp,predict}`。
- 新增 `src/models/fbcsp.py` + `src/training/baseline.py` + `configs/models/fbcsp_lda.json`：
  传统基线（9 频带 CSP + 对数方差 + 收缩 LDA），与 EEGNet 共用输入与 `predictions.csv` 列序。
  协议 B 已写入配置：只用训练集内部 5 折选 `m_filters`，LDA 收缩固定 `auto`，选择过程写入
  `*.select_log.json`，并有测试保证测试集不参与选参。
- 新增 `configs/models/eegnet_source.json`、`eegnet_candidates.json`：超参数为待开发组确认的初始值；
  输入定义已按数据集自带 `preprocessed.m` 核实为 derivatives 的 58 通道 / 250 Hz / 4 s；
  **队内决定 0–4 s 全窗**（`tmin=0.0, tmax=4.0`），重采样到 128 Hz 后为 512 点。
- 新增 38 个接口测试（synthetic），并在真实 sub-001 数据上跑通 60 个 2 s 窗的前向、两步训练、
  检查点与预测导出，以及 FBCSP 的内层选参 + 拟合并导出预测；这些都不是实验结果。
- 限制：未在真实划分上训练；会话日期与被试数待 A 核实；
  首次提交时本机无 git，`code_version` 记为 `unknown(no-git)`。

由 B 本人执行提交、推送与 PR，本文件仅作描述草稿。
