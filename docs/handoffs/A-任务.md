# A：数据与工程（开发组 QC 交付）

日期：2026-12-20
范围：`src/openbmi.py`、`src/data/`、`splits/`、`configs/data/`、`tests/`
状态：开发组 38 人两日真实 QC 全部通过；封存 16 人未读取；未训练、未调参、无实验分数。

## 完成内容

复用 `src/openbmi.py` 的 `load_session`，完成离线运动想象段读取、标签字典核对、通道顺序与提示索引核对，以及开发组批量清单/QC/试次清单。当前处于**开发实验准备（数据核查）**阶段，未进入正式评估。

| 文件 | 作用 |
| --- | --- |
| `src/openbmi.py` | 离线会话加载器：切 0–4 s、1000→128 Hz 重采样、标签映射、形状/通道/完整性校验 |
| `src/data/__init__.py` | A 数据模块包标识 |
| `src/data/manifest.py` | 单人两日摘要、逐试次清单、QC 核对、批量聚合与落盘；CLI `python -m src.data.manifest` |
| `configs/data/openbmi_dev.json` | 协议口径、预算档位、标签映射、冻结后的 dev/holdout 名单 |
| `tests/test_openbmi_manifest.py` | 合成 payload 驱动的清单/QC 合同测试（8 例），不含真实被试数据 |
| `splits/manifest/` | 产物：`manifest.json`、`trials.csv`、`qc_summary.csv`（不入库） |
| `src/data/export_npz.py` | 导出开发组训练输入 `data.npz`：X/y/元数据，CLI `python -m src.data.export_npz` |
| `splits/data.npz` | 训练输入产物（不入库）：X `(7600,62,512)` float32、y、subject_id、session、trial_id、fs、channels |

### 本次改动说明（6 条）

1. **改哪些文件**：新增 `src/data/manifest.py`、`tests/test_openbmi_manifest.py`、`.gitignore`；`src/openbmi.py` 路径规则适配本地 `sess01/sess02` 子目录；配置填入冻结名单。
2. **输入**：`F:\eeg MI\sess01`、`sess02` 下 54 人两日 `EEG_MI.mat`，只读 `EEG_MI_train`。
3. **输出**：开发组 38 人的清单、QC 状态与 7600 条逐试次记录。
4. **验收**：缺会话、类别不足、试次重叠、越界、跨日通道不一致判 `fail`；合成测试 8 例通过；真实数据 38 人两日实跑复核。
5. **边界**：只读取、QC、清单；不重复滤波/标准化，不训练，不使用第二日标签选模型。
6. **纪律**：MAT 与权重不入库；封存组不读取标签；synthetic 测试不算真实结果。

## OpenBMI 协议核对

- **名单版本（2026-12-20 团队冻结）**：
  - 开发 dev（38）：1, 2, 7, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31, 32, 33, 34, 37, 38, 39, 40, 41, 42, 43, 46, 47, 48, 51, 53, 54
  - 封存 holdout（16）：3, 4, 5, 6, 8, 10, 15, 20, 27, 35, 36, 44, 45, 49, 50, 52
  - 按被试整体划分：同一人 sess01/sess02 归属同一组，不拆开；封存组冻结前不读取标签。
- **离线段**：只读 `EEG_MI_train`，不使用在线反馈段 `EEG_MI_test`；每日每人左右手各 50 试次。
- **标签字典**：原始 1=right、2=left；统一编码 0=left、1=right。映射表随清单另存。
- **通道顺序**：62 通道保留原序，不加入 EMG；跨日一致性在 QC 中显式核对。
- **时间窗与采样**：以 `t` 为提示索引，提示后 0–4 s；原始 1000 Hz 重采样到 128 Hz，每试次 512 点。
- **标准化分支**：EEGNet 用逐试次逐通道 z-score（`normalize=True`）；FBCSP 用 `normalize=False` 的重采样片段再进滤波器组（B 侧校验）。
- **首日预算与内折**：主预算每类 10，另测 5/20/50；低预算为高预算嵌套子集。预算索引与时间块折号属后续任务，本批未生成。
- **第二日权限**：第 2 日只用于评分，不用于早停、选择、对齐或 BatchNorm 更新。
- **其他数据集**：SHU 旧参数与 2a 预实验只供追溯；E6 外部数据另行冻结，不把 2a 预实验当终测。

## 实际验证

环境：本地 Windows，Python 3.12.5；numpy 2.5.5 / scipy 1.18.1；未装 torch（B/C 侧依赖）。

### 已运行命令与结果

```powershell
# 仓库根目录执行；数据在本机 F:\eeg MI，目录下含 sess01 / sess02 子文件夹
Set-Location "<仓库根目录>"

# 合成合同测试（mock 数据，无真实被试）
py -B -m unittest tests.test_openbmi_manifest -v
# Ran 8 tests — OK，退出码 0

# 单人两日真实检查（被试 1）
py -m src.openbmi "F:\eeg MI"
# sess01_subj01_EEG_MI.mat (100, 62, 512) [50, 50]
# sess02_subj01_EEG_MI.mat (100, 62, 512) [50, 50]

# 开发组批量清单 + QC（读配置 dev_subjects）
py -m src.data.manifest --root "F:\eeg MI"
# n_subjects 38 / n_pass 38 / n_fail 0 / failed_subjects [] / issue_counts {}
```

### 真实数据汇总（开发组 38 人）

| 指标 | 结果 |
| --- | --- |
| 通过被试 | 38 / 38 |
| 失败被试 | 无 |
| 试次总数 | 7600（sess01 3800，sess02 3800） |
| 标签分布 | left 3800，right 3800 |
| 通道数 | 62（每人两日一致） |
| 采样口径 | 1000 Hz → 128 Hz，0–4 s，512 点 |
| QC issue | 无缺会话、类别不足、重叠、越界、通道不一致 |

### 隔离核对

- 清单内 38 人编号与配置 `dev_subjects` 完全一致；
- 封存 16 人与 dev 交集为空，未被加载；
- 产物：`splits/manifest/manifest.json`、`trials.csv`、`qc_summary.csv`。

### data.npz 导出结果（开发组，标准化分支）

```powershell
# EEGNet：逐试次逐通道标准化，默认 splits/data.npz
py -m src.data.export_npz --root "F:\eeg MI"
# n_trials 7600 / shape [7600,62,512] / left 3800 / right 3800 / subjects 38
# sessions: {1: 3800, 2: 3800} / normalize=true / out splits\data.npz

# FBCSP：未标准化片段，默认 splits/data_raw.npz（与 EEGNet 文件名分开，避免覆盖）
py -m src.data.export_npz --root "F:\eeg MI" --raw
```

> `data.npz`、`data_raw.npz`、`splits/manifest/` 与 MAT 均为本机产物，不入库；交付时经群文件/网盘单独交 B/D。

- 字段：`X`(float32)、`y`(int64, 0/1)、`subject_id`、`session`、`trial_id`、`fs=128`、`channels`(62)、`normalize`(bool)、`dataset="OpenBMI"`；
- 校验：X 全部有限值，trial_id 唯一；X/y/subject_id/session/trial_id 长度完全一致；被试集合与配置 dev 一致，封存 16 人强制隔离，手动指定编号也拒绝读取；
- 标准化：默认逐试次逐通道 z-score（EEGNet 用）；FBCSP 未标准化片段用 `--raw` 导出。
- QC 存在失败被试时，`manifest` 命令返回非零退出码。

### 未运行 / 受限项

- torch 未安装：B/C 侧模型与训练测试需在对应环境补跑，本批未涉及。
- 预算索引、时间块折号尚未生成；未训练源模型、未跑 C0、未做 E6；无权重摘要、无预测与分数。
- 合成测试仅验证程序行为，不代表真实实验性能。

## 结果与解释

- **输入**：离线 MAT 目录 + 冻结后的开发被试编号。
- **输出**：每人两日文件摘要、QC 状态、逐试次清单（subject/session/trial_id/标签/提示索引）。
- **原理**：`load_session` 按提示索引切 0–4 s 并重采样到 128 Hz；清单在返回结果上做会话完整性、类别计数、试次不重叠、时间不越界、跨日通道一致性核对；试次带被试/会话/trial_id 元数据，供后续按被试隔离切分与按 trial_id 对齐。
- **范围**：本批结论仅限开发组 38 人读取完整性与一致性核查；封存组未评估，不构成分类性能结论。

## 交给谁

### 交 B（检查数据与后续 C0）

- 所需文件：本批 `manifest.json` / `trials.csv` / `qc_summary.csv`；后续 A 交 `data.npz`（X `(N,C,T)` float32、y `(N,)` 0/1、subject、session、trial_id、fs）与 `split.json`（`split_id`、`train_idx`、`val_idx`、`test_idx`）。
- 已验证命令：见上节；B 应重跑一个小样例复核读取与标签映射。
- 验收条件：源训练/验证名单不含外层留出被试；`split_id` 与划分一致；检查点记录权重摘要；C0–C3 共用同一源权重。
- 公共接口变更：无，`src/training/` 未改。

### 交 D（检查划分与 E6 口径）

- 后续 A 交：被试级名单、源训练/验证名单、首日嵌套预算索引、时间块折号；D 独立核查隔离、通道顺序、预算嵌套与类别齐全。
- E6：外部数据另行冻结，选择器特征用通道数无关摘要；2a 预实验不计入 E6。

## 剩余问题

1. **后续产物待生成**：首日 5/10/20/50 嵌套预算索引、时间块内折号尚未生成，属后续任务；`data.npz` 已导出。
2. **torch 环境**：B/C 训练与测试依赖 torch，版本待对应环境兼容性确认，A 不预设未经验证的版本。
3. **封存组未评估**：16 人数据保留，方案冻结后再按终测流程处理，本批不读取其标签。
4. **未核实项**：真实 MAT 中 EMG、rest 段等附加字段未纳入 EEG 62 导；以实测 `chan` 为准。
5. **未开始**：源模型训练、C0、E6 独立验证；无权重标识、无真实预测与分数。

## PR 草稿

标题：`feat(data): OpenBMI 开发组清单、QC 与试次清单批处理（A）`

内容：

- 新增 `src/data/manifest.py`：复用 `src/openbmi.load_session`，产出单人两日摘要、逐试次清单与 QC；失败条件覆盖缺会话、类别不足、试次重叠、越界、跨日通道不一致；批量聚合写入 `splits/manifest/`。
- 新增 `configs/data/openbmi_dev.json`：固定协议口径（62 通道 / 128 Hz / 0–4 s / 512 点）、预算档位 5/10/20/50 与标签映射；dev/holdout 名单经团队冻结。
- 新增 `tests/test_openbmi_manifest.py`：8 个合成接口测试覆盖 QC 失败分支、清单唯一性、CSV 列序与 CLI 行为；真实实验与合成测试分离。
- 新增 `.gitignore`：排除本地数据、MAT/权重与清单产物，MAT 不入库。
- 真实结果：开发组 38 人两日 QC 全部通过，7600 试次，左右各 3800，通道两日一致；封存 16 人未读取。
- 限制：未生成训练输入与预算/折号；torch 未装，B/C 侧测试待补跑；源训练、C0、E6 未开始。

由 A 本人执行提交、推送与 PR，本文件仅作描述草稿。
