# 共享接口与目录归属

遵循 [OpenBMI 主实验协议](OPENBMI.md)。OpenBMI 为主数据集。两天只读 EEG_MI_train，第一天校准，第二天评分。62 通道、128 Hz、提示后 0–4 秒。每类主预算 10，另测 5、20、50。只用开发组，未冻结名单不得读取封存数据。

## 目录归属

| 负责人 | 主要目录 | 共享责任 |
| --- | --- | --- |
| A | src/openbmi.py、src/data/、splits/、configs/data/、scripts/external/ | 环境与依赖整合、源训练调度、数据清单 |
| B | src/models/、src/training/、configs/models/ | 源训练和微调公共接口、检查点格式 |
| C | src/selection/、configs/selection/ | 选择器特征、拟合与选择接口 |
| D | src/evaluation/、src/baselines/selection/、configs/ablation/ | 指标、简单选择规则、统计与消融运行 |

各人维护对应 tests/ 子目录和 docs/handoffs/角色-任务.md。README、依赖文件、此文档和公共接口不同时各改一套；需求写到交接记录，由负责人整合。依赖选择先检查实际 Python/PyTorch 兼容性，不预设未经验证版本。

## 数据接口

`src.openbmi.load_session(path, normalize=True)` 返回 X、y、channels、starts。`class` 映射 1 右、2 左；输出标签 0 左、1 右。原始 1000 Hz，重采样后单日 100 × 62 × 512。EEGNet 使用默认标准化，FBCSP 传 `normalize=False`。按同一 trial_id 对齐。

A 输出 X 为 float32 的试次×通道×时间数组，y 为一维整数标签，左右手映射为 0/1。每个试次附 dataset、subject、session、trial_id、采样率、通道顺序、时间窗和预处理版本。标签原值与映射表另存，不按文件中出现顺序猜映射。

B 在模型入口显式转换为所需张量形状。不要在不同模块重复滤波、标准化或标签映射。类别不合法、采样率缺失、裁剪越界、通道不一致应报错，不静默补齐。

## 划分接口

A 保存开发/终测被试名单、外层/内层分组、源训练名单、伪目标名单及校准 trial_id。每类预算固定为方案中的档位，样本集合嵌套。每次训练保存完整名单与 split_id，D 负责独立核查隔离。

开发期推理和正式终测入口区分。测试标签由评估端读取，不作为选择器输入。无时间戳时不得根据 session 编号直接宣称跨天。

## 模型和候选接口

B 提供可配置的模型构造、源训练、候选适配、概率预测和特征提取接口；C、D 不各写一个训练器。源训练后交 A 运行，产物供同折次的所有候选复用。

检查点记录模型名、源训练和源验证被试、split_id、种子、输入定义、代码版本与权重摘要。C0 不更新；C1 只训练头；C2 的最后特征模块由 B 按实际主干命名并测试；C3 全网络微调。适配时固定 BatchNorm 运行统计。预测概率列严格对应 0/1。

## 选择和评估接口

沿用 `src.selection.batch.run_fold`，按数据集、主干、外层折、预算和种子分批。历史成绩字段为 `subject,split_id,checkpoint_id,budget_per_class,candidate,bacc`，每人每候选一行，分数范围为 0 到 1。

C 分开提供开发期拟合与部署期选择。部署输入只包含首日校准信息、候选折外预测和允许的模型摘要，禁止后续日标签与整批信号。训练目标、开发折 ID 和特征标准化来源留档。

D 的简单选择、集成与 C 的方法读取相同候选与同一试次。集成前按完整试次键对齐概率，缺项即报告；不能按行号拼接。消融使用 C 提供的配置开关，不复制改造一份算法。

## 批量实验交接要求

- OpenBMI 数据使用 A 最新导出格式。EEGNet 读取 `data.npz`，FBCSP 读取 `data_raw.npz`。旧文件缺 `normalize` 时重新导出。直接调用 `train_fbcsp` 需传 `data_normalized=data["normalize"]`，不得按文件名猜测。训练入口接受 `subject_id`，源训练需提供逐试次被试编号，训练与验证名单互斥，`source_subjects` 为两者并集。
- D 的 `split.json` 必须包含 `dataset` 和 `evaluation_trial_ids`。后者按留出被试编号字符串映射到第二日试次 ID 列表，从 A 的试次清单独立提取，不可由预测反推。保持同一被试编号格式。选择日志 `run_id` 与选中模型预测目录名一致。每个结果包只含一种主干、外层划分和种子组合。
- 先调用 `aggregate_seeds`，保留每项指标的 `*_seed_ids`，再调用 `paired_comparison_table`。同一被试两种方法有效种子组合不同则停止比较。

## 记录格式

- results：run_id、owner、status、dataset、subject、session、split_id、budget_per_class、backbone、candidate、selection_rule、pretrain_seed、sample_seed、finetune_seed、checkpoint_id、bacc、kappa、auc、config_path、git_commit。
- predictions：run_id、dataset、subject、session、trial_id、y_true、p_left、p_right、y_pred。
- selection_log：run_id、subject、budget_per_class、候选预测收益、稳定性惩罚、所选候选、特征版本、源权重标识。

完整运行元数据另保存 JSON，可含运行时间与资源测量。各人写独立 run_id 目录，禁止并发追加同一个 results.csv；D 按唯一键检查后汇总。失败指标为空，不能填 0；AUC 不可定义时说明原因。事后最佳候选单独保存，不进入选择输入。
