# Tracker Rollout 推力标签错配修复与 Generator Covariate Shift 解决方案

本文档记录了对 `CarryBoxUnified` 管线中两个关联问题的诊断、修复方案、改动文件清单及验证结果：
1. **Stage 2.5 Tracker Rollout 推力导致开环参考标签 $c_t$ 错配问题**
2. **Stage 3 Diffusion Generator 的 Covariate Shift（分布漂移）缓解方案**

---

## 一、问题 1：Tracker Rollout 推力与开环参考标签 $c_t$ 错配

### 1.1 根因分析

Stage 1.5（Refiner Rollout）产出的 `rl_dataset` 是按固定时间步索引的**静态开环参考序列**（`robot_50hz.npz`、`obj_motion_global_50hz.pkl`、`contact_labels_50hz.npy`）。在 [`MotionCommand`](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py) 中，Tracker Rollout 所采集的 36 维参考动作标签 $c_t = [\text{ref\_joint\_pos}(29), \text{ref\_root\_lin\_vel\_b}(3), \text{ref\_root\_ang\_vel\_b}(3), \text{ref\_contact\_label}(1)]$ 仅依赖当前 `self.time_steps` 查表，不随物理仿真中箱子或机器人的实时偏离而重规划。

此前 `CarryBoxUnified` 默认开启了 1 轮 `Sugar-G129dof-CarryBoxUnified-Tracker-Rollout-Perturbed`（[`RobotPerturbedRolloutPlayEnvCfg`](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/carry_box_unified_tracker_env_cfg.py)），包含三类扰动：
- `t=0` 初始位姿与关节抖动（`pose_range`: `x/y ∈ [-0.06, 0.06] m`, `yaw ∈ [-0.10, 0.10] rad`；`joint_position_range`: `[-0.03, 0.03] rad`）
- 全程随机触发的机器人速度推挤（`push_robot`: `x/y ∈ [-0.15, 0.15] m/s`, `yaw ∈ [-0.25, 0.25] rad/s`）
- 接触期箱子推挤（`push_object`: `x/y ∈ [-0.25, 0.25] m/s`, `z ∈ [-0.20, 0.20] m/s`, `roll/pitch/yaw ∈ [-0.45, 0.45] rad/s`）

这会造成严重的**输入状态 $s_t$ 与监督标签 $c_t$ 错配**：
- 在未抱起箱子（approach）阶段，机器人或起手位置被推偏后（只要未超过 `0.3 m` 终止阈值），`il_dataset` 记录的仍是**受扰动后的真实 `obj_pos_b` + 未受扰动时的原直行/抓取指令 $c_t$**；
- 这不仅无法教出正确的纠偏动作，还会与 v5 宽分布数据集（如 `close_push_recovery`、`curved_lateral_approach` 等 8 种工况）中具有真实几何自洽标签的轨迹相互冲突，劣化抓取对准精度。

### 1.2 解决方案

1. **清理 `RobotPerturbedRolloutPlayEnvCfg` 的标签错配源**（[`carry_box_unified_tracker_env_cfg.py`](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/carry_box_unified_tracker_env_cfg.py)）：
   - 移除 `pose_range`、`joint_position_range` 覆写（恢复干净初始化 `(0.0, 0.0)`）。
   - 移除全程触发的 `push_robot`（从 `RobotRolloutPlayEnvCfg` 继承为 `None`）。
   - 仅保留接触门控（`contact_label == True`）下的极轻度手持箱子扰动 `push_object`（`interval_range_s=(2.0, 3.5)`，线速度 `x/y ∈ [-0.12, 0.12]`, `z ∈ [-0.10, 0.10]`, 角速度 `roll/pitch/yaw ∈ [-0.25, 0.25]`）。
   - 收紧存活过滤阈值（`obj_pos: 0.15 m`, `obj_ori: 0.45 rad`, `anchor_pos: 0.20 m`），防止显著偏离的窗口混入 `il_dataset`。
2. **默认回归纯 Clean Tracker Rollout**：
   - 将 [`run_sugar_baseline_pipeline.py`](../scripts/sugar_rl/run_sugar_baseline_pipeline.py) 中的 `--perturbed-rollout-passes` 默认值由 `1` 改为 `0`（配合 v5 宽分布参考数据与 Stage 3 训练期流形噪声；若需开启接触期微扰可显式传 `>= 1`）。
   - 同步更新 Colab 训练脚本 [`colab_g4_sugar_carrybox_train.ipynb`](../notebooks/colab_g4_sugar_carrybox_train.ipynb) 中 `PERTURBED_ROLLOUT_PASSES = 0`。

---

## 二、问题 2：Generator 的 Covariate Shift（分布漂移）

在已扩增参考数据集分布的基础上，纯模仿学习（Diffusion Generator）在闭环推理时仍可能因自回归依赖、单帧缺少速度感知、重规划滞后和流形外噪声而发生分布漂移。针对项目代码实施了以下 5 项系统性改造，并通过开关/默认值保证对旧版 checkpoint 100% 向后兼容。

### 2.1 改动前后对比总览

| 维度 | 修改前（Baseline） | 修改后（当前版本） | 解决的核心问题 |
| :--- | :--- | :--- | :--- |
| **本体状态编码** | `use_last_action: True` 时丢弃 `joint_pos` 与 `project_gravity` | 新增 `use_proprio: True` 同时编码真实本体状态 + `last_action_dropout: 0.25` | 打破对 `last_action` 的自回归拷贝捷径（Causal Confusion） |
| **条件观测噪声** | 对 6D 旋转矩阵直接加独立高斯噪声（`0.015`），破坏正交性 | 6D 旋转采用 $SO(3)$ 轴角扰动（`0.03`）；`project_gravity` 加噪后重新单位化（`0.02`）；增强 `last_action` 连续维噪声（`0.025 / 0.045`），第 35 维接触位保持无噪 | 训练期条件噪声严格落在几何流形上，不引入虚假状态结构 |
| **时序观测窗口** | `n_obs_steps: 1`（`horizon: 8`） | `n_obs_steps: 2`（`horizon: 9`） | 让策略感知相邻两帧（0.1 s 间隔）的位置/姿态变化与漂移趋势 |
| **闭环重规划与平滑** | IsaacLab `generator_call_interval = 20`（0.40 s），硬切换 chunk | 统一为 `8` 步（0.16 s / 6.25 Hz），重叠区连续维 `[0:35]` 启用 Temporal Ensembling（`alpha = 0.65`），接触位 `[35]` 保持离散跳变 | 更快响应物理偏差，同时抑制高频重规划带来的 chunk 边界抖动 |
| **训练正则与选模** | `use_ema: False`、`val_every: 10000`、`monitor_key: train_loss` | `use_ema: True`、`val_every: 10`、`monitor_key: val_loss`（含空验证集/未对齐 epoch 防呆） | 防止模型过拟合完美轨迹细节，提升 EMA 推理稳定性 |

### 2.2 各项改造的技术细节

#### 1. 打破 `last_action` 拷贝捷径（`use_proprio` + `last_action_dropout`）
- **文件**：[`generator_state_encoder.py`](../source/sugar_il/sugar_il/model/encoder/generator_state_encoder.py)、[`sugar_il_wrapper.py`](../source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py)
- **实现**：
  - 在 `GeneratorStateObsEncoder` 中新增 `use_proprio: bool = False` 与 `last_action_dropout: float = 0.0`。
  - 当 `use_last_action=True` 且 `use_proprio=True` 时，额外通过 `proprio_state_net` 编码真实 `(joint_pos, project_gravity)`（32 维）。
  - token 拼接顺序保持为 `[obj_embedding, robot_embedding (last_action), proprio_embedding, target_embedding]`，使 `robot_embedding` 仍在索引 `1`，完全兼容 [`CrossAttention`](../source/sugar_il/sugar_il/model/diffusion/transformer_for_action_diffusion.py) 对 `last_action` token 的注意力掩码。
  - 训练阶段对 `robot_embedding` 按 **sample 粒度**施加整段 `T` 帧一致的 token dropout（`last_action_dropout=0.25`），强迫策略在 `last_action` 不可靠时学会依赖当前真实的物体与本体观测进行纠偏。
  - `GeneratorWrapper.load()` 通过 `.get('use_proprio', False)` 和 `.get('last_action_dropout', 0.0)` 安全读取，确保加载旧版 checkpoint 不受影响。

#### 2. $SO(3)$ 流形合法的 6D 旋转噪声与单位重力噪声
- **文件**：[`generator_dataset.py`](../source/sugar_il/sugar_il/dataset/generator_dataset.py)、[`CarryBoxUnified.yaml`](../source/sugar_il/sugar_il/config/task/CarryBoxUnified.yaml)
- **实现**：
  - 数据集中 `obj_ori_b` 与 `target_obj_ori_b` 的存储格式为列主序 6D 旋转 `[r00, r01, r10, r11, r20, r21]`（即第 0 列为 `rot6d[..., 0::2]`、第 1 列为 `rot6d[..., 1::2]`）。
  - 新增 `_perturb_rot6d_col_so3(rot6d, angle_std)`：先对两列做 Gram-Schmidt 正交化重构完整 $3 \times 3$ 旋转矩阵 $R$，再采样小角度轴角向量 $\omega \sim \mathcal{N}(0, \sigma^2 I_3)$ 通过 Rodrigues 公式构造 $dR \in SO(3)$ 并左乘 $R_{\text{pert}} = dR \cdot R$，最后取前两列转回 6D 表示。
  - `project_gravity` 叠加高斯噪声后执行 `F.normalize(..., dim=-1, eps=1e-6)` 保持单位球面约束；`last_action` 仅对 `0:29`（关节）和 `29:35`（速度）加噪，第 `35` 维 `contact_label` 保持严格干净。

#### 3. 短时历史观测 `n_obs_steps = 2` 与验证集 EMA 选模
- **文件**：[`train_generator_workspace.yaml`](../source/sugar_il/sugar_il/config/train_generator_workspace.yaml)、[`train_generator_workspace.py`](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py)
- **实现**：
  - 将 `n_obs_steps` 由 `1` 调至 `2`（`horizon = n_action_steps + n_obs_steps - 1 = 9`，10 Hz 采样间隔下提供过去 0.1 s 状态演化；[`process_tracker_rollout.py`](../scripts/sugar_rl/process_tracker_rollout.py) 已在 `rollout_start == 0` 时做了首帧复制 padding，推理端 `GeneratorWrapper._parse_action` 仍切片 `action[:, n_obs_steps - 1:, :]` 输出 8 个 10 Hz 动作插值到 36 帧 50 Hz 指令）。
  - 开启 `training.use_ema: True`、`training.val_every: 10`，将 `checkpoint.topk.monitor_key` 设为 `val_loss`。
  - 在 `TrainGeneratorWorkspace.run()` 保存 TopK checkpoint 前增加空验证集兜底与 `monitor_key in metric_dict` 检查，避免非 `val_every` epoch 触发 `KeyError`。

#### 4. 缩短重规划周期 + 连续维 Temporal Ensembling
- **文件**：[`commands.py`](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py)、[`base_inference_env_cfg.py`](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/base_inference_env_cfg.py)、[`carry_box_unified_inference_env_cfg.py`](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/carry_box_unified_inference_env_cfg.py)、[`sim_runner.py`](../source/sugar_rl/sugar_rl/mujoco_verify/sim_runner.py)、[`verify_model.py`](../scripts/mujoco/verify_model.py)
- **实现**：
  - 将 IsaacLab 推理端 `generator_call_interval` 从 `20` 步（0.40 s）缩短至 `8` 步（0.16 s / 6.25 Hz），与 MuJoCo 验证端对齐。
  - 在 IsaacLab（`MotionCommandCfg.generator_temporal_ensemble_alpha = 0.65`）与 MuJoCo（`MuJoCoVerifyConfig.temporal_ensemble_alpha = 0.65`，CLI 参数 `--temporal-ensemble-alpha`）中实现重规划重叠区融合：
    - 仅在已有前序 chunk 后的重规划（`blend_with_prev=True`）生效；reset/第 0 步不混合。
    - 对重叠区间 `[0:overlap]` 的前 `35` 维连续控制指令做指数加权：`alpha * new + (1 - alpha) * old_tail`。
    - 第 `35` 维 `contact_label` 不做加权平均，直接沿用最新 chunk 的值以保持接触切换干脆。

#### 5. 后续大扰动 Corner Case 的真标签 DAgger 建议
若后续闭环推箱测试中在特定大偏离工况下仍出现失败，不应通过给静态 `rl_dataset` 加大推力来采集数据，而应记录失败前的真实 `(robot_state, obj_pose, target_pose)`，调用 [`synthesize_full_cycle_carrybox_clip`](../source/sugar_rl/sugar_rl/carrybox/retarget.py) 从该真实状态重新合成**几何与接触标签自洽的恢复轨迹**，经 Refiner → Tracker Rollout 后增量并入 `il_dataset`。

---

## 三、改动文件汇总

| 文件 | 改动说明 |
| :--- | :--- |
| [`carry_box_unified_tracker_env_cfg.py`](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/carry_box_unified_tracker_env_cfg.py) | 清理 `RobotPerturbedRolloutPlayEnvCfg` 的 `push_robot` 与初始抖动，收紧过滤阈值与接触期 `push_object` 幅度 |
| [`run_sugar_baseline_pipeline.py`](../scripts/sugar_rl/run_sugar_baseline_pipeline.py) | `--perturbed-rollout-passes` 默认值改为 `0` |
| [`colab_g4_sugar_carrybox_train.ipynb`](../notebooks/colab_g4_sugar_carrybox_train.ipynb) | `PERTURBED_ROLLOUT_PASSES` 默认值改为 `0` |
| [`test_partymimic_refiner_tracker.py`](../tests/test_partymimic_refiner_tracker.py) | 增加默认 `perturbed_rollout_passes == 0` 与显式 `--perturbed-rollout-passes 1` 的 dry-run 断言 |
| [`generator_state_encoder.py`](../source/sugar_il/sugar_il/model/encoder/generator_state_encoder.py) | 新增 `use_proprio` 编码分支与训练期按样本 `last_action_dropout` |
| [`sugar_il_wrapper.py`](../source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py) | `GeneratorWrapper` 兼容加载 `use_proprio` / `last_action_dropout` 并传入本体状态 |
| [`generator_dataset.py`](../source/sugar_il/sugar_il/dataset/generator_dataset.py) | 新增 `use_proprio` 数据输出、`_perturb_rot6d_col_so3` 正交旋转噪声及 `project_gravity` 单位化噪声 |
| [`train_generator_workspace.yaml`](../source/sugar_il/sugar_il/config/train_generator_workspace.yaml) | 设置 `n_obs_steps: 2`、`use_proprio: True`、`last_action_dropout: 0.25`、`use_ema: True`、`val_every: 10`、`monitor_key: val_loss` |
| [`CarryBoxUnified.yaml`](../source/sugar_il/sugar_il/config/task/CarryBoxUnified.yaml) | 开启 `use_proprio: ${use_proprio}` 并调整各条件观测噪声幅度 |
| [`train_generator_workspace.py`](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py) | 增加 `TopKCheckpointManager` 对 `val_loss` 的存在性检查与空验证集回退 |
| [`commands.py`](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py) | `MotionCommandCfg` 新增 `generator_temporal_ensemble_alpha` 并在重规划时融合前 35 维连续指令 |
| [`base_inference_env_cfg.py`](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/base_inference_env_cfg.py) | 默认 `generator_call_interval` 由 `20` 调整为 `8` |
| [`carry_box_unified_inference_env_cfg.py`](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/carry_box_unified_inference_env_cfg.py) | 显式设置 `generator_call_interval = 8` 与 `generator_temporal_ensemble_alpha = 0.65` |
| [`sim_runner.py`](../source/sugar_rl/sugar_rl/mujoco_verify/sim_runner.py) | MuJoCo 闭环推理增加 `temporal_ensemble_alpha`（默认 `0.65`）与重置清理 |
| [`verify_model.py`](../scripts/mujoco/verify_model.py) | 新增 `--temporal-ensemble-alpha` CLI 参数 |
| [`test_generator_covariate_shift.py`](../tests/test_generator_covariate_shift.py) | 新增 5 项针对编码器、噪声流形、端到端前向/反向、旧 checkpoint 兼容性及 Temporal Ensembling 的单元测试 |

---

## 四、验证结果与使用注意事项

### 4.1 自动化验证结果

1. **语法与配置检查**：全部修改的 `.py` 文件 `py_compile` 编译通过；Colab Notebook JSON 与 `RobotPerturbedRolloutPlayEnvCfg.__post_init__` AST 检查通过。
2. **Generator Covariate Shift 单元测试**（[`tests/test_generator_covariate_shift.py`](../tests/test_generator_covariate_shift.py)）：
   - `GeneratorStateObsEncoder` `use_proprio` + per-sample `last_action_dropout` 行为测试通过；
   - `n_obs_steps=2` 端到端 `compute_loss` / `predict_action` / `_parse_action` 测试通过；
   - `_perturb_rot6d_col_so3` 正交性及 `_apply_obs_noise` 单位重力/干净接触位不变性测试通过；
   - 旧版 checkpoint（[`logs/carrybox_bc3d5ce_3/generator/epoch=300.ckpt`](../logs/carrybox_bc3d5ce_3/generator/epoch=300.ckpt)）向后兼容加载与推理测试通过；
   - Temporal Ensembling 数值逻辑与推理配置检查通过（`ALL 5 GENERATOR COVARIATE SHIFT TESTS PASSED!`）。
3. **PartyMimic Refiner+Tracker 集成测试**（[`tests/test_partymimic_refiner_tracker.py`](../tests/test_partymimic_refiner_tracker.py)）：
   - 全部 5 项测试通过（`ALL 5 PARTYMIMIC REFINER+TRACKER INTEGRATION TESTS PASSED!`）。

### 4.2 使用注意事项

- **需要重新训练 Stage 3 Generator**：由于启用了 `n_obs_steps=2` 与 `use_proprio=True`，新训出的 Generator 结构与旧权重不同，需重新运行 Stage 3（`scripts/sugar_il/train.py`）。
- **可复用现有数据集**：`il_dataset` Zarr 中已包含 `joint_pos` 与 `project_gravity` 字段，若现有 `il_dataset` 为干净数据则无需重跑 Stage 1/2；若此前使用了旧版带 `push_robot` 的扰动数据，建议以 `--perturbed-rollout-passes 0` 重新执行 `tracker_rollout` 生成纯净 `il_dataset`。
