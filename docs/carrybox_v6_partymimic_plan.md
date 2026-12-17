# `carrybox-v6-partymimic` 分支改造与两阶段 PartyMimic 训练方案

> [!NOTE]
> 本方案严格参考开源仓库 `misaka142/fusion`（`v3-carrybox-unified` 分支）以及本地 `origin/main`（`c488aa5`）已验证的 PartyMimic（`SuperMimic`）基础设施，在保持 `carrybox-v6`（`8c06412`）全部数据集与物理修复的基础上，新增一条同时使用 **PartyMimic** 优化 **Stage 1 Refiner（1000 回合）** 与 **Stage 2 Tracker（2000 回合）** 的独立分支。

---

## 一、方案目标与分支架构设计

### 1.1 分支隔离策略（基线保护 + 零冲突继承）

1. **基线起点**：直接从当前 `carrybox-v6` 分支最新提交 `8c06412` 切出新分支 **`carrybox-v6-partymimic`**，完整继承：
   - `data/CarryBoxUnified_v6` 全套 `196` 条高质量搬箱轨迹（`10.0 mm` 掌心预紧力、`0.115 rad` 掌面内扣角、`C2` 骨盆/膝盖平滑修复、对称镜像增强）；
   - [objects.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/assets/objects/objects.py) 与环境配置中的 PhysX/MuJoCo 双边一致橡胶-纸箱摩擦随机化；
   - [scene_builder.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/mujoco_verify/scene_builder.py) 中的官方 Unitree G1 原始配色。
2. **双分支隔离与双算法共存**：
   - `origin/carrybox-v6` 保持纯净的 `PPO + BCPPO` 基线不动，便于在同一 `CarryBoxUnified_v6` 数据集上做严格的算法消融对比；
   - 当前本地工作区中尚未提交的 11 处 RL 工程优化（[commands.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py) 预分配缓冲与严格成功追踪、关闭未使用的 200 Hz PhysX 冗余接触传感器、[train.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/sugar_rl/train.py) 非连续 GPU 的 Vulkan `active_gpu` 映射等，数学等价且显著提升采样吞吐）在创建 `carrybox-v6-partymimic` 分支时一并纳入提交，不影响远端 `origin/carrybox-v6`；
   - **零包名重构污染**：保留现有 `sugar_rl.dynamimic` 命名空间，不做 `dynamimic -> carrybox` 的全仓更名，确保与 [build_carrybox_v6_dataset.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/sugar_rl/build_carrybox_v6_dataset.py) 及 [test_carrybox_v6_dataset.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/tests/test_carrybox_v6_dataset.py) 100% 兼容；
   - 新分支同时支持 `--rl-algo partymimic`（默认主推）与 `--rl-algo ppo`（对照组），实现同构切换。

### 1.2 全流程训练与验证管线

```mermaid
flowchart LR
    D["CarryBoxUnified_v6 (196 clips)"] --> S1["Stage 1: PartyMimic Refiner (1000 iters, 890-D priv obs)"]
    S1 --> S15["Stage 1.5: Refiner EMA Rollout (rl_dataset)"]
    S15 --> S2["Stage 2: PartyMimic Tracker (2000 iters: 400 Imitation + 700 Transition + 900 Pure WM-BPTT, 510-D history obs)"]
    S2 --> S25["Stage 2.5: Tracker EMA Rollout (il_dataset)"]
    S25 --> S3["Stage 3: Diffusion Generator (1000 epochs)"]
    S1 --> MV["200 Hz MuJoCo Cross-Engine Verification"]
    S2 --> MV
    S3 --> MV
```

---

## 二、参考 `misaka142/fusion` (`v3-carrybox-unified`) 的核心机制与针对 `v6` 的关键升级

`misaka142/fusion`（`v3-carrybox-unified`）将 **SuperMimic 可微世界模型 + 有限时域 BPTT + 论文级双流策略** 与 SUGAR 的人-物搬箱框架结合，针对其 `5001` 回合原版实现与我们此前在 `v5` 上的实测教训，下表给出逐模块对照与针对 `v6`（`1000 / 2000` 回合）的定制升级：

| 核心模块 | `misaka142/fusion` 原版设计 | `carrybox-v6-partymimic` 移植与 `v6` 升级 | 工程收益与解决的问题 |
| :--- | :--- | :--- | :--- |
| **可微世界模型 (`JointWorldModel`)** | 84 维状态 `[root_pos(3), root_quat(4), q(29), root_v(3), root_w(3), qd(29), obj_pos(3), obj_quat(4), obj_v(3), obj_w(3)]` + 物理参数上下文 $\xi$；`1024×3` SiLU+LayerNorm 残差网络 + 4 子步 `0.625` 梯形积分 + `k=8` 自回归训练 + `hybrid` 混合软终止 | 完整移植，并将 `freeze_wm_norm_iters` 从写死的 `1000` 改为按阶段校准：**Refiner=`450`、Tracker=`1100`** | 避免在 `1000` 回合 Refiner 中 WM 运行归一化统计量全程不冻结导致的目标漂移 |
| **策略网络与优化器 (`EncDec` + `Muon`)** | 双流 `EncDecSuperMimicPolicy`（`2048,1024,512,256` 编码器 + `32`-D `tanh` 潜空间 + 解码器），解耦参考残差；`Muon` (5 步 Newton-Schulz, `muon_wd=0.10`) + `AdamW` + Polyak EMA `0.995` | 完整移植并默认启用；前 `25%` 环境走确定性 EMA 动作保护 `init_pool` 轨迹质量；支持单卡与 `--pipeline` 双卡异步重叠 | 消除参考姿态残差对下肢平衡和双手自适应夹紧的束缚，显著降低高频动作毛刺 |
| **价值网络 (`SuperMimicCritic`)** | `2` 头 `(512, 256, 128)` 悲观双 Critic（$\gamma=0.99, \lambda=0.95$），On-Manifold 想象轨迹 $\text{TD}(\lambda)$ 回归，输出裁剪 `(-25, 25)` | 完整移植；冷启动期（`iteration < wm_warmup_iters`）先用真实 GAE 拟合 Critic，再切入 On-Manifold 想象拟合 | 在 `H=32`（`0.64 s`）有限想象末端提供无过估计偏差的长期价值引导 |
| **可微运动学与防抖护栏 (`FastTreeKinematics` & `hoi_task.py`)** | 纯 PyTorch 29-DoF G1 运动学 + 解析观测/奖励引擎，含 `palm_slip_weight=0.35`、混合奖励对齐及基础平滑项 | 1. 核对 [g1_29dof_rev_1_0_with_rubber_hand.urdf](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf) 掌垫偏移与 `v6` 对齐<br>2. 对齐真实环境 `BaseRewardsCfg` 与 `hoi_task.py` 权重<br>3. 将参考角速度豁免速率惩罚扩展至**肘关节 (`0.9`) 与肩关节 (`0.4`)** | 消除真实 Critic 与想象 Actor 奖励尺度分裂；抑制 “肘/肩高频切换 ↔ 刚性掌垫回弹” 的 200 Hz 接触颤振 |
| **Tracker 模仿调度 (`bc_coef`)** | 从 iter `0` 起直接线性衰减（默认按 `5001` 回合的 `70%`即 `3500` 归零） | 新增 `bc_warmup_iters = 400` **全权重模仿平台期** + `bc_anneal_iters = 1100` 线性退火，配合 `delay_warmup_iters = 400` | 在 `2000` 回合预算下让 510 维因果学生网络先稳固对齐 890 维特权教师，再无震荡交接给闭环 BPTT |

### 2.1 真实环境与想象端全链路抗抖动对齐细则

借鉴 `fusion` (`c5dba61`) 的平滑与跟踪护栏设计，同步对齐 [base_refiner_env_cfg.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_refiner/base_refiner_env_cfg.py) 与 [base_tracker_env_cfg.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/base_tracker_env_cfg.py) 中的 `BaseRewardsCfg`，使其与 `hoi_task.py` 解析奖励严格一致：

- `joint_acc`: `-2.5e-7` $\to$ `-1.0e-6`
- `action_rate_l2`: `-0.10` $\to$ `-0.18`
- `motion_joint_pos`: `0.125` $\to$ `0.20`
- `motion_global_anchor_pos`: `0.25` $\to$ `0.45`
- `motion_body_pos`: `0.25` $\to$ `0.45`

同时在 `hoi_task.py` 中：
1. 保持 `extra_tau_weights` 仅作用于 `ankle_roll` / `wrist_pitch` / `wrist_yaw`（`3.0`），不额外加大肘/肩力矩惩罚，防止削弱静态抱箱夹持力；
2. 将带参考速度豁免（只惩罚偏离参考轨迹角速度的高频抖动增量，不压制正常搬运动作）的 `extra_rate_weights` 设为：`wrist_pitch/yaw = 1.5`、`ankle_roll = 1.2`、`elbow = 0.9`、`shoulder_ = 0.4`；
3. 开启 `CarryBoxUnified` 专属护栏：`box_level_weight = 0.35`（水平端箱）、`box_clearance_weight = 0.25`（最低角离地净空）与 `palm_slip_weight = 0.35`（接触期掌-箱切向零滑移），与 `v6` 数据集 `10.0 mm` 预紧力及 `22+ N` 静态夹持力形成互补。

---

## 三、Stage 1 Refiner（1000 回合）精细化训练调度设计

- **采样与更新通量**：默认 `num_envs = 4096`，`steps_per_env = 24`，每回合采集 `98,304` 步真实交互，1000 回合总计 `98.30M` 物理步；每回合执行 `16` 次 `k=8`（`batch_size = 2048`）世界模型更新与 `8` 次 `H=32`（`2048 × 32 = 65,536` 想象步）策略 BPTT 更新。

| 阶段 | 回合范围 | 占比 | 核心机制与关键超参数 | 物理与优化目的 |
| :--- | :--- | :--- | :--- | :--- |
| **R1：WM 与 Critic 冷启动预热** | `0 ~ 31` | `3.2%` (`32` iters) | `wm_warmup_iters = 32`；跳过策略 BPTT 梯度，累计完成 `512` 次 WM 更新与离线 GAE Critic 拟合 | 将世界模型位置误差压至 `wm_pos < 4 mm`、`wm_obj < 8 mm`，避免早期随机 WM 雅可比 $\nabla_{a_t}\hat{s}_{t+1}$ 破坏策略 |
| **R2：参考锚定 BPTT 攀升** | `32 ~ 449` | `41.8%` (`418` iters) | 全量开启 `H=32` 步（`0.64 s`）可微 BPTT + On-Manifold $\text{TD}(\lambda)$ Critic；`frontier_sample_frac = 0.40`；环境 `pool_warmup_steps = 200 * 24`（前 `200` 回合 100% 从 `v6` 参考帧起播） | 利用 40% 前沿起点集中攻克弯腰抱箱、原地转向（含 180° 转体）及放箱落地难点 |
| **R3：WM 冻结与低噪收敛** | `450 ~ 999` | `55.0%` (`550` iters) | `freeze_wm_norm_iters = 450` 冻结 WM 运行均值方差；`pool_minref_steps = 800 * 24` 在 `800` 回合将参考帧比例退火至 `pool_minref_ratio = 0.30`；探索噪声退火（`explore_std_final_scale = 0.05`，上肢从 `0.25 -> 0.0125`，下肢 `0.12 -> 0.006`） | 在 70% 自演化真实接触状态池和静态世界模型下精修无抖动平稳策略，通过 `EMA (0.995)` 导出 `model_999.pt` |

> [!TIP]
> 关于 `Stage 1.5 Refiner Rollout`：使用训练好的 Refiner EMA 权重在 `Sugar-G129dof-CarryBoxUnified-Refiner-Rollout` 中并行采样，`process_refiner_rollout.py` 会过滤非完整轨迹并执行末端速度平滑归零处理，产出高质量动力学可行数据集 `rl_dataset` 供 Stage 2 Tracker 使用。

---

## 四、Stage 2 Tracker（2000 回合）模仿学习预热与平滑过渡方案

### 4.1 为什么 Tracker 需要 “模仿预热 $\to$ 线性过渡 $\to$ 纯闭环 BPTT” 三段式？

Stage 1 Refiner（教师）拥有 `890` 维无噪特权观测（含未来 8 帧全身与箱体精确状态）；Stage 2 Tracker（学生）只能观测 `510` 维**因果历史与带扰传感输入**（过去 5 帧本体感知、`36` 维带噪高层速度指令，以及模拟 G1 机载相机 `25 Hz` 零阶保持、`40~60 ms` 延迟、`±2.5 cm / ±3°` 外参偏置、近胸盲区回退与 `±1.7°` IMU 倾斜偏置）。

在 `SuperMimicTrainer` 中，Tracker 的策略优化目标函数为：

$$\mathcal{L}_{\text{Tracker}}(\theta; k) = -\frac{1}{H}\mathbb{E}\!\left[\sum_{\tau=0}^{H-1} W_\tau \, r_\tau + W_H \, V_\psi^{\text{pess}}(\hat{s}_H)\right] + \lambda_{\text{BC}}(k)\cdot \frac{1}{H}\mathbb{E}\!\left[\sum_{\tau=0}^{H-1} \operatorname{sg}(W_\tau)\,\big\|\mu_\theta(o_{\tau}^{\text{trk}}) - \pi_{\text{teacher}}(o_{\tau}^{\text{priv}})\big\|_2^2\right] + \mathcal{L}_{\text{rate}} + \mathcal{L}_{\text{jerk}}$$

其中生存折现权重为：

$$W_\tau = \prod_{j=0}^{\tau-1} \gamma (1 - p_{\text{term}, j})$$

而分段行为克隆权重 $\lambda_{\text{BC}}(k)$ 由 `(bc_init_coef=1.0, bc_min_coef=0.0, bc_warmup_iters=400, bc_anneal_iters=1100)` 控制：

$$\lambda_{\text{BC}}(k) = \begin{cases} 1.0, & 0 \le k \le 400 \\ 1.0 - \dfrac{k - 400}{1100 - 400}, & 400 < k < 1100 \\ 0.0, & 1100 \le k < 2000 \end{cases}$$

### 4.2 Tracker 2000 回合四阶段协同调度时间轴（推荐黄金配比）

```mermaid
flowchart LR
    T1a["T1a (0~31, 32 iters): Pure Teacher BC + WM Transfer Warmup"] --> T1b["T1b (32~400, 368 iters): Full BC (w=1.0) + H=32 BPTT + Delay Ramp (0->target)"]
    T1b --> T2["T2 (401~1100, 700 iters): Linear BC Transition (1.0->0.0) + Pool Anneal (400->1600)"]
    T2 --> T3["T3 (1101~1999, 900 iters): Pure Closed-Loop WM-BPTT (BC=0) + Freeze WM Norm (@1100)"]
```

| 子阶段 | 回合范围 | 占用回合与比例 | `bc_coef` ($\lambda_{\text{BC}}$) | 世界模型与 BPTT 状态 | 延迟 / 状态池 / 噪声协同策略 | 核心设计依据 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T1a：纯 BC 冷启动与 WM 迁移** | `0 ~ 31` | `32` (`1.6%`) | 固定 `1.0`（纯单步监督 `256` 次更新） | `init_wm_from_teacher = True` 从 Refiner 热启动 WM；`wm_warmup_iters = 32` 先做 `512` 次学生轨迹 WM 对齐 | `delay_warmup_iters = 400` 保持低延迟；`pool_warmup_steps = 400 * 24`（100% 参考起点） | 让 510 维学生迅速学会基础站立与双臂跟踪，同时校准 WM 对学生分布的残差统计 |
| **T1b：全权重想象模仿学习平台期** | `32 ~ 400` | `368`（与 T1a 合计 **`400` 回合 / `20%`**） | 固定 **`1.0`** | 在 `H=32` 步可微世界模型展开每一步施加满权重教师 BC + 想象奖励辅助 | 因果动作/相机延迟由 `0` 线性爬升至设定值；`init_pool` 前 `400` 回合锁定参考起点 | PartyMimic 每回合有 `8 × 65,536` 步梯度更新，`400` 回合已提供逾 `2.09 亿` 步精确监督，既完全继承步态/夹持配合，又避免后期过拟合特权信息 |
| **T2：模仿 $\to$ 闭环物理平滑过渡期** | `401 ~ 1100` | **`700` 回合 / `35%`** | 线性衰减 **`1.0 -> 0.0`**（`-0.00143 / iter`） | 教师权重温和让位，闭环物理奖励（`palm_slip=0.35`, `box_level=0.35`, `box_clearance=0.25`, `rate=0.08`, `jerk=0.08`）接管 | 环境 `init_pool` 随 `pool_minref_steps = 1600 * 24` 逐步向学生 rollout 真实状态池过渡 | 700 回合温和斜坡可避免在大角度转体（`180°`）与起身瞬间因突然撤掉未来 8 帧视野而掉箱失稳 |
| **T3：纯闭环可微物理强化期** | `1101 ~ 1999` | **`900` 回合 / `45%`** | 固定 **`0.0`**（彻底脱钩特权教师） | 第 **`1100`** 回合触发 `freeze_wm_norm_iters = 1100` 冻结 WM 统计量，全纯闭环优化 | 满强度 `cmd_noise_scale = 1.0`、相机 ZOH/遮挡盲区与外推扰动；探索噪声线性退火至 `0.05×` + `EMA 0.995` | 当遭遇推箱或 Generator 指令偏移时，无偏参考教师动作不再最优；最后 `900` 回合专攻抗推恢复与 Sim2Gen 鲁棒性 |

> [!NOTE]
> 同步保留 PPO/BCPPO 对照兼容：若同一分支使用 `--rl-algo ppo` 跑 2000 回合 Tracker，`scripts/sugar_rl/train.py` 会按相同比例缩放 `BCPPO` 阶段边界（`bc_only_iters = 200`, `critic_warmup_iters = 400`, `full_ppo_iters = 1100`），保证算法消融实验在阶段划分上严格对齐。

---

## 五、逐文件实施清单

### 5.1 新增核心算法包与入口脚本（`[NEW]`）

| 文件路径 | 核心职责与实现要点 |
| :--- | :--- |
| **`source/sugar_rl/sugar_rl/supermimic/`** (`__init__.py`, `rotations.py`, `urdf_kinematics.py`, `networks.py`, `replay.py`, `env_bridge.py`, `hoi_task.py`, `trainer.py`) | 从 `origin/main`（`c488aa5`）并入完整 `supermimic` 包，并在上层注入两项 `v6` 关键增强：<br>1. `hoi_task.py` 增加 `elbow=0.9, shoulder_=0.4` 参考速度豁免速率平滑权重；<br>2. `trainer.py` 新增 `bc_warmup_iters=400`, `bc_anneal_iters=1100` 与按阶段校准的 `freeze_wm_norm_iters`，并核对 `urdf_kinematics.py` 掌垫相对 `wrist_yaw_link` 几何偏移与 [g1_29dof_rev_1_0_with_rubber_hand.urdf](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf) 一致。 |
| **`source/sugar_rl/sugar_rl/pickle_compat.py`** | 兼容历史与跨版本 NumPy/Pickle 离线加载（供 `analyze_rollouts.py` 使用）。 |
| **`scripts/supermimic/train.py`** | 阶段感知智能默认参数：Refiner 任务默认 `max_iterations=1000, wm_warmup_iters=32, freeze_wm_norm_iters=450, arm_explore_std_init=0.25, save_interval=200`；Tracker 任务默认 `max_iterations=2000, wm_warmup_iters=32, bc_warmup_iters=400, bc_anneal_iters=1100, freeze_wm_norm_iters=1100, delay_warmup_iters=400, residual_rate_weight=0.08, residual_jerk_weight=0.08, save_interval=200`。全部支持命令行覆盖，支持单卡及 `--pipeline` 双卡异步运行。 |
| **`scripts/supermimic/play.py`** | 加载 EMA 影子策略执行 `Sugar-G129dof-CarryBoxUnified-Refiner-Rollout` 与 `Tracker-Rollout`，导出 `trajectory_complete/*.pkl`。 |
| **`scripts/supermimic/analyze_rollouts.py`** | 统计 Rollout 轨迹完成率、关键步误差与物理越界。 |
| **`tests/test_partymimic_refiner_tracker.py`** | 本地零 IsaacSim 闭环单元测试：验证 890-D/510-D 观测、FK/奖励梯度、`1000` Refiner 与 `2000` Tracker (`32/400/1100/2000`) 调度与冻结边界、Teacher $\to$ Tracker 蒸馏续训、`sim_runner` 加载 `EncDec` EMA 权重及流水线 `--dry-run`。 |

### 5.2 现有文件改造清单（`[MODIFY]`）

| 现有文件 | 改动内容与兼容性约束 |
| :--- | :--- |
| [objects.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/assets/objects/objects.py) | 补充 `apply_dataset_box_spec(env_cfg, *motion_folders)`，显式引入 `from pathlib import Path` 并引用 `sugar_rl.dynamimic.names.BoxSpec`（规避历史 `NameError: Path`），完整保留 `v6` 的 `_spawn_usd_with_physics_material` 材质绑定。 |
| [base_refiner_env_cfg.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_refiner/base_refiner_env_cfg.py) & [base_tracker_env_cfg.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/base_tracker_env_cfg.py) | 同步 `BaseRewardsCfg` 中 `joint_acc`、 `action_rate_l2`、`motion_joint_pos`、`motion_global_anchor_pos`、`motion_body_pos` 五项权重与 `hoi_task.py` 对齐。 |
| [carry_box_unified_refiner_env_cfg.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_refiner/carry_box_unified_refiner_env_cfg.py) | 将自适应采样池退火步数由 20k PPO 尺度调整为适配 `1000` 回合：`pool_warmup_steps = 200 * 24`、`pool_minref_steps = 800 * 24`、`pool_minref_ratio = 0.30`；保留双边橡胶-纸箱一致摩擦 DR。 |
| [carry_box_unified_tracker_env_cfg.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/carry_box_unified_tracker_env_cfg.py) & [__init__.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/__init__.py) | 确保 `pool_warmup_steps = 400 * 24`、`pool_minref_steps = 1600 * 24` 精准对应 `2000` 回合 Tracker；补充并注册可选的 `RobotPerturbedRolloutPlayEnvCfg`（`Sugar-G129dof-CarryBoxUnified-Tracker-Rollout-Perturbed`）。 |
| [run_sugar_baseline_pipeline.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/sugar_rl/run_sugar_baseline_pipeline.py) & [train.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/sugar_rl/train.py) | 增加 `--rl-algo {ppo,partymimic}`、`--refiner-algo`、`--tracker-algo`、`--refiner-max-iterations`（`partymimic` 默认 `1000`）、`--tracker-max-iterations`（`partymimic` 默认 `2000`）、`--bc-warmup-iters 400`、`--bc-anneal-iters 1100`、`--partymimic-horizon 32`、`--partymimic-pipeline`；`--dataset-dir` 存在 `data/CarryBoxUnified_v6` 时默认指向 `v6`；当 `--num-gpus >= 2` 且为 `partymimic` 时自动开启双卡异步 Actor-Learner。 |
| [sim_runner.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/mujoco_verify/sim_runner.py) & [verify_model.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/mujoco/verify_model.py) | `_load_rsl_rl_policy` 原生识别 `policy_state_dict` 加载 PartyMimic `EncDec` EMA 权重；无 `--ref-dir` 时默认优先寻找 `data/CarryBoxUnified_v6`；完整保留 [scene_builder.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/mujoco_verify/scene_builder.py) 的官方 G1 原始配色。 |
| [colab_g4_sugar_carrybox_train.ipynb](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/notebooks/colab_g4_sugar_carrybox_train.ipynb) | 新增单卡 PartyMimic（`CarryBoxUnified_v6` + `1000` Refiner + `2000` Tracker）一键运行开关与命令单元。 |

---

## 六、训练与评估标准指令集（实施后可直接执行）

### 6.1 双卡服务器一键全流程（Refiner 1000 + Rollout + Tracker 2000 + Rollout + Generator 1000，开启双卡异步流水线）

```bash
python scripts/sugar_rl/run_sugar_baseline_pipeline.py \
  --rl-algo partymimic \
  --dataset-dir data/CarryBoxUnified_v6 \
  --work-dir outputs/carrybox_v6_partymimic_2gpu \
  --num-envs 4096 \
  --rollout-envs 1000 \
  --refiner-max-iterations 1000 \
  --tracker-max-iterations 2000 \
  --bc-warmup-iters 400 \
  --bc-anneal-iters 1100 \
  --save-interval 200 \
  --num-gpus 2 \
  --gpu-ids 0,1 \
  --partymimic-pipeline \
  --epochs 1000 \
  --resume
```

### 6.2 单卡服务器 / Colab 一键全流程

```bash
python scripts/sugar_rl/run_sugar_baseline_pipeline.py \
  --rl-algo partymimic \
  --dataset-dir data/CarryBoxUnified_v6 \
  --work-dir outputs/carrybox_v6_partymimic_1gpu \
  --num-envs 2048 \
  --rollout-envs 1000 \
  --refiner-max-iterations 1000 \
  --tracker-max-iterations 2000 \
  --bc-warmup-iters 400 \
  --bc-anneal-iters 1100 \
  --save-interval 200 \
  --num-gpus 1 \
  --epochs 1000 \
  --resume
```

### 6.3 分阶段独立训练与 MuJoCo 验证指令

```bash
# 1. 单独训练 Stage 1 Refiner (1000 iters)
python scripts/supermimic/train.py \
  --task Sugar-G129dof-CarryBoxUnified-Refiner \
  --num_envs 4096 --max_iterations 1000 \
  --freeze_wm_norm_iters 450 --horizon 32 \
  --motion_folder data/CarryBoxUnified_v6/train \
  --log_dir outputs/carrybox_v6_pm/stage1_refiner --headless --pipeline

# 2. 单独训练 Stage 2 Tracker (2000 iters: 400 模仿 + 700 过渡 + 900 纯闭环)
python scripts/supermimic/train.py \
  --task Sugar-G129dof-CarryBoxUnified-Tracker \
  --num_envs 4096 --max_iterations 2000 \
  --bc_warmup_iters 400 --bc_anneal_iters 1100 \
  --freeze_wm_norm_iters 1100 --delay_warmup_iters 400 \
  --residual_rate_weight 0.08 --residual_jerk_weight 0.08 \
  --motion_folder outputs/carrybox_v6_pm/refiner_rollout/rl_dataset/train \
  --teacher_motion_folder data/CarryBoxUnified_v6/train \
  --teacher_ckpt outputs/carrybox_v6_pm/stage1_refiner/model_999.pt \
  --log_dir outputs/carrybox_v6_pm/stage1_tracker --headless --pipeline

# 3. 本地 200 Hz MuJoCo 跨引擎验证与录屏
D:\pyenv\myenv\python.exe scripts/mujoco/verify_model.py \
  --model outputs/carrybox_v6_pm/stage1_refiner/model_999.pt \
  --ref-dir data/CarryBoxUnified_v6/test --clip data_184 --no-video
```

---

## 七、验证与验收标准

1. **本地代码与单元测试门禁（合并提交前必须 100% 通过）**：
   - 所有新增与修改 `.py` 文件 `py_compile` 零报错；
   - `tests/test_carrybox_v6_dataset.py`（5/5）与新建 `tests/test_partymimic_refiner_tracker.py` 全部通过，且新增断言覆盖 `Refiner(1000)` / `Tracker(2000: 32/400/1100)` 调度曲线、`freeze_wm_norm_iters` 触发及 `elbow=0.9, shoulder_=0.4` 防抖映射；
   - `run_sugar_baseline_pipeline.py --rl-algo partymimic --dataset-dir data/CarryBoxUnified_v6 --dry-run` 校验 5 阶段指令拼装精确无误；
   - 使用现有 PPO `model_7000.pt` 及构造的 PartyMimic `EncDec` EMA 检查点分别执行 [verify_model.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/mujoco/verify_model.py)，确认新老模型在 MuJoCo 中均可无缝加载且官方 G1 配色完好。
2. **服务器训练收敛门禁**：
   - **Stage 1 Refiner (`1000` iters)**：`wm_pos < 3.5 mm`、`wm_obj < 6.5 mm`、`t0_succ >= 0.90`；MuJoCo 抽样验证 `100%` 零摔倒零掉箱、`mean_obj_pos_err < 1.5 cm`、接触期手部 4 Hz 抖动 `< 6.0 cm/s`。
   - **Stage 2 Tracker (`2000` iters)**：Iter `0 ~ 400` 内 `bc_loss` 下降 `> 90%`；Iter `400 ~ 1100` `bc_coef` 线性归零过程中 `t0_succ` 无断崖下跌；Iter `1999` 最终模型在仅 510 维历史观测下 MuJoCo 测试集完赛率 `>= 90%` 且稳态抱箱无显著滑移。

---

## 八、待确认事项（请确认后开始拉分支实施）

1. **分支命名与本地提速改动合入**：新分支命名为 **`carrybox-v6-partymimic`**（直接从当前 `carrybox-v6` @ `8c06412` 切出），并将当前工作区中未提交的 11 项 RL 缓存/提速/多卡兼容改动一并合入新分支提交（保持远端 `origin/carrybox-v6` 纯净不变），是否认可？
2. **Tracker 2000 回合模仿与过渡配比**：采用 **`0~400` 回合（20%）全权重模仿学习预热**（其中前 `32` 回合为纯单步 BC + WM 分布校准）$\to$ **`400~1100` 回合（35%，共 `700` 回合）线性退火过渡** $\to$ **`1100~2000` 回合（45%，共 `900` 回合）纯闭环 WM-BPTT 强化 + WM 归一化冻结**，是否符合您的预期？（若偏好更早切入纯闭环，也可设为 `400 + 600 -> 1000` 归零，均可通过命令行自由覆写）。
3. **全链路抗抖动权重默认开启**：是否默认启用来自 `fusion` (`c5dba61`) 的 `BaseRewardsCfg ↔ hoi_task` 平滑权重对齐，以及肘/肩关节（`elbow=0.9, shoulder_=0.4`）参考角速度豁免防抖项？
