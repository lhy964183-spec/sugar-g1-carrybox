# PartyMimic Refiner (`model_500.pt`) 上肢抖动定量诊断与解决方案

> **诊断对象**：[`videos/refiner_b11e9fe_500_by_regime/`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/refiner_b11e9fe_500_by_regime) 全部 8 种 `CarryBoxUnified_v5` 场景视频及对应模型 [`logs/carrybox_b11e9fe/stage1_refiner/model_500.pt`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/logs/carrybox_b11e9fe/stage1_refiner/model_500.pt)  
> **对照基线**：[`logs/ppo/b11e9fe/stage1_refiner/model_7000.pt`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/logs/ppo/b11e9fe/stage1_refiner/model_7000.pt)（PPO Refiner iter 7000）与 [`data/CarryBoxUnified_v5/`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/data/CarryBoxUnified_v5) 参考轨迹  
> **测试方法**：零改码 MuJoCo 闭环复现（`obj_err` 与原视频 [`summary.json`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/refiner_b11e9fe_500_by_regime/summary.json) 四位小数完全一致）+ 解析 Jacobian 速度分解（重组残差 `< 1e-6`）+ 4–25 Hz 频谱分析 + 200 Hz 接触力采样。

---

## 一、核心结论（一句话定性）

**视频中看到的主要是「手臂抖动」（核心震源在左右肘关节 `elbow_joint` 叠加肩部 `shoulder`），而不是手腕（手部）自身在抖。**

1. **部位占比（Jacobian 分解，8 场景均值）**：
   - **手掌末端位置抖动（`>4 Hz` 线速度 `12.84 cm/s`）**：**手臂（Shoulder + Elbow）贡献了 `82.7%` 的独立能量**（其中单是 **肘关节** 就占 **`63.6%`**，肩部占 `19.1%`），腰/腿合占 `16.1%`，**手腕全部 6 个自由度仅占约 `1.1%`**（在 `>8 Hz` 高频段，手臂仍占 **`71.9%`**，手腕仅占 `1.2%`）。
   - **手掌末端姿态抖动（`>4 Hz` 角速度 `0.765 rad/s`）**：同样以**手臂主导（`78.0%` 能量，其中肘占 `67.7%`）**，手腕自身仅占约 `11.7%`。
   - **运动链放大证据（躯干局部坐标系 `>4 Hz` 位移 RMS）**：`肩滚转 (0.12 mm)` → `肘 (1.89 mm)` → `腕 (3.75 mm)` → `手掌 (4.56 mm)`，可见 **82% 以上的末端位移抖动在到达手腕前就已经由肩肘运动放大生成**。
2. **强度与频段**：
   - `PM500` 的手掌高频抖动是 **`PPO7000` 的 `4.54 倍`**（`12.84` vs `2.83 cm/s`）、**参考轨迹 `REF` 的 `9.54 倍`**（`1.35 cm/s`）；在 `>8 Hz` 段更是高达 `PPO7000` 的 `4.03 倍`、`REF` 的 `21.1 倍`。
   - 抖动能量集中在 **`2–10 Hz`**（尤其是 `4–10 Hz` 占肘关节速度总能量的 **`61.8%`**，主震表现为约 **1.8–2.5 Hz 的周期性“松开—再猛夹”极限环震荡**及其 4–8 Hz 高次谐波）。
3. **关键物理特征**：
   - **非接触阶段几乎不抖，抱箱接触阶段抖动暴涨 13 倍**：悬空接近/释放阶段，`PM500` 肘关节抖动仅 `0.108 rad/s`（与 `PPO7000` 的 `0.085 rad/s` 几乎一致）；一旦进入抱箱接触阶段，肘关节抖动猛增至 **`1.414 rad/s`**（`qacc = 49.02 rad/s²`）。
   - **并非电机力矩饱和所致**：`shoulder` / `elbow` / `wrist_roll` 力矩饱和率为 **`0.0%`**，`4010` 腕俯仰/偏航电机饱和率也仅 **`0.021%`**。
   - **策略指令主动抽动（因果铁证）**：`PM500` 肘关节每步目标角跳变高达 **`6.50°/step`**（`PPO7000` 仅 `0.89°/step`），且动作变化量与关节加速度的相关性高达 **`0.935`**、与掌-箱接触力突变相关性高达 **`0.770`**——证明是**神经网络策略主动输出脉冲式猛夹指令**，5020 电机忠实执行了这一抖动。

---

## 二、定量测试数据与可视化分析

### 1. 三方总览对比（8 场景均值）

| 对比指标 | `REF` (参考轨迹) | `PPO7000` (iter 7000) | `PM500` (EMA, 视频同款) | `PM500_LIVE` (Live 权重) | `PM500 / PPO7000` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 手掌线速度抖动 `>4 Hz` (`cm/s`) | 1.35 | 2.83 | **12.84** | 13.24 | **4.54×** |
| 手掌线速度抖动 `>8 Hz` (`cm/s`) | 0.22 | 1.17 | **4.73** | 5.00 | **4.03×** |
| 仅接触阶段手掌线抖动 `>4 Hz` (`cm/s`) | — | 2.35 | **16.93** | 17.49 | **7.20×** |
| 仅非接触阶段手掌线抖动 `>4 Hz` (`cm/s`) | — | 3.37 | **3.43** | 3.74 | **1.02×** |
| 手掌角速度抖动 `>4 Hz` (`rad/s`) | 0.068 | 0.179 | **0.765** | 0.804 | **4.27×** |
| 手掌相对躯干位移抖动 `>4 Hz` (`mm`) | 0.47 | 1.17 | **4.56** | 4.85 | **3.90×** |
| 接触期单掌平均夹持力 (`N`) | 6.09 | **38.68** | 21.49 | 20.89 | 0.56×（夹持偏弱） |
| 接触期脱手帧占比 (`F < 0.5 N`) | 37.13% | **0.74%** | 4.71% | 5.35% | **6.36×** |
| 200 Hz 掌-箱通断跳变 (`次/clip`) | 5.5 | **31.9** | 136.5 | 158.3 | **4.28×** |
| `corr(Δq_target, qacc)` / `corr(Δq_target, ΔF)` | 0.660 / -0.099 | 0.625 / 0.333 | **0.935 / 0.770** | 0.934 / 0.734 | 策略主导特征显著 |

- 可视化图表 1：[jitter_fig1_jacobian_decomposition.png](file:///C:/Users/11978/.gemini/antigravity/brain/dd9ec0ba-a18f-4762-ba94-33442d30b894/jitter_fig1_jacobian_decomposition.png)（Jacobian 分组贡献与运动链放大图）

### 2. 上肢各关节分组抖动明细（8 场景均值）

| 关节分组 | 电机 / `action_scale` | `PM500` 目标角跳变 (`°/step`) | `PPO7000` 目标角跳变 (`°/step`) | `PM500` 速度抖动 `>4Hz` (`rad/s`) | `PM500` 接触 vs 非接触 (`rad/s`) | `PM500` `qacc` (`rad/s²`) | 力矩饱和率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Elbow (`L/R_elbow`, 2 DoF)** | 5020 / `0.4386 rad` | **6.50** | 0.89 | **1.054** | **1.414** vs 0.108 (**13.1×**) | **49.02** | 0.0% |
| **Shoulder (6 DoF)** | 5020 / `0.4386 rad` | **3.01** | 0.96 | 0.230 | 0.300 vs 0.077 (3.9×) | 12.09 | 0.0% |
| **Wrist Roll (2 DoF)** | 5020 / `0.4386 rad` | 1.48 | 0.58 | 0.249 | 0.331 vs 0.051 (6.5×) | 13.80 | 0.0% |
| **Wrist Pitch/Yaw (4 DoF)** | 4010 / `0.0745 rad` | **0.58** | 0.45 | 0.239 | 0.319 vs 0.043 (7.4×) | 12.72 | 0.021% |
| **Waist (3 DoF)** | 7520/5020 | 2.14 | 1.06 | 0.191 | 0.231 vs 0.118 (2.0×) | 10.68 | 0.17% |

> **关键读数**：`Wrist Pitch/Yaw` 在策略指令端（`0.58°/step`）几乎与 `PPO7000`（`0.45°/step`）和参考轨迹（`0.52°/step`）一样平稳！腕关节在物理端出现的 `0.24 rad/s` 速度波动主要是受上游肘关节周期性撞箱反冲的耦合牵连，自身几乎不是抖动发起者。

- 可视化图表 2：[jitter_fig2_joint_spectrum.png](file:///C:/Users/11978/.gemini/antigravity/brain/dd9ec0ba-a18f-4762-ba94-33442d30b894/jitter_fig2_joint_spectrum.png)（14 关节明细、接触/非接触阶段对比与速度频谱图）

### 3. 8 场景视频复核时间戳定位（可直接对照三路对比视频查验）

以下列出各视频中 `PM500` 抖动最剧烈的时间窗口，全部落在 **抱箱接触阶段（`in_contact = True`）**，可直接在 [`videos/compare_ref_ppo7000_pm500_by_regime/`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/compare_ref_ppo7000_pm500_by_regime) 中对比右窗（`PM500`）与中窗（`PPO7000`）：

| 场景 (`regime`) | 最剧烈瞬间 `t` / 0.5s 峰值窗 | 峰值手掌抖动 (`cm/s`) | 接触通断跳变 (`PM500` vs `PPO`) | 对应对比视频 |
| :--- | :---: | :---: | :---: | :--- |
| `nominal_straight` | `t = 10.06s` / 窗 `t = 6.44s` | 96.1 (窗 RMS 33.0) | 139 vs 31 | [compare_01](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/compare_ref_ppo7000_pm500_by_regime/01_nominal_straight_train_data_0015.mp4) |
| `short_precision_place` | `t = 10.44s` / 窗 `t = 10.46s` | 59.6 (窗 RMS 21.5) | 99 vs 29 | [compare_02](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/compare_ref_ppo7000_pm500_by_regime/02_short_precision_place_test_data_0005.mp4) |
| `close_push_recovery` | `t = 14.46s` / 窗 `t = 16.42s` | 55.3 (窗 RMS 22.7) | 77 vs 31 | [compare_03](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/compare_ref_ppo7000_pm500_by_regime/03_close_push_recovery_train_data_0008.mp4) |
| `curved_lateral_approach` | `t = 13.68s` / 窗 `t = 13.72s` | 93.2 (窗 RMS 33.5) | 177 vs 37 | [compare_04](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/compare_ref_ppo7000_pm500_by_regime/04_curved_lateral_approach_test_data_0003.mp4) |
| `angled_turn_approach` | `t = 11.58s` / 窗 `t = 11.60s` | 96.5 (窗 RMS 35.0) | 149 vs 31 | [compare_05](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/compare_ref_ppo7000_pm500_by_regime/05_angled_turn_approach_val_data_0002.mp4) |
| `wide_turn_carry` | `t = 9.92s` / 窗 `t = 10.00s` | 76.0 (窗 RMS 31.9) | 149 vs 32 | [compare_06](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/compare_ref_ppo7000_pm500_by_regime/06_wide_turn_carry_train_data_0005.mp4) |
| `sharp_pivot_carry` (综合最剧烈) | `t = 18.30s` / 窗 `t = 24.18s` | 64.0 (窗 RMS 32.9) | 161 vs 20 | [compare_07](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/compare_ref_ppo7000_pm500_by_regime/07_sharp_pivot_carry_val_data_0001.mp4) |
| `long_sweep_multiturn` | `t = 20.82s` / 窗 `t = 18.56s` | 57.3 (窗 RMS 24.7) | 141 vs 44 | [compare_08](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/videos/compare_ref_ppo7000_pm500_by_regime/08_long_sweep_multiturn_val_data_0000.mp4) |

- 可视化图表 3：[jitter_fig3_timeseries_worst_clip.png](file:///C:/Users/11978/.gemini/antigravity/brain/dd9ec0ba-a18f-4762-ba94-33442d30b894/jitter_fig3_timeseries_worst_clip.png)（`data_0001_sub10` 时序震荡机制图）

> **时序机制解读**：在 `t = 20.8–24.5 s` 抱箱期间，每隔 `0.4–0.6 s`，`PM500` 的 `left_elbow_joint` 目标角逐渐松弛外张 → 掌-箱接触力从 ~30 N 跌至 **0 N** → 临界脱手瞬间策略突然输出 **+50°~+70° 的单步猛夹脉冲** → 双掌拍回箱面（接触力尖峰 40–65 N，手掌速度飙升 55–75 cm/s）→ 之后再次慢慢外张循环。而在 `t > 24.5 s` 放箱脱离接触后，曲线立即恢复丝滑。

---

## 三、根本原因深度剖析（按主次排序）

### 原因 1（核心根因）：抱箱阶段未学出“持续稳态夹持偏置”，陷入“临界脱手 → 猛夹拉回”的极限环震荡

从 `PPO7000` 与 `PM500` 的对比可见本质差异：
- 参考轨迹 `REF` 的肘关节在抱箱期约在 `68°–70°`（运动学贴合但几乎无压缩形变，因此在物理仿真里平均夹力仅 `6.09 N`、有 `37.1%` 步数脱触）；
- **`PPO7000`** 经过充分迭代后，学会了给肘关节一个 **稳态内收偏置（压低到 `~36°–42°`）**，从而维持 **`38.68 N`** 的充裕夹持力（脱手率仅 `0.74%`），彻底消除了接触切换震荡；
- **`PM500`** 处于训练早中期，在“关节位置跟踪奖励/动作正则（往 `~68°` 松弛位置拉）”与“掌心贴合/接触维持奖励（`0.045 m` 锐利核 + `hoi_contact`）”之间相互拉扯：
  - 夹紧力只维持在 **`21.49 N`**（贴近 0.75 kg 箱体静摩擦滑落临界点，加上训练中还有 `0.7–1.3x` 质量随机化与 `0.6–1.1` 摩擦随机化）；
  - 每当箱体重力/躯干晃动导致接触即将滑脱（`F -> 0 N`）时，[`hoi_task.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L1450-L1473) 中 **4.5 cm 高敏掌心核 + `palm_slip_weight=0.35` + 世界模型 `contact_head` 陡峭梯度** 触发巨大回拉梯度，驱动肘部剧烈猛夹。

### 原因 2（结构性放大器）：平滑正则按“归一化 `raw_action`”计算，对 5020 大 `action_scale` 的肩/肘约束比腕部弱 **34.7–86.6 倍**

查看 [`names.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/carrybox/names.py#L294-L310) 与 [`hoi_task.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L304-L313)：
- `elbow` 与 `shoulder` 使用 5020 电机，**`action_scale = 0.25 * 25.0 / 14.25 = 0.4386 rad`（25.13°）**；而 `wrist_pitch/yaw` 使用 4010 电机，**`action_scale = 0.0745 rad`（4.27°）**，两者差 **5.89 倍**。
- 在 [`hoi_task.py#L1326`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L1326) 中，`r_act_rate = -0.18 * (((raw_action - prev_raw_action) - ref_da) ** 2)` 是直接惩罚**未乘 `action_scale` 的归一化动作差**；同样 [`trainer.py#L2766-L2767`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/trainer.py#L2766-L2767) 中的 `residual_rate_weight=0.05` 与 `residual_jerk_weight=0.05` 也是在归一化动作空间。
- 折算到**物理目标角变化量 $(\Delta q_{\text{target}})^2$** 上，等效正则系数为 $w / s^2$：
  - `wrist_pitch/yaw` 还有 `extra_rate_weights = 1.5`，等效物理角度平滑惩罚为 $(0.18 \times 2.5) / 0.0745^2 \approx \mathbf{81.1\text{ rad}^{-2}}$；
  - `elbow` / `shoulder` 没有任何 `extra_rate_weights`（为 `0.0`），等效物理角度平滑惩罚仅为 $0.18 / 0.4386^2 \approx \mathbf{0.936\text{ rad}^{-2}}$——**对肘/肩物理角度跳变的惩罚强度比腕俯仰/偏航弱了 `86.6 倍`！**
- 叠加 0.4 m 的上臂+前臂力臂，策略宁可大幅猛抽肘关节（`6.50°/step`）来代偿调整掌心位置，也很少用高惩罚的腕关节（`0.58°/step`）。

### 原因 3（训练阶段因素）：`model_500.pt` 处于早中期（实际 BPTT 仅 468 iter）+ 上肢高探索方差（`0.30`）

检查 [`model_500.pt`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/logs/carrybox_b11e9fe/stage1_refiner/model_500.pt) 检查点元数据及 [`trainer.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/trainer.py#L85-L96)：
- 总计划迭代 `max_iterations = 3000`，当前仅在第 `500` iter（扣除前 `wm_warmup_iters = 32` iter 的世界模型预热，策略 BPTT 实际仅更新了 **468 iter**）。
- 训练起步配置了非对称探索标准差：**`arm_explore_std_init = 0.30`**（腿部仅 `0.12`，是腿部的 **2.5 倍**），且此时探索噪声尚未完全退火到 `explore_std_final_scale = 0.05`；Replay Buffer 中仍混有大量早期带噪声碰撞与 `contact_head` 尚未充分精准收敛时的滚动样本。
- 同时检查 `policy_state_dict`（EMA，`decay=0.995`）与 `live_policy_state_dict`：两者抖动指标接近（手掌 `>4Hz` 线抖动 `12.84` vs `13.24 cm/s`），说明并非单步优化器抖动，而是当前 500 iter 策略本身尚未收敛出稳态夹持解。

### 原因 4（次要协同因素）：世界模型 `H=32`（0.64 s）截断视野与非光滑接触拟合误差

- `SuperMimicTrainer` 每次想象滚动 `H = 32` 步（`0.64 s`），恰好与实测的 **0.4–0.6 s 拍击震荡周期同阶**。
- 当 `JointWorldModel`（当前 `wm_loss_ema = 0.0556`，`freeze_wm_norm_iters = 1000` 尚未冻结）对“刚性接触通断边界（掌离开箱面瞬间）”平滑预测存在误差时，短视野 BPTT 容易学出“快脱手再狠抓回来、只要在 0.64 s 内保持不掉即可”的短视策略，而不是全局高鲁棒的持续夹持偏置。

---

## 四、分级解决方案与改进建议

### P0｜零改码优先验证：先续训至 2000–3000 iter 观察自然收敛幅度

在修改任何代码前，建议先评估当前训练在 **1500 / 2000 / 3000 iter** 的表现（[`model_500.pt`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/logs/carrybox_b11e9fe/stage1_refiner/model_500.pt) 才走完 1/6 程，且 `explore_std` 与 `wm_norm` 均处于退火中）：
- **验证方法**：对 `model_1500.pt` / `model_3000.pt` 运行同一套诊断脚本，重点看 `elbow qvel_hp` 是否从 `1.05 rad/s` 下降、以及 `mean_N_in_contact` 是否像 PPO 一样自然抬升到 `30–40 N`、脱手率 `< 1%`。
- **预期**：若充分收敛后仍保留 `2–4x` 以上肘部抽动（因为 `86.6x` 的物理尺度失衡依然存在），再应用下方的 **P1 根本性修复**。

---

### P1｜训练侧根本修复（精准针对“肘/肩大 scale + 接触阶段猛夹 + 临界夹紧力不足”）

#### 1. 在 BPTT 动作平滑正则中按“物理目标角变化 `action_scale * Δa`”归一化加权（最重要）
- **位置**：[`source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L304-L313`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L304-L313) 与 [`L1322-L1374`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L1322-L1374)，以及 [`trainer.py#L2766-L2767`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/trainer.py#L2766-L2767)。
- **原理**：当前 `r_act_rate` 与 `res_rate_loss` / `res_jerk_loss` 只看 `raw_action` 差值，导致 `5020` 电机（`scale=0.4386`）的物理角速度/角加加速度约束比 `4010`（`scale=0.0745`）弱了 34–86 倍。
- **具体改法**：
  1. 在 `hoi_task.py` 中对 `shoulder` / `elbow` / `wrist_roll` 增加 `extra_rate_weights`（或直接对所有上肢关节改用物理目标角速率 $(\text{scale}_j \cdot (\Delta a_j - \Delta a^{\text{ref}}_j))^2$ 与 Jerk 惩罚，显式对 `elbow`/`shoulder` 赋予 `1.5–2.5` 的额外率权重）；
  2. 在 `trainer.py` 的 `res_smooth_sum` 与 `res_jerk_sum` 计算处，将 `(a_t - a_{t-1} - ref_da)` 乘以关节物理权重（特别是提高 `elbow` 与 `shoulder` 的 1 阶、2 阶平滑系数：例如 `residual_rate_weight: 0.05 -> 0.12`，`residual_jerk_weight: 0.05 -> 0.15`，并对 `elbow`/`shoulder` 加 2× 物理尺度系数）。
- **预期效果**：直接消除 `6.5°/step` 的单步猛冲指令（压低至 `< 1.0–1.5°/step`），把 4–10 Hz 肘部抽动削减 **70%–85%**，且不损伤低频正常跟随速度。

#### 2. 增加接触期双掌最小法向挤压缓冲 / 降低 `arm_explore_std_init`
- **降低上肢探索噪声**：[`trainer.py#L87`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/trainer.py#L87) 当前 `arm_explore_std_init = 0.30`（在 5020 `scale=0.4386` 下相当于每步标准差 **`7.5°`** 的随机探索噪声！），是肘部学会高抖动作的直接诱导。建议下调至 **`0.15`（与腿部 `0.12` 接近）**。
- **略微放宽掌心位置核宽度，鼓励“稳压接触”而非“擦边悬停”**：
  - 在 [`hoi_task.py#L1459-L1461`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L1459-L1461) 中，当前 `err_palm_p` 核宽度只有 `0.045 m`。由于参考轨迹中双手只是刚贴到箱面而几乎无向内预紧量（参考数据夹持力只有 `6 N`），过窄的 4.5 cm 位置核+强 `motion_joint_pos` 会抑制策略给出必要的肘部内扣预紧偏置，使其卡在 `21 N` 滑落边缘。
  - **建议**：在 `c_label == 1` 且箱子离地后，适当放宽 `err_palm_p` 核至 `0.06–0.07 m` 或微降手臂 `motion_joint_pos` 权重（保持手腕与掌心不滑移即可），同时加大 `palm_slip_weight`（`0.35 -> 0.60`）与接触保持概率权重，引导策略主动像 `PPO7000` 一样给出稳定的 ~30–40 N 夹持偏置，彻底消除“松开→掉力→猛夹”极限环。

#### 3. Stage 2 Tracker 蒸馏期同步继承并强化上肢平滑与物理带宽
- Stage 2 Tracker 仅使用 510-D 观测并通过 Teacher BC + BPTT 训练，若 Stage 1 Refiner 自身已通过上述修改消除了肘部极限环震荡，Tracker 的 BC 蒸馏起点将干净一个数量级；同时务必在 Tracker BPTT 中保留针对 `elbow`/`shoulder` 的物理角度 Jerk 正则，防止引入 40–60 ms 相机延时后重新激发 2–6 Hz 抱箱震荡。

---

### P2｜推理 / Sim2Sim / 上实机保护（立即可测试的护栏措施）

在不重训模型的前提下，若需验证对现有 `model_500.pt` 或其他策略抑制高频抽动的效果，可在推理端（部署控制器及 [`sim_runner.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/mujoco_verify/sim_runner.py#L1011-L1012)）对上肢关节施加轻量级动作平滑：
1. **一阶动作/目标角低通滤波（仅针对 `shoulder` / `elbow` / `wrist_roll` 等 5020 上肢关节）**：
   $$q^{\text{cmd}}_t = \alpha \, q^{\text{raw}}_t + (1 - \alpha) \, q^{\text{cmd}}_{t-1}$$
   - 取截止频率 $f_c \approx 6\text{–}8\text{ Hz}$（在 50 Hz 下 $\alpha \approx 0.43\text{–}0.50$），可大幅削弱 8–25 Hz 毛刺且相移仅 ~20 ms；**注意**：若底层周期本身是 ~2 Hz 的“松手-猛夹”极限环，单纯 6 Hz 低通只能削掉尖峰而不能根治 2 Hz 周期的松手趋势，**根本治本仍需 P0 继续收敛 + P1 消除肘部松弛倾向**。
2. **单步增量限幅（Slew-Rate Limiter）**：对 50 Hz 下的 `Δq_target` 做安全限幅（例如 `elbow` 限制单步不超过 `2.5°–3.0°/step`，对应 `125–150°/s`），避免 `6.5°/step`（极端峰值 `>20°/step`）的突发拍箱冲击损伤实机减速器与箱体。

---

## 五、已实施的 P1 训练端修复明细与验证记录

目前已正式实施上述 **P1 训练端抗抖动修复**，具体代码改动与验证如下：

| 修改文件 | 修改位置 | 修复内容与参数对比 | 设计意图 |
| :--- | :---: | :--- | :--- |
| [`hoi_task.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L303-L343) | `SugarHOITask.__init__` / `.to()` | 1. `_extra_rate_weights` 扩展为：`elbow = 3.0`、`shoulder = 2.0`、`wrist_roll = 1.5`（保留 `wrist_pitch/yaw = 1.5`、`ankle_roll = 1.2`）<br>2. 新增 `_res_smooth_joint_weights`（`elbow = 2.5`、`shoulder = 2.0`、`wrist_roll = 1.5`、其余 `1.0`）并在 `.to(device)` 中同步迁移 | 补偿 `5020` 上肢（`scale = 0.4386 rad`）与 `4010` 手腕（`scale = 0.0745 rad`）之间 86.6 倍的物理角速率惩罚失衡；兼容双卡 `--pipeline` |
| [`hoi_task.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L1462-L1481) | `compute_reward_and_termination` (`imagination_shaping=True`) | 骨盆系腕部位置核 `0.05 m -> 0.065 m`；接触期箱体系掌心位置核 `0.045 m -> 0.065 m` | 保留 ~1.5–2 cm 向内夹紧预压空间，鼓励学出稳态持续夹持力而非在零力边界循环脱手猛夹（同时保持 `imagination_shaping=False` 严格零改动） |
| [`hoi_task.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/hoi_task.py#L280) / [`trainer.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/trainer.py#L104) / [`train.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/supermimic/train.py#L217) | 默认配置与 CLI | `palm_slip_weight`: `0.35 -> 0.60` | 强化抱箱期掌-箱切向零滑移抑制 |
| [`trainer.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/trainer.py#L87-L96) & [`L1720-L1722`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/supermimic/trainer.py#L1720-L1722) | `SuperMimicTrainCfg` & BPTT loss | 1. `arm_explore_std_init`: `0.30 -> 0.15`<br>2. `residual_rate_weight`: `0.05 -> 0.12`；`residual_jerk_weight`: `0.05 -> 0.15`<br>3. `step_res_rate` 与 `step_res_jerk` 乘以 `l_task._res_smooth_joint_weights` | 抑制 5020 手臂 `7.5°/step` 早期大探索噪声，并在 BPTT 中对肘/肩 1 阶速率与 2 阶加加速度施加重点平滑 |
| [`train.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/supermimic/train.py#L252-L257) & [`L469-L473`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/supermimic/train.py#L469-L473) | CLI 参数 | 新增 `--arm_explore_std_init` 可选覆盖参数 | 方便命令行按需微调上肢初始探索方差 |
| [`test_partymimic_refiner_tracker.py`](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/tests/test_partymimic_refiner_tracker.py#L424-L497) | 回归单测 `Test 5` | 新增 `test_5_p1_upper_limb_anti_jitter_regularization()` | 校验默认值、逐关节权重、`.to("cpu")` 迁移、`imagination_shaping=False` 奖励零改动一致性及肘跳变惩罚 |

### 验证记录

1. **Python 语法编译**：`D:\pyenv\myenv\python.exe -m py_compile source/sugar_rl/sugar_rl/supermimic/hoi_task.py source/sugar_rl/sugar_rl/supermimic/trainer.py scripts/supermimic/train.py tests/test_partymimic_refiner_tracker.py` 通过（exit 0）。
2. **PartyMimic 全量集成与回归测试**：`D:\pyenv\myenv\python.exe tests/test_partymimic_refiner_tracker.py`（CUDA 环境）全部 5 项测试通过：
   - `[PASS] Test 1`: PartyMimic CarryBoxUnified Refiner (890-D) -> `auto_resume` -> Tracker (510-D) on `cuda`
   - `[PASS] Test 2`: Cross-format distillation verified (`BCPPO <- PartyMimic/RSL-RL` & `PartyMimic <- RSL-RL`)
   - `[PASS] Test 3`: Offline MuJoCo `_load_rsl_rl_policy` supports RSL-RL & PartyMimic (Refiner 890-D & Tracker 510-D)
   - `[PASS] Test 4`: `run_sugar_baseline_pipeline.py --dry-run` (ppo / partymimic / mixed) verified
   - `[PASS] Test 5`: P1 upper-limb anti-jitter weights, defaults, parity, and `.to(device)` verified
   - 输出：`ALL 5 PARTYMIMIC REFINER+TRACKER INTEGRATION TESTS PASSED!`

---

## 六、诊断产物索引

- 全量原始指标 JSON：[jitter_diagnosis_report.json](file:///C:/Users/11978/.gemini/antigravity/brain/dd9ec0ba-a18f-4762-ba94-33442d30b894/scratch/jitter_diagnosis_report.json)
- 诊断复现脚本：[diagnose_arm_vs_hand_jitter.py](file:///C:/Users/11978/.gemini/antigravity/brain/dd9ec0ba-a18f-4762-ba94-33442d30b894/scratch/diagnose_arm_vs_hand_jitter.py)
- 图 1（Jacobian 贡献分解 & 运动链放大）：[jitter_fig1_jacobian_decomposition.png](file:///C:/Users/11978/.gemini/antigravity/brain/dd9ec0ba-a18f-4762-ba94-33442d30b894/jitter_fig1_jacobian_decomposition.png)
- 图 2（14 关节明细、接触/非接触对比与频谱）：[jitter_fig2_joint_spectrum.png](file:///C:/Users/11978/.gemini/antigravity/brain/dd9ec0ba-a18f-4762-ba94-33442d30b894/jitter_fig2_joint_spectrum.png)
- 图 3（最剧烈场景 `data_0001_sub10` 时序机制图）：[jitter_fig3_timeseries_worst_clip.png](file:///C:/Users/11978/.gemini/antigravity/brain/dd9ec0ba-a18f-4762-ba94-33442d30b894/jitter_fig3_timeseries_worst_clip.png)
