# SUGAR 项目二轮 Bug 排查与剩余缺陷报告

> **排查日期**：2026-12-04  
> **排查范围**：全仓库 72 个 `.py` 文件、全部 YAML 配置、`setup.py` / `pyproject.toml`、`train.sh` 与 `inference.sh`  
> **基线说明**：在 [BUG_AUDIT_REPORT.md](./BUG_AUDIT_REPORT.md)（首轮 `BUG-01` ~ `BUG-13`）与 [GENERATOR_NOISE_MATCHING_BUG.md](./GENERATOR_NOISE_MATCHING_BUG.md) 已落地修复的基础上进行二次全量复核。  
> **方法与边界**：基于全量源码逐行通读、端到端生命周期与张量流推演、AST 静态模式检查、`py_compile` 编译检查、6 任务 × 3 阶段配置交叉比对，以及纯 Python 数学/时序仿真；本机未安装 IsaacLab / PyTorch / GPU 训练环境（详见第 6 节）。

---

## 1. 端到端流水线剩余缺陷分布

```mermaid
flowchart LR
    R["Refiner 训练<br/>(train_refiner)"] --> RR["Refiner Rollout<br/>& process_refiner_rollout"]
    RR --> T["Tracker 训练<br/>(BCPPO)"]
    T --> TR["Tracker Rollout<br/>& process_tracker_rollout"]
    TR --> G["Generator 训练<br/>(sugar_il)"]
    G --> INF["联合推理<br/>(Inference)"]

    R -.- N2["NEW-02: body_pos_relative_w 未初始化<br/>step-1 全量误终止"]
    RR -.- N7["NEW-07: motion_id 索引 vs<br/>文件夹名解析整数错配风险"]
    T -.- N1["NEW-01: teacher_motion=None 崩于观测初始化<br/>NEW-04: step=1000 alpha=0 仍开 adaptive LR<br/>NEW-05: --resume 忽略 --log_dir"]
    TR -.- N8["NEW-08: 空输入前已清空 il_dataset"]
    G -.- N3["NEW-03: resume 差 1 错位 / 缺 optimizer /<br/>debug=True 崩溃"]
    INF -.- N6["NEW-06: ObservationManager.__init__<br/>误触发 16 步无效扩散采样<br/>NEW-09: inference.sh 缺严格模式"]
```

---

## 2. 首轮报告（`BUG-01` ~ `BUG-13`）复核状态对照表

| 历史编号 | 当前状态 | 说明 / 关联剩余缺陷 |
|---|---|---|
| **Noise Matching** | ✅ 已修复 | 默认关闭（`noise_assignment_enabled: False`），增加 `detach`、方阵/非有限值校验与显式 scatter |
| **BUG-01a / 01b / 01c** | ⚠️ 基本修复，有轻微残留 | 已通过 `_executed_command_history` 移位寄存器 + `_generator_chunk_step` + 延迟初始化解决步 0 全零、`last_action` OOD 与 80 ms 滞后；但 `__init__` 默认置 `_generator_needs_reset=True` 会触发一次无效扩散采样（见 **NEW-06**） |
| **BUG-02a** | ⚠️ 部分修复 | Stage 2（`500..999`）已固定 LR，但 `update_step == 1000` 时 `alpha == 0.0` 仍开启 `adaptive` KL，Stage 3 初期仍有 LR 飙升风险（见 **NEW-04**） |
| **BUG-02b** | ⚠️ 部分修复 | `train.py` 已在 `runner.load()` 后同步 `runner.alg.update_step = runner.current_learning_iteration`，但 `--resume` 忽略 `--log_dir` 且不支持直接 `--checkpoint` 路径（见 **NEW-05**） |
| **BUG-02c** | ⚠️ 修复不完整 | `BCPPO(teacher_ckpt=None)` 已放行且 `update_step >= 2000` 已跳过 teacher 前向，但 `BaseObservationsCfg.teacher` 在 `teacher_motion_folder=None` 时仍直接 `AttributeError` 崩溃（见 **NEW-01**） |
| **BUG-03** | ✅ 已修复（有小边界） | 全部 6 处 `torch.load` 均已补齐 `weights_only=False`；少数路径仍缺 `map_location`（见 **NEW-05**、**NEW-09**） |
| **BUG-04** | ⚠️ 基本修复，有潜在风险 | 已去除 `MotionLoader` 二次 `sorted()`、补齐 `min(t_robot, t_obj, t_contact)` 与 `use_teacher=True` 独立截断；但 `motion_id` 位置索引与文件夹名解析整数对齐仍有前提假设风险（见 **NEW-07**） |
| **BUG-05** | ✅ 已修复 | `MotionLoader` 对超长帧保持末帧姿态与单位四元数，且 `_clamped_time_steps` 统一截断 |
| **BUG-06** | ✅ 已修复（有小边界） | Rollout 改为 `rollout_finished` 标志正常 `break`（退出码 `0`）、增加 step-0 重试上限、`train.sh` 已加 `set -euo pipefail`；`inference.sh` 仍缺严格模式（见 **NEW-09**） |
| **BUG-07** | ✅ 已修复（有小边界） | `process_tracker_rollout.py` 已调整为先 start/end padding 再构造 `last_action`；但 `zarr.open(..., mode='w')` 仍在空输入校验之前（见 **NEW-08**） |
| **BUG-08** | ⚠️ 部分修复 | `ema` 配置段、验证使用 `ema_model`、`is_last_batch` 与 Top-K 保存前 `wait_for_saving_thread()` 已修复；但 `resume=True` 存在 `epoch`/`global_step` 差 1 与缺 `optimizer` 问题，`debug=True` 会崩溃（见 **NEW-03**） |
| **BUG-09** | ✅ 已修复 | `generator_call_interval=None` 已按 50 Hz 计算回退值并补充 `[1, max_action_steps]` 校验 |
| **BUG-10** | ✅ 已修复 | `rot6drow_to_quaternion()` 已升级为 Shepperd 四分支无奇异实现（纯 Python 506 组随机 + 180° 边界测试 `min |dot| = 1.0000000000`） |
| **BUG-11** | ✅ 已修复 | `find_first_stable_frame` 已改为 `range(T - window_size + 1)`，空输入目录改为抛 `RuntimeError` |
| **BUG-12** | ✅ 已修复 | `sugar_il` 与 `sugar_rl` 的 `setup.py` 均已改为 `find_packages()` 并移除冲突的 `install_requires=[]` |
| **BUG-13** | ✅ 已修复 | 重复 `@configclass`、`--distill_experiment` 默认值与 `debug_vis` 物体可见性恢复均已修正 |

---

## 3. 剩余 / 新增 Bug 总览表

| 编号 | 级别 | 类型 | 所属模块 | 精确位置 | 摘要 | 影响阶段 |
|---|---|---|---|---|---|---|
| **NEW-01** | 高 | 修复残留 | `sugar_rl` | `source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/base_tracker_env_cfg.py:147, 268-294`<br>`source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1566-1584, 1622-1626`<br>`source/sugar_rl/sugar_rl/tasks/locomanip/mdp/observations.py:248-620` | `Tracker` / `Tracker-Rollout` 不传 `--teacher_motion_folder` 时，`ObservationManager` 调用 `teacher_*` 观测直接抛 `AttributeError: 'NoneType'` | Tracker 独立评估 / Rollout |
| **NEW-02** | 高 | 新增缺陷 | `sugar_rl` | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:283-285, 1270-1370, 1495-1505`<br>`source/sugar_rl/sugar_rl/tasks/locomanip/mdp/terminations.py:44-51`<br>`source/sugar_rl/sugar_rl/tasks/locomanip/mdp/rewards.py:29-49` | `body_pos_relative_w` / `body_quat_relative_w` 未在 `_resample_command()` 初始化，首次 `env.reset()` 后第 1 步全量 env 触发 `ee_body_pos` 误终止且第 1 步 reward 失真 | Refiner / Tracker 训练、Rollout 与 Play |
| **NEW-03** | 高 | 修复残留 / 新增 | `sugar_il` | `source/sugar_il/sugar_il/workspace/train_generator_workspace.py:57-58, 140-176, 201-208, 369-406`<br>`source/sugar_il/sugar_il/config/train_generator_workspace.yaml:23, 94, 131` | `save_checkpoint()` 早于 `epoch`/`global_step` 自增导致续训重跑末轮且调度器差 1 步；默认首训排除 `optimizer`；`training.debug=True` 在未传 `num_epochs` 时直接 `TypeError` 崩溃 | Generator 续训 / 调试 |
| **NEW-04** | 中 | 修复残留 | `sugar_rl` | `source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:65-68, 161-195, 263-273` | `update_step == 1000` 即开启 `adaptive` KL 调度，但此时 `alpha == 0.0`（PPO `surrogate_loss` 权重仍为 0），Stage 3 初期 20 个 minibatch 内仍可能将 LR 拉升至 `1e-2` | Tracker 训练 |
| **NEW-05** | 中 | 修复残留 / 新增 | `scripts` | `scripts/sugar_rl/train.py:181-223, 248` | `--resume` 固定在 `logs/rsl_rl/<experiment_name>` 查找 checkpoint，忽略 `--log_dir` 且不支持直接 `--checkpoint` 路径；`load_from_distillation` 的 `torch.load` 缺 `map_location` | Refiner / Tracker 续训 |
| **NEW-06** | 中 | 修复残留 | `sugar_rl` | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:433-446, 1596-1606` | `_generator_needs_reset` 初始为全 `True`，`ObservationManager.__init__()` 探测观测形状时会在 `env.reset()` 之前对未初始化状态执行一次完整的 16 步扩散采样 | 联合推理初始化 |
| **NEW-07** | 中 | 潜在缺陷 | `sugar_rl` / `scripts` | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:213-236, 605, 1023`<br>`scripts/sugar_rl/process_refiner_rollout.py:159` | Refiner rollout 按排序后的 0-based 位置索引命名 `motion_{idx}`，而 Tracker 用文件夹名解析整数匹配 `teacher_motion_folder`；目录编号不连续、非 0 起始、未补零或 `>= 1000` 时会丢数据或静默错配 | Tracker 蒸馏对齐 |
| **NEW-08** | 低 | 新增缺陷 | `scripts` | `scripts/sugar_rl/process_tracker_rollout.py:175-205` | `zarr.open(..., mode='w')` 早于空输入列表校验，目录为空时会在抛 `RuntimeError` 前破坏已有 `il_dataset` | Generator 数据处理 |
| **NEW-09** | 低 | 杂项 / 边界 | 脚本 / `sugar_il` | `inference.sh:1-9`<br>`source/sugar_il/sugar_il/workspace/train_generator_workspace.py:62-66`<br>`source/sugar_il/sugar_il/workspace/base_workspace.py:100-102, 126, 151` | `inference.sh` 缺少 `#!/usr/bin/env bash`、`set -euo pipefail` 与参数检查；`start_ckpt_path` 等处 `torch.load` 缺 `map_location='cpu'`；`BaseWorkspace.load_payload` 在 `_output_dir=None` 时仍可被旧路径覆写 | 推理脚本 / 跨设备加载 |

---

## 4. 详细技术分析

### 第一部分：高优先级 Bug

---

#### NEW-01：`Tracker` / `Tracker-Rollout` 不传 `--teacher_motion_folder` 仍在观测初始化崩溃

- **涉及文件**：
  - [base_tracker_env_cfg.py](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/base_tracker_env_cfg.py#L147) & [L268-L294](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/base_tracker_env_cfg.py#L268-L294)
  - [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L250-L261) & [L1566-L1584](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1566-L1584) & [L1622-L1626](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1622-L1626)
  - [observations.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/observations.py#L248-L620)

- **当前代码**：

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1573-1575
target_motion = self.teacher_motion if use_teacher else self.motion
motion_lengths = target_motion.time_step_total_permotion[self.motion_id]  # (num_envs,)

# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/observations.py:248-253
batch_motion_ids, future_timesteps = command.get_future_index(use_teacher=True)
...
future_anchor_pos_w = command.teacher_motion.body_pos_w[batch_motion_ids, future_timesteps, command.motion_anchor_body_index] + env.scene.env_origins.unsqueeze(1)
```

- **根因分析**：
  - 首轮 `BUG-02c` 修复了 `BCPPO(teacher_ckpt=None)` 的 `assert False`，使 Tracker 理论上可以在不传 teacher 模型的前提下通过 `play.py` 评估或 rollout。
  - 然而 `BaseObservationsCfg`（`base_tracker_env_cfg.py:294`）无条件挂载了 `teacher: TeacherCfg = TeacherCfg()`，全部 6 个 `*_tracker_env_cfg.py` 的 `RobotPlayEnvCfg` 与 `RobotRolloutPlayEnvCfg` 均未关闭该观测组，且 `BCPPORunnerCfg.obs_groups` 也声明了 `"teacher": ["teacher"]`。
  - 当未传 `--teacher_motion_folder`（默认 `None`）时，`self.teacher_motion` 为 `None`，环境初始化构建 `ObservationManager` 调用 `teacher_*_future` 观测函数即立刻抛出 `AttributeError: 'NoneType' object has no attribute 'time_step_total_permotion'`，独立评估 Tracker 依旧被阻断。

- **修复方案**：
  - 在 `MotionCommand` 中提供一个只读属性或辅助方法，例如：
    ```python
    @property
    def active_teacher_motion(self) -> MotionLoader:
        return self.teacher_motion if self.teacher_motion is not None else self.motion
    ```
  - 将 `get_future_index(use_teacher=True)`、`teacher_joint_pos_vel_future` 以及 `observations.py` 中 6 个 `teacher_*_future` 函数里的 `command.teacher_motion` 全部改为 `command.active_teacher_motion`。这样既保持 `obs_groups["teacher"]` 维度完整以兼容 `BCPPORunnerCfg`，又允许 `play.py` 无需 `--teacher_motion_folder` 即可评估或 rollout Tracker。

- **验证方式**：
  - 构造 `teacher_motion_folder=None` 与 `teacher_ckpt=None` 运行 `play.py --task Sugar-G129dof-CarryBox-Tracker` 与 `Tracker-Rollout`，确认环境创建、`obs_manager.compute()` 与策略推理均无报错。

---

#### NEW-02：`body_pos_relative_w` 首次 reset 未初始化，第 1 步全量 env 误触发 `ee_body_pos` 终止

- **涉及文件**：
  - [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L283-L285) & [L1270-L1370](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1270-L1370) & [L1495-L1505](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1495-L1505)
  - [terminations.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/terminations.py#L44-L51)
  - [rewards.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/rewards.py#L29-L49)

- **当前代码**：

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:283-285
self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
self.body_quat_relative_w[:, :, 0] = 1.0

# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/terminations.py:44-51
def bad_motion_body_pos(env, command_name, threshold, body_names=None):
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.norm(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes], dim=-1)
    return torch.any(error > threshold, dim=-1)
```

- **根因分析**：
  - `self.body_pos_relative_w` 与 `self.body_quat_relative_w` 仅在 `_update_command()`（L1504–1505）中被赋值，而 IsaacLab 的 `ManagerBasedRLEnv.reset()` 只调用 `command_manager.reset()` → `_resample_command()`，**不调用 `command_manager.compute()`**。
  - 首次 `env.reset()` 后执行第 1 次 `env.step()` 时，IsaacLab 先执行 `termination_manager.compute()` 与 `reward_manager.compute()`，之后才执行 `command_manager.compute()`。
  - 因此在第 1 步检查 `ee_body_pos`（`threshold = 0.3`）时，`body_pos_relative_w` 仍为全零，而 `robot_body_pos_w` 包含 `env_origins`（间距 2.5 m）以及手腕高度（约 0.8 m，远大于 `0.3`），导致 **100% 的 env 在第 1 步必然触发 `ee_body_pos` 终止**，同时第 1 步 `motion_body_pos` / `motion_body_ori` reward 严重失真；在 `Refiner-Rollout` 与 `Tracker-Rollout` 中还会让所有 1000 个 env 在启动第 1 步就白白消耗 1 次 `_rollout_empty_retries`。

- **修复方案**：
  - 在 `_resample_command(env_ids)` 末尾对复位环境同步初始化 `self.body_pos_relative_w[env_ids]` 和 `self.body_quat_relative_w[env_ids]`：
    ```python
    self.body_pos_relative_w[env_ids] = self.body_pos_w[env_ids]
    self.body_quat_relative_w[env_ids] = self.body_quat_w[env_ids]
    ```
  - 复位时机器人即放置在参考轨迹初态附近（加微小噪声），因此 `body_pos_w` / `body_quat_w` 是第 1 步物理推进前合理的初始相对参考位姿；第 1 步结束后 `_update_command()` 会继续按实时 anchor yaw 正常对齐。

- **验证方式**：
  - 启动 Refiner/Tracker 环境执行 `env.reset()` 后立刻检查 `command.body_pos_relative_w` 非零且与 `robot_body_pos_w` 误差 `< 0.3`；执行第 1 步 `env.step()` 验证无全量 `ee_body_pos` 误终止且 Rollout 模式下 `_rollout_empty_retries` 保持为 `0`。

---

#### NEW-03：`TrainGeneratorWorkspace` 的 `resume=True` 差 1 错位、缺 `optimizer` 与 `debug=True` 崩溃

- **涉及文件**：
  - [train_generator_workspace.py](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L57-L58) & [L140-L176](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L140-L176) & [L201-L216](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L201-L216) & [L363-L406](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L363-L406)
  - [train_generator_workspace.yaml](../source/sugar_il/sugar_il/config/train_generator_workspace.yaml#L23) & [L94](../source/sugar_il/sugar_il/config/train_generator_workspace.yaml#L94) & [L131](../source/sugar_il/sugar_il/config/train_generator_workspace.yaml#L131)

- **当前代码**：

```python
# source/sugar_il/sugar_il/workspace/train_generator_workspace.py:57-58
if not cfg.training.resume:             # False
    self.exclude_keys = ['optimizer']

# L152-166（位于 L201 if cfg.training.debug 之前！）
scheduler_step = self.global_step // cfg.training.gradient_accumulate_every
lr_scheduler = get_scheduler(
    ...,
    num_training_steps=(len(train_dataloader) * cfg.training.num_epochs)
        // cfg.training.gradient_accumulate_every,
    last_epoch=scheduler_step - 1
)

# L369-406
if cfg.checkpoint.save_last_ckpt:
    self.save_checkpoint()          # ← 此时 epoch 仍为 E，global_step 仍为 G - 1
...
self.global_step += 1               # ← 保存后才自增！
self.epoch += 1
```

- **根因分析**：
  1. **续训重跑已完成的末轮 + 调度器/EMA 偏移**：epoch `E` 末尾（共 `B` 个 batch）最后一个 batch 因 `is_last_batch=True` 未自增 `global_step`，随后在 L370 / L385 / L396 执行 `save_checkpoint()`，直到 L405–406 才 `global_step += 1`、`epoch += 1`。因此 `latest.ckpt` 保存的是 `(epoch=E, global_step=G-1)`。恢复时 `range(self.epoch, cfg.training.num_epochs)` 会把 epoch `E` **完整重跑一遍**，`lr_scheduler`（`last_epoch = scheduler_step - 1`）、`ema.optimization_step` 和 `gradient_accumulate_every > 1` 时的累积相位都会错位 1 步。
  2. **常规首训缺失 `optimizer` 状态**：yaml 默认 `training.resume: False`、`checkpoint.save_last_ckpt: False`。即便用户打开 `save_last_ckpt=True`，L57–58 在首训时仍会把 `optimizer` 排除出 checkpoint；崩溃后再以 `training.resume=True` 续训时，只会恢复权重与步数，AdamW 一二阶动量被重置为空，却跳到中后期 LR 继续更新。
  3. **`training.debug=True` 直接崩溃**：yaml 中 `num_epochs: null`（需命令行传入），但 `if cfg.training.debug: cfg.training.num_epochs = 2`（L201–202）写在 L161 `len(train_dataloader) * cfg.training.num_epochs` 之后。单独启用 `training.debug=True` 必报 `TypeError: unsupported operand type(s) for *: 'int' and 'NoneType'`；即便传入了 `num_epochs=1001`，`lr_scheduler` 也会按 1001 轮而非 debug 的 2 轮计算总步数。

- **修复方案**：
  - 将 `if cfg.training.debug:` 块前移到 `lr_scheduler` 初始化之前（在创建 `lr_scheduler` 前确定有效的 `num_epochs` 与每轮步数）。
  - 保存 `latest.ckpt`（用于续训）放在 `self.global_step += 1` 与 `self.epoch += 1` **之后**（或写入 `next_epoch = self.epoch + 1, next_global_step = self.global_step + 1`），同时保持 `epoch={self.epoch}.ckpt` / `topk` 文件名语义为刚完成的 epoch 编号。
  - 当 `cfg.checkpoint.save_last_ckpt=True` 时，不再因 `resume=False` 排除 `optimizer`（或仅在保存 `epoch_checkpoints` / `topk` 时传 `exclude_keys=('optimizer',)` 以节省磁盘，而 `latest.ckpt` 始终包含 `optimizer`）。

- **验证方式**：
  - 单元测试 1：在 `num_epochs=null` 下以 `training.debug=True` 运行 2 轮，确认无 `TypeError` 且 `lr_scheduler` 总步数正确。
  - 单元测试 2：连续跑 2 轮 vs 跑完第 0 轮保存 `latest.ckpt` 后 `resume=True` 续训至第 2 轮，断言续训从 `epoch == 1` 开始、`global_step` 与 `lr` 曲线和连续训练完全一致，且 `optimizer.state_dict()` 非空。

---

### 第二部分：中优先级 Bug

---

#### NEW-04：BCPPO Stage 3 起始步（`update_step == 1000`）仍以 `alpha == 0.0` 开启 `adaptive` KL 调度

- **涉及文件**：
  - [rsl_rl_bcppo.py](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L65-L68) & [L161-L195](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L161-L195) & [L263-L273](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L263-L273)

- **当前代码**：

```python
# source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:63-68
# Keep learning rate fixed during Stage 1 (pure BC) and Stage 2 (BC + critic warmup);
# only enable KL-adaptive LR once PPO surrogate loss is active in Stage 3.
if self.update_step >= self.critic_warmup_steps:
    self.schedule = "adaptive"
else:
    self.schedule = "fixed"

# L263-272
else:
    alpha = min((self.update_step - self.critic_warmup_steps) / (self.full_ppo_warmup_steps - self.critic_warmup_steps), 1.0)
    loss = (
        surrogate_loss * alpha
        + self.value_loss_coef * value_loss 
        - self.entropy_coef * entropy_batch.mean() * alpha 
    )
    distill_weight = max(1.0 - alpha, 0.0)
```

- **根因分析**：
  - 实测边界计算：在 `update_step == 1000`（`critic_warmup_steps`）时，`alpha = (1000 - 1000) / 1000 = 0.0`、`distill_weight = 1.0`，`surrogate_loss` 权重仍严格为 **0**，但 `self.schedule` 已经切为 `"adaptive"`。
  - 在 `update_step == 1001..1050` 期间，`alpha` 仅为 `0.001..0.05`，actor 更新仍由已收敛 1000 轮的 BC 项主导，minibatch 间策略变动极小（`kl_mean < 0.005`）。每次 `update()` 执行 `5 × 4 = 20` 个 minibatch，仅需 6 个 minibatch 满足 `kl_mean < desired_kl / 2`（`1e-3 * 1.5^6 = 1.14e-2`）就会在第 1000 步内将 LR 直接推到上限 `1e-2`（10×），仍会以过高 LR 冲击 Stage 3 初期的 PPO 优化。

- **修复方案**：
  - 至少将阈值调整为 `alpha` 非零且具备主导权重后（例如 `self.update_step >= self.full_ppo_warmup_steps`，或 `alpha >= 0.5` 即 `update_step >= 1500`）再启用 `adaptive` KL 调度；若希望提前介入，最低限度也应满足 `self.update_step > self.critic_warmup_steps` 并限制单步放大幅度。

- **验证方式**：
  - Mock `BCPPO` 模拟 `update_step = 999..1500`，断言 `alpha == 0` 期间 `schedule == "fixed"` 且 LR 不发生无 PPO 信号下的指数级拉升。

---

#### NEW-05：`scripts/sugar_rl/train.py` 的 `--resume` 忽略 `--log_dir` 且不支持直接 `--checkpoint` 路径

- **涉及文件**：
  - [train.py](../scripts/sugar_rl/train.py#L181-L223) & [L248](../scripts/sugar_rl/train.py#L248)
  - [train.sh](../train.sh#L18-L51)

- **当前代码**：

```python
# scripts/sugar_rl/train.py:181-186
log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
log_root_path = os.path.abspath(log_root_path)
if args_cli.log_dir is not None:
    log_dir = os.path.abspath(args_cli.log_dir)
...
# L222
resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
...
# L248
checkpoint = torch.load(resume_path, weights_only=False)
```

- **根因分析**：
  - `train.sh` 训练 Refiner 与 Tracker 时均使用 `--log_dir "outputs/${TASK_NAME}_${EXP_NAME}/logs/{refiner|tracker}"`，日志并不在 `logs/rsl_rl/<experiment_name>` 下。
  - 当用户中途中断后想使用 `--log_dir outputs/.../logs/tracker --resume`（或 `--checkpoint outputs/.../model_15000.pt`）续训时，L222 仍固执地在 `log_root_path` 下按 `run_dir` 子目录正则搜索，直接报目录不存在或找不到 run。
  - 此外，L248 加载蒸馏 checkpoint 时未传 `map_location=agent_cfg.device`，若源权重保存于不同编号 GPU（如 `cuda:1`）而在单卡（`cuda:0`）加载会抛 CUDA 设备错误。

- **修复方案**：
  - 在 L222 前优先判断：若 `args_cli.checkpoint` 是一个存在的本地文件路径，直接使用 `os.path.abspath(args_cli.checkpoint)`；否则若 `args_cli.log_dir` 已指定且存在，直接在 `log_dir` 下查找匹配 `agent_cfg.load_checkpoint` 的最新 `.pt` 文件；最后才回退到 `get_checkpoint_path(log_root_path, ...)`。
  - L248 改为 `torch.load(resume_path, map_location=agent_cfg.device, weights_only=False)`。

- **验证方式**：
  - 模拟 `outputs/test_run/logs/tracker/model_5000.pt`，分别测试 `--log_dir outputs/test_run/logs/tracker --resume` 与 `--resume --checkpoint outputs/test_run/logs/tracker/model_5000.pt`，确认能准确解析 `resume_path` 并恢复 `runner.alg.update_step = 5000`。

---

#### NEW-06：`ObservationManager.__init__()` 在 `env.reset()` 之前触发一次无效的 16 步扩散采样

- **涉及文件**：
  - [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L428-L446) & [L1596-L1606](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1596-L1606)

- **当前代码**：

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:428-433
self.last_command = torch.zeros(self.num_envs, 1, 36, device=self.device)
...
self._generator_needs_reset = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

# L1596-1606
@property
def generated_command(self) -> Optional[dict]:
    if self.generator is None:
        return None
    self._ensure_generator_initialized()
```

- **根因分析**：
  - IsaacLab `ManagerBasedRLEnv.load_managers()` 先实例化 `CommandManager`，再实例化 `ObservationManager`。
  - `ObservationManager.__init__()` 的 `_prepare_terms()` 会调用每个观测函数一次以推断张量维度，从而访问 `command.generated_command` → `_ensure_generator_initialized()`。
  - 因为 L433 将 `_generator_needs_reset` 初始为全 `True`，导致在 `env.reset()` 尚未调用、场景与 `last_command` 仍为未初始化全零状态时，就对全部 `num_envs` 执行了一次完整的 16 步 DDIM 推理；随后 `env.reset()` 立刻把结果清零并重算，既浪费启动耗时，在 `num_envs` 较大时还可能引发不必要的显存峰值。

- **修复方案**：
  - 将 L433 改为 `self._generator_needs_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)`。初始化探测时直接返回 `generated_command_buffer` 的 `(num_envs, 1, 36)` 形状；真正 `env.reset()` 调用 `_resample_command()`（L1369）将其置 `True` 后，首次 `obs_manager.compute()` 再延迟执行有效的 step-0 扩散生成。

- **验证方式**：
  - 在 `_call_generator` 中加调用计数，验证 `gym.make()` 期间调用次数为 `0`，`env.reset()` 后为 `1`。

---

#### NEW-07：`teacher_motion_folder` 匹配依赖“0-based 列表索引 == 文件夹名整数”的隐含假设

- **涉及文件**：
  - [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L202-L236) & [L605](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L605) & [L1023](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1023)
  - [process_refiner_rollout.py](../scripts/sugar_rl/process_refiner_rollout.py#L156-L159)

- **根因分析**：
  - Refiner rollout 阶段，`MotionLoader` 按字典序加载 `sorted(Path("data/{TASK}").glob("data_*"))`，`self.motion_id` 存储的是**列表下标** `0..num_motion-1`，并据此写出 `motion_{motion_id}_env_{env_id}_...npz`，再由 `process_refiner_rollout.py` 转成 `rl_dataset/data_{motion_id:03d}_{env_id:03d}_t{t_start}`。
  - 但在 Tracker 训练阶段，`commands.py:213-236` 调用 `parse_motion_id(f.name)` 解析 `teacher_motion_folder` 目录名中的整数（`int(parts[1])`）来与 `motion_id` 匹配。
  - 一旦原始 `data/{TASK}` 目录存在**任一情况**：编号从 `data_001` 开始、删掉坏样本导致跳号、未补零（`data_0..data_10` 字典序 `data_10` 排在索引 2）、或轨迹数 `>= 1000`（`data_1000` 排在 `data_101` 之前），列表索引与文件夹名整数就会脱钩，造成大量轨迹被丢弃或静默拿错误轨迹做 teacher 蒸馏。

- **修复方案**：
  - 在 `MotionLoader` 中记录 `self.motion_names = [p.name for p in motion_list]`；在 `_save_single_trajectory()` 的 `.npz` 元数据中保存原始 `source_motion_name`（或直接将原始文件夹名中的 `source_id` 写入 rollout 文件名），`process_refiner_rollout.py` 与 Tracker `MotionCommand` 均按源目录名做精确映射。

- **验证方式**：
  - 构造跳号/非 0 起始的测试目录（如 `data_001`、`data_003`、`data_010`），模拟 Refiner rollout → `process_refiner_rollout.py` → Tracker `MotionCommand` 加载，断言每条 student 轨迹精确对应其原始 teacher 轨迹。

---

### 第三部分：低优先级与边界问题

---

#### NEW-08：`process_tracker_rollout.py` 空输入前先清空已有 `il_dataset`

- **位置**：[process_tracker_rollout.py](../scripts/sugar_rl/process_tracker_rollout.py#L175-L205)
- **说明**：L177 在校验 `npz_file_paths` 是否为空之前就执行了 `zarr.open(f'{args.data_dir}/il_dataset', mode='w', zarr_version=2)`，若 `raw_npz/trajectory_complete` 为空目录，会在 L204 抛出 `RuntimeError` 之前先销毁已有的 `il_dataset`。
- **建议**：在 `collect_npz_files()` 之后立刻检查 `if len(npz_file_paths) == 0: raise RuntimeError(...)`，然后再打开 zarr 写入。

#### NEW-09：推理脚本健壮性与跨设备 checkpoint 加载边界

- **`inference.sh` 缺少严格模式与参数检查**（[inference.sh](../inference.sh#L1-L9)）：缺少 `#!/usr/bin/env bash`、`set -euo pipefail` 以及 `$# -lt 1` 校验；无参运行会直接拼出非法任务名 `Sugar-G129dof--Inference`。
- **`torch.load` 缺少 `map_location='cpu'`**（[train_generator_workspace.py#L62-L66](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L62-L66)、[base_workspace.py#L126](../source/sugar_il/sugar_il/workspace/base_workspace.py#L126) & [L151](../source/sugar_il/sugar_il/workspace/base_workspace.py#L151)）：若 checkpoint 使用 `use_thread=False` 或 `save_snapshot()` 在高编号 GPU 上保存，在单卡或 CPU 环境加载会报 CUDA 设备不存在错误。建议在 `BaseWorkspace.load_checkpoint` / `create_from_checkpoint` / `create_from_snapshot` 默认加 `map_location='cpu'`（或在 `start_ckpt_path` 调用处显式传入）。
- **`BaseWorkspace.load_payload` `_output_dir` 保护边界**（[base_workspace.py#L100-L102](../source/sugar_il/sugar_il/workspace/base_workspace.py#L100-L102)）：当 `TrainGeneratorWorkspace` 使用 Hydra 运行目录时 `self._output_dir` 默认为 `None`，若外部调用 `load_checkpoint()` 未传 `include_keys`，`if key == '_output_dir' and self._output_dir is not None:` 不生效，仍会被旧 checkpoint 的 `_output_dir` 覆写。建议默认跳过 `'_output_dir'` 恢复。

---

## 5. 推荐修复优先级

1. **P0（优先修复，直接影响运行可用性与训练/评估正确性）**：
   - **NEW-01**：`teacher_motion=None` 回退至 `self.motion`，彻底打通 Tracker 无 teacher 独立评估与 Rollout
   - **NEW-02**：`_resample_command()` 初始化 `body_pos_relative_w` / `body_quat_relative_w`，消除第 1 步全量误终止与 reward 污染
   - **NEW-03**：修复 `TrainGeneratorWorkspace` 的 `resume=True` 差 1 错位、`optimizer` 缺失与 `debug=True` 崩溃
2. **P1（保障训练稳定性、可续训性与数据对齐鲁棒性）**：
   - **NEW-04**：BCPPO `adaptive` KL 调度延后至 `alpha > 0` 且 PPO 占主导后开启
   - **NEW-05**：`scripts/sugar_rl/train.py` 的 `--resume` 支持 `--log_dir` 与直接 `--checkpoint` 路径并补 `map_location`
   - **NEW-06**：`_generator_needs_reset` 初始为 `False`，消除 `ObservationManager.__init__` 无效扩散推理
   - **NEW-07**：Refiner rollout 持久化源轨迹目录名，消除索引与文件名编号错配隐患
3. **P2（防呆与边界清理）**：
   - **NEW-08**、**NEW-09**，并在上述修复完成后同步更新 [BUG_AUDIT_REPORT.md](./BUG_AUDIT_REPORT.md)。

---

## 6. 核验边界声明

- **已在本机证实**：
  - 全仓库 72 个 `.py` 文件通过 Python 3.10 `py_compile` 语法检查，无重复装饰器、重复字典键或 `assert print(...)`；
  - 6 任务 × 3 阶段（Refiner / Tracker / Inference）的物体资产、接触奖励、`RobotRolloutPlayEnvCfg` 干扰事件关闭及 `use_target` 开关交叉比对完全一致；
  - 纯 Python 数值验证确认 `matrix_from_quat_np` 与 `quat_to_6d_rotation_col` 最大误差 `8.88e-16`、`rot6drow_to_quaternion` 在 506 组随机与 180° 极端四元数下 `min |dot| = 1.0000000000`；
  - 纯 Python 时序仿真确认 Generator 移位寄存器（`n_obs_steps=1, 2`）满足 100 ms（5 步）滞后对齐，同时确认 `BCPPO` 在 `update_step == 1000` 时 `alpha == 0.0` 与 `schedule == "adaptive"` 同时成立。
- **未在本机实测**：
  - 当前机器未安装 IsaacLab、PyTorch、RSL-RL、NumPy 与 GPU 仿真环境，因此端到端仿真运行时行为（如 `NEW-01`、`NEW-02`、`NEW-04` 在真实训练曲线上的影响）需在具备 IsaacLab + GPU 的机器上回归验证。
