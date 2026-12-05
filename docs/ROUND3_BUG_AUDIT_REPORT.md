# SUGAR 项目三轮 Bug 排查与剩余缺陷报告

> **排查日期**：2026-12-04  
> **排查范围**：全仓库 72 个 `.py` 文件、全部 YAML 配置、`setup.py` / `pyproject.toml`、`train.sh` 与 `inference.sh`  
> **基线说明**：在一轮 [BUG_AUDIT_REPORT.md](./BUG_AUDIT_REPORT.md)（`BUG-01` ~ `BUG-13`）、[GENERATOR_NOISE_MATCHING_BUG.md](./GENERATOR_NOISE_MATCHING_BUG.md) 以及二轮 [REMAINING_BUGS_REPORT.md](./REMAINING_BUGS_REPORT.md)（`NEW-01` ~ `NEW-09`）均已落地修复的基础上，进行第三轮全量独立复核。  
> **方法与边界**：基于全量源码逐行通读、端到端生命周期与坐标系/张量流推演、AST 静态与属性检查、Python 3.10 `py_compile` 编译验证，以及纯 Python 步进/序列化仿真复现；本机未安装 IsaacLab / PyTorch / RSL-RL / GPU 训练环境（详见第 7 节）。

---

## 1. 端到端流水线剩余缺陷分布

```mermaid
flowchart LR
    R["Refiner 训练<br/>(train_refiner)"] --> RR["Refiner Rollout<br/>& process_refiner_rollout"]
    RR --> T["Tracker 训练<br/>(BCPPO)"]
    T --> TR["Tracker Rollout<br/>& process_tracker_rollout"]
    TR --> G["Generator 训练<br/>(sugar_il)"]
    G --> INF["联合推理<br/>(Inference)"]

    R -.- R3_1a["R3-01: 续回合跳帧 & init_pool 快照倒置<br/>R3-03: --load_from_distillation 静默失效"]
    RR -.- R3_1b["R3-01: max_empty_retries=3 第 1 次后失效"]
    T -.- R3_4["R3-04: BCPPO 续训 LR 未同步跳回 1e-3"]
    TR -.- R3_1c["R3-01: Window 1+ 第 0 帧错位与零动作污染"]
    G -.- R3_2["R3-02: save_snapshot 序列化后台线程崩溃"]
    INF -.- R3_1d["R3-01: eval_timeout 续回合 time_steps=1"]
```

---

## 2. 二轮报告（`NEW-01` ~ `NEW-09`）复核状态对照表

| 历史编号 | 当前状态 | 复核结论与落地位置 |
|---|---|---|
| **NEW-01** | ✅ 已修复 | [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1606-L1629) 已新增 `active_teacher_motion` 属性回退至 `self.motion`，[observations.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/observations.py#L248-L620) 全部 6 处 `teacher_*_future` 均已切换调用 |
| **NEW-02** | ✅ 已修复 | [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1368-L1388) 已在 `_resample_command()` 末尾按复位姿态初始化 `body_pos_relative_w` 与 `body_quat_relative_w` |
| **NEW-03** | ✅ 已修复 | [train_generator_workspace.py](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L73-L82) 已将 `debug` 覆盖前移至 `lr_scheduler` 之前，并在 [L409-L422](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L409-L422) 先自增 `global_step` / `epoch` 再保存含 `optimizer` 的 `latest.ckpt`（附带发现 `save_snapshot()` 缺陷见 **R3-02**） |
| **NEW-04** | ✅ 已修复 | [rsl_rl_bcppo.py](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L62-L68) 已将 `adaptive` KL 调度延后至 `self.update_step >= self.full_ppo_warmup_steps`（`2000` 步全 PPO 阶段） |
| **NEW-05** | ✅ 已修复 | [train.py](../scripts/sugar_rl/train.py#L144-L161) 与 [L226-L258](../scripts/sugar_rl/train.py#L226-L258) 已支持 `--checkpoint` 直接路径与 `--log_dir` 目录解析，[L283](../scripts/sugar_rl/train.py#L283) 已补齐 `map_location=agent_cfg.device`（附带发现 `--load_from_distillation` 守卫漏项见 **R3-03**，续训 LR 同步见 **R3-04**） |
| **NEW-06** | ✅ 已修复 | [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L451) 已将 `_generator_needs_reset` 初始化为全 `False`，避免 `ObservationManager.__init__()` 探测形状时误触发扩散采样 |
| **NEW-07** | ✅ 已修复 | [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L68), [L213-L255](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L213-L255), [L1052](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1052) 与 [process_refiner_rollout.py](../scripts/sugar_rl/process_refiner_rollout.py#L198-L202) 已通过 `source_motion_name.txt` 持久化源目录名精确对齐（并保留旧格式回退） |
| **NEW-08** | ✅ 已修复 | [process_tracker_rollout.py](../scripts/sugar_rl/process_tracker_rollout.py#L175-L179) 已先校验 `len(npz_file_paths) == 0` 再执行 `zarr.open(..., mode='w')` |
| **NEW-09** | ✅ 已修复 | [inference.sh](../inference.sh#L1-L17) 已补齐 `#!/usr/bin/env bash`、`set -euo pipefail` 与参数校验；[base_workspace.py](../source/sugar_il/sugar_il/workspace/base_workspace.py#L90-L154) 已默认 `map_location='cpu'`、`weights_only=False` 并默认排除 `_output_dir` 覆盖 |

---

## 3. 三轮新发现剩余 Bug 总览表

| 编号 | 级别 | 类型 | 所属模块 | 精确位置 | 摘要 | 影响阶段 |
|---|---|---|---|---|---|---|
| **R3-01** | 高 | 生命周期时序 / 数据对齐 | `sugar_rl` | [commands.py:729-736](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L729-L736)<br>[commands.py:944-978](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L944-L978)<br>[commands.py:1508-1534](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1508-L1534) | `_update_command()` 在 `env.step()` 中未排除刚被 `_reset_idx()` 重置的 env，导致 `Tracker-Rollout` 第 2 个及后续所有窗口首帧错位且写入零动作、`max_empty_retries=3` 第 1 次重试后失效、训练/推理续回合跳帧，以及 `init_pool` Stage 2 快照时间戳倒置 | Refiner / Tracker 训练、Rollout 与联合推理 |
| **R3-02** | 中 | 序列化崩溃 | `sugar_il` | [base_workspace.py:70-82, 137-148](../source/sugar_il/sugar_il/workspace/base_workspace.py#L137-L148)<br>[train_generator_workspace.py:386-422](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L386-L422) | `BaseWorkspace.save_snapshot()` 未先调用 `wait_for_saving_thread()` 且未解包 `AcceleratedOptimizer`，开启 `checkpoint.save_last_snapshot=True` 在第 0 轮必抛 `TypeError: cannot pickle '_thread.lock' object` | Generator 训练快照保存 |
| **R3-03** | 中 | CLI 逻辑缺陷 | `scripts` | [train.py:47-57](../scripts/sugar_rl/train.py#L47-L57)<br>[train.py:144-161](../scripts/sugar_rl/train.py#L144-L161)<br>[train.py:226-246, 279-302](../scripts/sugar_rl/train.py#L226-L246) | `--load_from_distillation` 在未同时传 `--resume` 时被外层守卫跳过，静默从随机权重训练；此外 `--checkpoint` 传入不存在的路径字符串时会被当作正则喂给 `re.match()` | RL 从蒸馏权重初始化训练 |
| **R3-04** | 低 | 续训超参跳变 | `scripts` / `sugar_rl` | [train.py:304-307](../scripts/sugar_rl/train.py#L304-L307)<br>[rsl_rl_bcppo.py:181-195](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L181-L195) | `runner.load(resume_path)` 后未将恢复的 `optimizer.param_groups[0]["lr"]` 同步回 `runner.alg.learning_rate`，`update_step >= 2000` 续训首个 minibatch 会将自适应衰减后的 LR 直接跳回 `1e-3` | Tracker / Refiner 续训 |

---

## 4. 详细技术分析

### 第一部分：高优先级 Bug

---

#### R3-01：`MotionCommand._update_command()` 未排除本步刚被 `_reset_idx()` 重置的 env

- **涉及文件**：
  - [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L729-L736)（`_collect_rollout_step`）
  - [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L944-L978)（`_record_rollout_termination`）
  - [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1421-L1456) & [L1508-L1534](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1508-L1534)（`_update_command`）
  - [terminations.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/terminations.py#L69-L110)（`trajectory_complete` / `rollout_window_timeout` / `eval_timeout`）
  - [process_tracker_rollout.py](../scripts/sugar_rl/process_tracker_rollout.py#L129-L139)（`[::stride]` 下采样）

- **当前代码**：

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:729-736
def _collect_rollout_step(self):
    if not self.cfg.rollout_traj:
        return
    # Collect data only for unfinished envs
    active_envs = (~self.rollout_completed).nonzero(as_tuple=False).squeeze(-1)

# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1508-1534
    # Stage 2: save candidate snapshots k steps before the validation step
    if (self.count % update_interval == update_interval - self.validation_k) and self.count > (warmup_steps - self.validation_k):
        self.candidate_states['joint_pos'][:] = self.robot_joint_pos
        ...
        self.candidate_motion_id[:] = self.motion_id
        self.candidate_time_steps[:] = self.time_steps
        self.candidate_valid[:] = True  # Candidates for all envs start as valid

    # Increment timesteps
    self.time_steps += 1

    # ====== Rollout mode: collect trajectory data every step ======
    if self.cfg.rollout_traj:
        self._collect_rollout_step()
```

- **根因分析**：
  - 在 IsaacLab `ManagerBasedRLEnv.step()` 中，执行顺序严格为：
    1. 物理步进 → `episode_length_buf += 1`
    2. `termination_manager.compute()` → `reward_manager.compute()`
    3. `self._reset_idx(reset_env_ids)`（含 `episode_length_buf[reset_env_ids] = 0`、`command_manager.reset()` → `_resample_command()` 与 `sim.forward()`）
    4. **`self.command_manager.compute(dt)`（即 `MotionCommand._update_command()`）**
    5. `self.observation_manager.compute()`
  - `_update_command()` 在上方 Generator 分支（L1424–L1455）中已通过 `_generator_needs_reset` 正确区分了 `active_ids` 与 `reset_ids`；但下方的 `self.time_steps += 1`（L1529）和 `self._collect_rollout_step()`（L1533）**没有排除本步刚被重置的 env**，产生 4 个确定性连锁问题：
    1. **`Tracker-Rollout` 第 2 个及后续所有窗口（`t_start = 100, 200, ...`）第 0 帧全部被污染且跳帧**：
       - `Tracker-Rollout` 采用滑动窗口配置（`rollout_start_distance=100, rollout_window_length=200`）。窗口 0 结束并在 `_reset_idx()` 中重置到 `t_start=100` 后，同一步 `_update_command()` 立即将 `time_steps` 推至 `101` 并执行 `_collect_rollout_step()`。
       - 此时策略尚未对 `t=100` 执行任何动作，但新轨迹缓冲区的第 0 帧已被强行写入**错位 + 零动作帧**：`(state=s_100, ref=ref_101, action=0, contact=stale)`；紧接着下步从 `ref_101` 跳到 `s_102`，导致 index `0 -> 1` 出现 2 步（40 ms）跳变，且 `ref_100` 被完全跳过。
       - [process_tracker_rollout.py](../scripts/sugar_rl/process_tracker_rollout.py#L131-L139) 使用 `[::5]` 下采样，必然选中 index `0`，使 `il_dataset` 中所有 `t_start > 0` 的 10 Hz 片段（占训练样本主体）首帧均存在观测与动作 1 步错位。
    2. **`max_empty_retries = 3` 在第 1 次重试后数学上不可达**：
       - 在 [commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L956-L977) 中，若某 env 在第 0 步失败（`len(buf) == 0`），`_rollout_empty_retries` 递增至 `1` 并保持 `rollout_start_timesteps` 重试。
       - 但紧接着同一步的 `_update_command()` 立刻调用 `_collect_rollout_step()`，使 `len(buf)` 立即变成 `1`。若下次重试仍在首步失败，因 `len(buf) == 1 != 0`，无法再进入重试分支，L977 直接将 `_rollout_empty_retries` 归零并推进 `rollout_start_timesteps`（在 `Refiner-Rollout` 中直接 `+1000000` 提前终止该 env）。因此 `max_empty_retries = 3` 实际只能生效 1 次。
    3. **RL 训练（Refiner / Tracker）与联合推理（Inference）续回合全部跳过第 0 帧**：
       - 首次 `env.reset()` 不调用 `_update_command()`，首回合正常从 `t_0` 开始；但之后每一次由 `_reset_idx()` 触发的重置，都会在同一步被 L1529 立即执行 `time_steps += 1`，导致机器人与物体物理状态停在 `t_0`，而参考目标与观测已前移到 `t_0 + 1`（推理续回合 `eval_timeout` 也会少跑 1 步）。
    4. **`init_pool` Stage 2 快照与 `time_steps += 1` 顺序倒置（隐藏耦合）**：
       - L1509–L1524 位于 L1529 `self.time_steps += 1` **之前**：对于已完成物理步进的 env，`robot_joint_pos` / `obj_pos_w` 已经是 `t + 1` 的状态，但 `candidate_time_steps` 仍记为 `t`（从而 `t = 0 -> s_1` 还会被 L1471 的 `time_steps > 0` 误过滤）。此前它与上述 `+1` bug 在 pool 重置时恰好部分抵消；修复 `+1` 时必须同步修正 Stage 2 顺序，否则会反向暴露 `init_pool` 1 帧偏移。

- **纯 Python 仿真复现结果**（按 IsaacLab `ManagerBasedRLEnv.step()` 顺序模拟 `motion_len=350, start_dist=100, win_len=200`）：

```text
=== Test A: Tracker-Rollout saved windows ===
Window 0: start=0,   end=199, len=199, first3=[(1, 1, 'act_for_ref_0'), (2, 2, 'act_for_ref_1'), (3, 3, 'act_for_ref_2')], misaligned=0/199, zero_action_frames=0
Window 1: start=100, end=299, len=199, first3=[(100, 101, 0), (102, 102, 'act_for_ref_101'), (103, 103, 'act_for_ref_102')], misaligned=1/199, zero_action_frames=1
Window 2: start=200, end=349, len=149, first3=[(200, 201, 0), (202, 202, 'act_for_ref_201'), (203, 203, 'act_for_ref_202')], misaligned=1/149, zero_action_frames=1

=== Test B: Deterministic step-0 failure ===
Before step 0: start=0,   time_steps=0,   buf_len=0, retries=0
After  step 0: start=0,   time_steps=1,   buf_len=1, retries=1
Before step 1: start=0,   time_steps=1,   buf_len=1, retries=1
After  step 1: start=100, time_steps=101, buf_len=1, retries=0   # max_empty_retries=3 永远无法达到 2 或 3
```

- **修复方案**：
  - 在 `_update_command()` 中利用 IsaacLab 维护的 `stepped_mask = self._env.episode_length_buf > 0`（本步刚被 `_reset_idx()` 重置的 env 已被清零为 `0`，本步正常推进物理的 env 均已自增为 `>= 1`）：
    1. 将 `self.time_steps[stepped_mask] += 1` 移动到 Stage 2 候选快照之前（因达到终点的 env 已被 `trajectory_complete` 重置并排除在 `stepped_mask` 外，自增后严格小于 `max_timesteps`）；
    2. Stage 2 候选快照仅将 `stepped_mask` 对应的 env 标为 `self.candidate_valid[:] = stepped_mask`；
    3. `_collect_rollout_step()` 改为仅对 `active_envs = ((~self.rollout_completed) & (self._env.episode_length_buf > 0)).nonzero(as_tuple=False).squeeze(-1)` 采集；
    4. L1535–L1545 对 `body_pos_relative_w` / `body_quat_relative_w` 的刷新保留对全部 env 执行（此时刚重置 env 也已完成 `sim.forward()`，可直接获得精确的 `torso_link` 对齐位姿）。

- **验证方式**：
  - 在纯 Python 步进仿真与真实 IsaacLab `Tracker-Rollout` 中运行 2 个以上窗口，断言 Window 0 与 Window 1+ 的第 0 帧均为 `(s_{t_start+1}, ref_{t_start+1}, action != 0)`、无 2 步跳变；模拟连续 3 次 step-0 失败，断言 `_rollout_empty_retries` 依次达到 `1 -> 2 -> 3` 后才推进 `rollout_start_timesteps`；检查推理 `eval_timeout` 重置后 `time_steps == 0`。

---

### 第二部分：中优先级 Bug

---

#### R3-02：`BaseWorkspace.save_snapshot()` 未等待后台线程且未解包 `AcceleratedOptimizer`

- **涉及文件**：
  - [base_workspace.py](../source/sugar_il/sugar_il/workspace/base_workspace.py#L70-L82) & [L137-L148](../source/sugar_il/sugar_il/workspace/base_workspace.py#L137-L148)
  - [train_generator_workspace.py](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L206-L208) & [L386-L422](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L386-L422)

- **当前代码**：

```python
# source/sugar_il/sugar_il/workspace/base_workspace.py:137-148
def save_snapshot(self, tag='latest'):
    path = pathlib.Path(self.output_dir).joinpath('snapshots', f'{tag}.pkl')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        torch.save(self, f, pickle_module=dill)
    return str(path.absolute())

# source/sugar_il/sugar_il/workspace/train_generator_workspace.py:414-422
if (completed_epoch % cfg.training.checkpoint_every) == 0 and accelerator.is_main_process:
    if cfg.checkpoint.save_last_ckpt or cfg.checkpoint.save_last_snapshot:
        model_ddp = self.model
        self.model = accelerator.unwrap_model(self.model)
        if cfg.checkpoint.save_last_ckpt:
            self.save_checkpoint(exclude_keys=())
        if cfg.checkpoint.save_last_snapshot:
            self.save_snapshot()
        self.model = model_ddp
```

- **根因分析**：
  - `save_checkpoint(..., use_thread=True)` 会将 `self._saving_thread` 设为 `threading.Thread` 实例，且仅在显式调用 `wait_for_saving_thread()` 时才会重置为 `None`。
  - 在 `TrainGeneratorWorkspace.run()` 第 0 轮中，L386（Top-K）、L397（`epoch=0.ckpt`）及 L419（`save_last_ckpt`）均在 L421 `self.save_snapshot()` 之前以默认 `use_thread=True` 调用了 `save_checkpoint()`。因此调用 `save_snapshot()` 时 `self._saving_thread` 必为 `threading.Thread` 对象（即使后台线程已经执行完毕也仍非 `None`）。
  - `threading.Thread` 内部持有 `_thread.lock`，直接执行 `torch.save(self, f, pickle_module=dill)` 必然抛出 `TypeError: cannot pickle '_thread.lock' object`（已在本机 Python 3.10 复现）。
  - 同时，L206 通过 `accelerator.prepare(...)` 将 `self.optimizer` 包装成了 `AcceleratedOptimizer`，而 L416–L422 仅临时解包了 `self.model`，未解包 `self.optimizer`，导致快照还会尝试序列化 `accelerate` 运行时状态。

- **修复方案**：
  - 在 [base_workspace.py](../source/sugar_il/sugar_il/workspace/base_workspace.py#L137-L148) 的 `save_snapshot()` 开头加入 `self.wait_for_saving_thread()`；
  - 在 [train_generator_workspace.py](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L416-L422) 调用 `save_snapshot()` 前临时解包 `self.optimizer`（`opt_wrapped = self.optimizer; self.optimizer = getattr(self.optimizer, "optimizer", self.optimizer)`），保存完毕后再恢复。

- **验证方式**：
  - 开启 `training.debug=True checkpoint.save_last_ckpt=True checkpoint.save_last_snapshot=True` 运行 Generator 训练 2 轮，确认 `snapshots/latest.pkl` 正常写出且可通过 `BaseWorkspace.create_from_snapshot()` 成功加载。

---

#### R3-03：`scripts/sugar_rl/train.py` 的 `--load_from_distillation` 缺少独立触发条件

- **涉及文件**：
  - [train.py](../scripts/sugar_rl/train.py#L47-L57)、[L144-L161](../scripts/sugar_rl/train.py#L144-L161)、[L226-L246](../scripts/sugar_rl/train.py#L226-L246)、[L279-L302](../scripts/sugar_rl/train.py#L279-L302)

- **当前代码**：

```python
# scripts/sugar_rl/train.py:226-230
if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
    if args_cli.checkpoint is not None and os.path.isfile(args_cli.checkpoint):
        resume_path = os.path.abspath(args_cli.checkpoint)
    elif args_cli.load_from_distillation:
        ...

# scripts/sugar_rl/train.py:279-282
if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    if args_cli.load_from_distillation:
        ...
```

- **根因分析**：
  - `--load_from_distillation` 的用途是在训练 `PPO` / `BCPPO`（`algorithm.class_name != "Distillation"`）时，从已有蒸馏 checkpoint 加载 `student.*` 权重映射至 `actor.*`（critic 保持随机初始化）。
  - 但 L226 与 L279 两处外层条件均漏掉了 `or args_cli.load_from_distillation`。当用户只传 `--load_from_distillation --distill_experiment <exp>`（或 `--load_from_distillation --checkpoint <path>`）而未额外传 `--resume` 时，两处 `if` 均不成立，**脚本不会报错，而是静默忽略该参数并从随机权重从头训练**。
  - 边界问题：在 L227 中，若用户配合 `--resume --checkpoint <错误或不存在路径>` 运行，`os.path.isfile()` 为 `False`，会继续落入 `_resolve_checkpoint_in_dir()`（L156）把路径字符串当作正则表达式喂给 `re.match(pattern, f)`，可能触发不直观的 `re.error` 或回退搜索错误的 `logs/rsl_rl/` 目录。

- **修复方案**：
  - 将 L226 与 L279 修改为：
    ```python
    if agent_cfg.resume or args_cli.load_from_distillation or agent_cfg.algorithm.class_name == "Distillation":
    ```
  - 当 `args_cli.checkpoint` 包含路径分隔符（`os.sep` 或 `'/'`）但 `not os.path.isfile(args_cli.checkpoint)` 时，直接抛出明确的 `FileNotFoundError`。

- **验证方式**：
  - 使用 `--task Sugar-G129dof-CarryBox-Refiner --load_from_distillation --checkpoint <distill.pt>`（不加 `--resume`）测试，确认打印 `Loaded student weights from distillation checkpoint` 并正确加载权重；传入不存在的 `--checkpoint foo/bar.pt` 确认立即报 `FileNotFoundError`。

---

### 第三部分：低优先级 Bug

---

#### R3-04：`BCPPO` 续训未同步恢复后的学习率到 `runner.alg.learning_rate`

- **涉及文件**：
  - [train.py](../scripts/sugar_rl/train.py#L304-L307)
  - [rsl_rl_bcppo.py](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L181-L195)

- **当前代码**：

```python
# scripts/sugar_rl/train.py:303-307
runner.load(resume_path)
if hasattr(runner.alg, "update_step"):
    runner.alg.update_step = runner.current_learning_iteration
    print(f"[INFO]: Restored BCPPO update_step to {runner.alg.update_step}")

# source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:194-195
for param_group in self.optimizer.param_groups:
    param_group["lr"] = self.learning_rate
```

- **根因分析**：
  - `OnPolicyRunner.load(resume_path)` 会恢复 `optimizer.state_dict()` 中已按 KL 自适应衰减的学习率（例如训练后期降至 `2.0e-4`），但不会更新算法对象上的标量属性 `runner.alg.learning_rate`（仍保持 `BCPPOCfg.learning_rate = 1.0e-3`）。
  - 在 `update_step >= 2000` 续训进入 `BCPPO.update()` 的第 1 个 minibatch 时，L194–L195 会无条件用 `self.learning_rate`（`1e-3`）覆写 `param_group["lr"]`，导致学习率瞬间跳升数倍，对已收敛策略产生不必要的梯度冲击。

- **修复方案**：
  - 在 [train.py](../scripts/sugar_rl/train.py#L304) `runner.load(resume_path)` 之后同步：
    ```python
    if hasattr(runner.alg, "learning_rate") and hasattr(runner.alg, "optimizer") and runner.alg.optimizer.param_groups:
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
    ```

- **验证方式**：
  - 模拟保存 `optimizer.param_groups[0]["lr"] == 2e-4`、`iter == 5000` 的 checkpoint 并 `--resume`，断言加载后 `runner.alg.learning_rate == 2e-4` 且首个 minibatch 未跳回 `1e-3`。

---

## 5. 非功能缺陷提示（性能与文档维护）

1. **`MotionLoader.body_*` 每步高频全量花式索引拷贝（显存/性能热点）**
   - 位置：[commands.py](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L98-L102) & [L155-L182](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L155-L182)
   - 说明：`MotionLoader` 始终按 `35` 个 body 分配 `_body_pos_w` / `_body_quat_w` / `_body_lin_vel_w` / `_body_ang_vel_w`，而 `len(self._body_indexes) == 14`。这导致 `body_pos_w` 等 4 个 `@property` 每次被访问都会执行 `self._body_*[:, :, self._body_indexes]`，在 GPU 上分配并拷贝整张 `(num_motion, max_time_step, 14, 3/4)` 大张量；单控制步内该属性会被观测与命令模块调用十余次。
   - 建议：在 `MotionLoader.__init__` 加载完毕后直接预切片为 `14` 个 body 存储，避免每步重复拷贝。
2. **历史排查文档同步**
   - [docs/REMAINING_BUGS_REPORT.md](./REMAINING_BUGS_REPORT.md) 仍记录二轮修复前状态，后续可将已修复条目同步归档或保留作为阶段性快照（以本三轮报告为最新基线）。

---

## 6. 推荐修复优先级

1. **P0（直接影响训练/Rollout 数据正确性与多窗口对齐）**：
   - **R3-01**：在 `_update_command()` 与 `_collect_rollout_step()` 中使用 `stepped_mask = self._env.episode_length_buf > 0` 隔离刚重置 env，并修正 Stage 2 快照与 `time_steps += 1` 顺序。
2. **P1（消除特定功能开关崩溃与静默失效）**：
   - **R3-02**：`BaseWorkspace.save_snapshot()` 调用 `wait_for_saving_thread()` 并解包 `AcceleratedOptimizer`。
   - **R3-03**：`train.py` 补齐 `--load_from_distillation` 独立触发条件与无效 `--checkpoint` 路径校验。
3. **P2（续训稳定性与训练吞吐优化）**：
   - **R3-04**：续训后同步 `runner.alg.learning_rate`。
   - 性能优化：`MotionLoader` 预切片 14-body 张量。

---

## 7. 核验边界声明

- **已在本机证实**：
  - 全仓库 72 个 `.py` 文件通过 Python 3.10 `py_compile` 编译检查；
  - 全量 AST 检查确认全部 6 处 `torch.load` 均含 `weights_only=False` 与 `map_location`，无重复字典键、重复装饰器或错误 `assert print(...)`，核心类（`MotionLoader`、`MotionCommand`、`BCPPO`、`Generator`、`GeneratorWrapper`、`TrainGeneratorWorkspace`、`BaseWorkspace`、`GeneratorDataset`、`StreamingReplayBuffer`）无未定义 `self` 属性访问；
  - 纯 Python 仿真已确定性复现 **R3-01**（Window 1/2 第 0 帧 `(100, 101, 0)` / `(200, 201, 0)` 错位与零动作污染、`max_empty_retries=3` 停留在 `1` 后归零、推理 `eval_timeout` 重置后 `time_steps=1`）以及 **R3-02**（序列化已结束 `threading.Thread` 抛出 `TypeError: cannot pickle '_thread.lock' object`）。
- **未在本机实测**：
  - 本机未安装 IsaacLab、PyTorch、RSL-RL、NumPy 与 GPU 仿真环境，因此端到端仿真训练曲线、GPU 显存占用与修复后的真机/仿真回归需在完整 IsaacLab + GPU 环境中验证。
