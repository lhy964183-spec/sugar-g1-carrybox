# SUGAR 项目四轮 Bug 排查与剩余缺陷报告

> **排查日期**：2026-12-04  
> **排查范围**：全仓库 72 个 `.py` 文件、全部 YAML 配置、`setup.py` / `pyproject.toml`、`train.sh` 与 `inference.sh`  
> **基线说明**：在一轮 [BUG_AUDIT_REPORT.md](./BUG_AUDIT_REPORT.md)（`BUG-01` ~ `BUG-13`）、[GENERATOR_NOISE_MATCHING_BUG.md](./GENERATOR_NOISE_MATCHING_BUG.md)、二轮 [REMAINING_BUGS_REPORT.md](./REMAINING_BUGS_REPORT.md)（`NEW-01` ~ `NEW-09`）以及三轮 [ROUND3_BUG_AUDIT_REPORT.md](./ROUND3_BUG_AUDIT_REPORT.md)（`R3-01` ~ `R3-04` 与 `MotionLoader` 预切片优化）均已落地修复的基础上，进行第四轮全量独立复核。  
> **方法与边界**：基于全量源码逐行通读、端到端生命周期与张量/设备/分布式状态推演、全仓 AST 静态检查（未定义标识符、自定义 MDP 参数签名、`gym.register` 入口类、危险 API 模式）、Python 3.10 `py_compile` 编译验证，以及纯 Python 逻辑复现；本机未安装 IsaacLab / PyTorch / RSL-RL / GPU 训练环境（详见第 7 节）。

---

## 1. 端到端流水线剩余缺陷分布

- **总体结论**：默认单卡端到端主链路（`train.sh` + `inference.sh`）**未发现新的高危（P0）阻断性 bug**；剩余缺陷主要集中在**非默认设备（`--device`）、多卡 DDP 续训、边界回退逻辑与辅助入口**。

```mermaid
flowchart LR
    R["Refiner 训练<br/>(train_refiner)"] --> RR["Refiner Rollout<br/>& process_refiner_rollout"]
    RR --> T["Tracker 训练<br/>(BCPPO)"]
    T --> TR["Tracker Rollout<br/>& process_tracker_rollout"]
    TR --> G["Generator 训练<br/>(sugar_il)"]
    G --> INF["联合推理<br/>(Inference)"]

    R -.- R4_1a["R4-01: 非分布式 --device 未同步 agent_cfg.device<br/>R4-04: --distill_experiment 不识别相对目录"]
    T -.- R4_3["R4-03: source_motion_name 缺失时误回退错配 Teacher<br/>R4-06: contact_label 返回 bool 张量"]
    G -.- R4_2["R4-02: 多卡 DDP 续训 LR 回退 P 倍 & max_train_steps 错算<br/>R4-05/07/08: 直接入口未 resolve / val_mask / kwargs 不一致"]
    INF -.- R4_1b["R4-01: play.py 非默认 --device 未同步 agent_cfg.device"]
```

---

## 2. 三轮报告（`R3-01` ~ `R3-04` 及性能优化）复核状态对照表

| 历史编号 | 当前状态 | 复核结论与落地位置 |
|---|---|---|
| **R3-01** | ✅ 已修复 | [commands.py:743-746](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L743-L746) 与 [commands.py:1520-1540](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1520-L1540) 已使用 `stepped_mask = self._env.episode_length_buf > 0` 隔离本步刚重置的 env，并将 `self.time_steps[stepped_mask] += 1` 调整至 `init_pool` Stage 2 候选快照之前 |
| **R3-02** | ✅ 已修复 | [base_workspace.py:146](../source/sugar_il/sugar_il/workspace/base_workspace.py#L146) 已在 `save_snapshot()` 开头调用 `self.wait_for_saving_thread()`；[train_generator_workspace.py:422-427](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L422-L427) 已临时解包 `AcceleratedOptimizer` 后再执行快照序列化 |
| **R3-03** | ✅ 已修复 | [train.py:237-246](../scripts/sugar_rl/train.py#L237-L246) 已将 `args_cli.load_from_distillation` 纳入外层 `should_load_ckpt` 守卫，并新增 `_is_path_like()`（[train.py:144-152](../scripts/sugar_rl/train.py#L144-L152)）对不存在的路径型 `--checkpoint` 直接抛 `FileNotFoundError` |
| **R3-04** | ✅ 已修复 | [train.py:326-333](../scripts/sugar_rl/train.py#L326-L333) 已在 `runner.load(resume_path)` 后将恢复的 `optimizer.param_groups[0]["lr"]` 同步回 `runner.alg.learning_rate` |
| **性能优化（`MotionLoader` 预切片）** | ✅ 已落地 | [commands.py:96-111](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L96-L111) 与 [commands.py:134-143](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L134-L143) 已在初始化时按 `body_idx_cpu` 预切片存储 14 个受跟踪刚体，消除每步 GPU 整张量花式索引拷贝 |

---

## 3. 四轮新发现剩余 Bug 总览表

| 编号 | 级别 | 类型 | 所属模块 | 精确位置 | 摘要 | 影响阶段 |
|---|---|---|---|---|---|---|
| **R4-01** | 中 | 设备同步遗漏 | `scripts` | [train.py:199-211, 293, 301](../scripts/sugar_rl/train.py#L199-L211)<br>[play.py:99-105, 142, 190-196](../scripts/sugar_rl/play.py#L99-L105)<br>[cli_args.py:62-97](../scripts/sugar_rl/cli_args.py#L62-L97) | 非分布式模式下 `--device` 仅更新 `env_cfg.sim.device`，未同步至 `agent_cfg.device`，指定 `--device cuda:1` 或 `--device cpu` 时跨设备崩溃 | Refiner / Tracker 训练、Rollout 与联合推理 |
| **R4-02** | 中 | 分布式步数错算 | `sugar_il` | [train_generator_workspace.py:163-191](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L163-L191)<br>[train_generator_workspace.py:206-208, 241-276](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L206-L208) | 多卡 DDP（`num_processes > 1`）下 `resume=True` 未乘进程数导致 LR 调度进度回退 `P` 倍；且 `max_train_steps` 未按进程数缩放导致总步数错算 | Generator 多卡续训 / 调试 |
| **R4-03** | 低-中 | 回退逻辑缺陷 | `sugar_rl` | [commands.py:238-250](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L238-L250) | `source_motion_name.txt` 存在但目标目录在 `teacher_motion_folder` 中缺失时，未止步跳过而是误落入旧 `parse_motion_id` 回退，可能静默错配错误 Teacher | Tracker 蒸馏对齐 |
| **R4-04** | 低 | CLI 路径解析 | `scripts` | [train.py:51-57](../scripts/sugar_rl/train.py#L51-L57)<br>[train.py:247-264](../scripts/sugar_rl/train.py#L247-L264) | `--distill_experiment` 仅判断 `os.path.isabs()`，传入存在的相对目录路径会被强行拼接 `logs/rsl_rl/` 前缀导致查找失败 | RL 蒸馏初始化训练 |
| **R4-05** | 低 | 辅助入口遗漏 | `sugar_il` | [train_generator_workspace.py:434-441](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L434-L441)<br>[sugar_il_wrapper.py:74-78](../source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py#L74-L78) | `train_generator_workspace.py` 直接入口 `main(cfg)` 未调用 `OmegaConf.resolve(cfg)`，保存的 checkpoint 残留 `${now:...}` 会在 `GeneratorWrapper.load()` 报错 | Generator 直接脚本训练 → 推理加载 |
| **R4-06** | 低 | 张量类型隐患 | `sugar_rl` | [observations.py:710-712](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/observations.py#L710-L712)<br>[commands.py:122, 1912-1914](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1912-L1914) | `observations.contact_label()` 直接返回 `torch.bool` 张量，若配置 noise/clip 或关闭 `concatenate_terms` 将触发 dtype 报错 | Tracker 观测配置扩展 |
| **R4-07** | 低 | 数据划分缺陷 | `sugar_il` | [generator_dataset.py:123-134, 155-175](../source/sugar_il/sugar_il/dataset/generator_dataset.py#L123-L134) | 启用 `max_train_episodes` 下采样后，`get_validation_dataset()` 误用 `~self.train_masks[i]`，将被丢弃的训练轨迹也混入验证集 | Generator 小样本实验验证 |
| **R4-08** | 低 | API 参数不一致 | `sugar_il` | [base_workspace.py:87-135](../source/sugar_il/sugar_il/workspace/base_workspace.py#L87-L135) | `load_checkpoint(..., **kwargs)` 将 `**kwargs` 透传给 `torch.load()`，而 `create_from_checkpoint(..., **kwargs)` 将 `**kwargs` 透传给 `load_payload()` | Workspace 复用 / 外部调用 |

---

## 4. 详细技术分析

### 第一部分：中优先级 Bug

---

#### R4-01：非分布式模式下 `--device` 未同步到 `agent_cfg.device`

- **涉及文件**：
  - [train.py:199-211](../scripts/sugar_rl/train.py#L199-L211)、[L293](../scripts/sugar_rl/train.py#L293)、[L301](../scripts/sugar_rl/train.py#L301)
  - [play.py:99-105](../scripts/sugar_rl/play.py#L99-L105)、[L142](../scripts/sugar_rl/play.py#L142)、[L190-L196](../scripts/sugar_rl/play.py#L190-L196)
  - [cli_args.py:62-97](../scripts/sugar_rl/cli_args.py#L62-L97)

- **当前代码**：

```python
# scripts/sugar_rl/train.py:199-206
env_cfg.seed = agent_cfg.seed
env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

# multi-gpu training configuration
if args_cli.distributed:
    env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
    agent_cfg.device = f"cuda:{app_launcher.local_rank}"
...
# L293
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
```

```python
# scripts/sugar_rl/play.py:99-105, 142, 190
env_cfg = parse_env_cfg(
    args_cli.task,
    device=args_cli.device,
    num_envs=args_cli.num_envs,
    use_fabric=not args_cli.disable_fabric,
    entry_point_key="play_env_cfg_entry_point",
)
...
agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
...
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
```

- **根因分析**：
  - `AppLauncher` 暴露 `--device` 参数，允许用户在多卡服务器上指定非 0 号卡（如 `--device cuda:1`）或在无卡环境指定 `--device cpu` 进行单进程训练或推理。
  - `train.py` 与 `play.py` 均只把 `args_cli.device` 写入了 `env_cfg.sim.device`，而 `cli_args.update_rsl_rl_cfg()` 从未更新 `agent_cfg.device`（其基类 `RslRlOnPolicyRunnerCfg` 默认值为 `"cuda:0"`）。
  - 在非 `--distributed` 模式下：
    - `train.py` 创建的仿真环境在 `cuda:1`（或 `cpu`），但 `OnPolicyRunner`、`ActorCritic`、`RolloutStorage`、`BCPPO.teacher_model` 以及 `--load_from_distillation` 加载的权重全部位于 `cuda:0`，首个 rollout step 就会抛出 `RuntimeError: Expected all tensors to be on the same device`。
    - `play.py` 创建 `OnPolicyRunner` / `DistillationRunner` 时同样使用 `"cuda:0"`（会在 `--device cpu` 下直接报 CUDA 不可用，或在 `--device cuda:1` 下错误占用 `cuda:0` 显存并在 `BCPPO` 初始化时将 `teacher_model` 加载到错误设备）。

- **修复方案**：
  - 在 [train.py:200](../scripts/sugar_rl/train.py#L200) 之后补充：
    ```python
    agent_cfg.device = env_cfg.sim.device
    ```
  - 在 [play.py:142](../scripts/sugar_rl/play.py#L142) 之后同样补充：
    ```python
    agent_cfg.device = env_cfg.sim.device
    ```

- **验证方式**：
  - 在多卡机器上运行 `python scripts/sugar_rl/train.py --task Sugar-G129dof-CarryBox-Refiner --device cuda:1 --num_envs 16 --max_iterations 2 --headless` 与对应 `play.py --device cuda:1`，确认 `env.device == runner.device == "cuda:1"` 且无跨设备错误、GPU 0 显存占用为 0。

---

#### R4-02：`TrainGeneratorWorkspace` 多卡 DDP 下 `resume=True` 学习率调度回退 `P` 倍 & `max_train_steps` 总步数错算

- **涉及文件**：
  - [train_generator_workspace.py:163-191](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L163-L191)
  - [train_generator_workspace.py:206-208](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L206-L208) & [L241-L276](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L241-L276)

- **当前代码**：

```python
# source/sugar_il/sugar_il/workspace/train_generator_workspace.py:163-181
steps_per_epoch = len(train_dataloader)
if cfg.training.max_train_steps is not None:
    steps_per_epoch = min(steps_per_epoch, cfg.training.max_train_steps)
num_training_steps = max(
    1, (steps_per_epoch * cfg.training.num_epochs) // cfg.training.gradient_accumulate_every
)
scheduler_step = self.global_step // cfg.training.gradient_accumulate_every
if scheduler_step > 0:
    for group in self.optimizer.param_groups:
        group.setdefault('initial_lr', cfg.optimizer.lr)
lr_scheduler = get_scheduler(
    cfg.training.lr_scheduler,
    optimizer=self.optimizer,
    num_warmup_steps=cfg.training.lr_warmup_steps,
    num_training_steps=num_training_steps,
    last_epoch=scheduler_step - 1
)
...
# L206
train_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler = accelerator.prepare(
    train_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler
)
```

- **根因分析**：
  - 在 `accelerate` 默认 `split_batches=False` 配置下：
    1. L163 处的 `len(train_dataloader)` 取自 `accelerator.prepare()` 之前，代表**未分片的全局 batch 数**（例如总计 400 个 batch）；
    2. `accelerator.prepare()` 之后，`train_dataloader` 按进程数 `P = accelerator.num_processes`（例如 4 卡）分片为每卡 100 个 batch，同时 `lr_scheduler` 被包装为 `AcceleratedScheduler`，每次调用 `lr_scheduler.step()` 内部会对底层调度器连续执行 **`P` 次 `.step()`**（每轮仍推进 400 步以匹配 `num_training_steps`）；
    3. 但 `self.global_step`（L271、L409）只按**单卡本地 batch** 递增（每轮递增 100）。
  - 由此产生两个多卡缺陷：
    1. **多卡续训 LR 进度回退 `P` 倍**：4 卡训练完第 0 轮后，底层 `lr_scheduler` 已推进 400 步，但 `latest.ckpt` 保存的 `global_step = 100`。`resume=True` 时 L169 算出 `scheduler_step = 100` 并传给 `last_epoch = 99`（正确值应为 `399`），导致学习率曲线向前回退 4 倍（例如已结束 warmup 的训练退回 warmup 阶段）。
    2. **多卡 `max_train_steps` / `debug=True` 总步数低估 `P` 倍**：L165 用单卡截断阈值 `max_train_steps` 直接与未分片的 `len(train_dataloader)` 取 `min`，使 `num_training_steps` 按单卡步数计算；但循环中每卡跑 `max_train_steps` 步、`AcceleratedScheduler` 每步推进 `P` 次，实际推进步数是 `num_training_steps` 的 `P` 倍，导致余弦退火提前越界。

- **纯 Python 数值复现**：

```text
[Bug 2 Repro] P=4: actual_lr_steps=400, resumed_lr_steps=100 (off by 4x)
```

- **修复方案**：
  - 计算 `effective_processes = 1 if accelerator.split_batches else accelerator.num_processes`：
    ```python
    effective_processes = 1 if accelerator.split_batches else accelerator.num_processes
    steps_per_epoch = len(train_dataloader)
    if cfg.training.max_train_steps is not None:
        steps_per_epoch = min(steps_per_epoch, cfg.training.max_train_steps * effective_processes)
    num_training_steps = max(
        1, (steps_per_epoch * cfg.training.num_epochs) // cfg.training.gradient_accumulate_every
    )
    scheduler_step = self.global_step // cfg.training.gradient_accumulate_every
    lr_scheduler_step = scheduler_step * effective_processes
    if lr_scheduler_step > 0:
        for group in self.optimizer.param_groups:
            group.setdefault('initial_lr', cfg.optimizer.lr)
    lr_scheduler = get_scheduler(
        ...,
        last_epoch=lr_scheduler_step - 1
    )
    ```
  - 注：`ema.step()` 在本地每个 optimizer step 仅调用 1 次，因此 `ema.optimization_step` 继续使用 `scheduler_step` 即可保持一致。

- **验证方式**：
  - 使用 `accelerate launch --num_processes 2` 运行 `training.debug=True checkpoint.save_last_ckpt=True`，对比连续跑 2 轮 vs 第 0 轮后 `training.resume=True` 续训第 1 轮，断言第 1 轮首步的 `lr_scheduler.get_last_lr()[0]` 与连续训练完全一致。

---

### 第二部分：低-中优先级 Bug

---

#### R4-03：`source_motion_name.txt` 指向缺失目录时误落入旧回退，可能静默错配 Teacher

- **涉及文件**：
  - [commands.py:236-256](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L236-L256)

- **当前代码**：

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:236-250
for f in motion_files:
    matched_teacher = None
    source_name_file = f / "source_motion_name.txt"
    if source_name_file.is_file():
        src_name = source_name_file.read_text(encoding="utf-8").strip()
        if src_name in teacher_name_set:
            matched_teacher = src_name
    if matched_teacher is None:
        # Legacy fallback when source_motion_name.txt is absent
        try:
            mid = parse_motion_id(f.name)
            matched_teacher = teacher_motion_dict.get(mid, None)
        except ValueError:
            matched_teacher = None
```

- **根因分析**：
  - L244 的注释明确意图是“仅当 `source_motion_name.txt` 不存在时启用旧回退”，但 L243 写成了独立的 `if matched_teacher is None:` 而非 `else:`。
  - 假设原始 `teacher_motion_folder` 含 1-based 目录 `data_001`、`data_002`、`data_003`（Refiner rollout 按 0-based 位置索引写出 `data_000_000_t0`、`data_001_001_t0`、`data_002_002_t0`，并分别在 `source_motion_name.txt` 写明 `data_001`/`data_002`/`data_003`）。若后续从 `teacher_motion_folder` 删去了 `data_002`，加载 `data_001_001_t0` 时：
    1. 读取 `source_motion_name.txt` 得到 `"data_002"`，不在 `teacher_name_set` 中，`matched_teacher` 仍为 `None`；
    2. 代码误进入 L243 旧回退，解析目录名 `data_001_001_t0` 得 `mid = 1`，命中 `teacher_motion_dict[1] == "data_001"`；
    3. 最终**静默将原属 `data_002` 的 student 轨迹配对给了 `data_001` 的 teacher**（若两条轨迹帧数恰好差 `<= 2`，甚至不会触发 L281 断言）。

- **纯 Python 复现输出**：

```text
[Bug 3 Repro] student=data_001_001_t0 (true source=data_002, absent) -> matched_teacher=data_001
```

- **修复方案**：
  - 当 `source_name_file.is_file()` 且内容非空时，将其视为权威源名称，不再回退 `parse_motion_id`：
    ```python
    source_name_file = f / "source_motion_name.txt"
    src_name = source_name_file.read_text(encoding="utf-8").strip() if source_name_file.is_file() else ""
    if src_name:
        if src_name in teacher_name_set:
            matched_teacher = src_name
    else:
        # Legacy fallback only when source_motion_name.txt is absent or empty
        try:
            mid = parse_motion_id(f.name)
            matched_teacher = teacher_motion_dict.get(mid, None)
        except ValueError:
            matched_teacher = None
    ```

- **验证方式**：
  - 使用上述 `data_001`/`data_003` 目录配合 `data_001_001_t0/source_motion_name.txt = "data_002"` 运行单元测试，断言 `matched_teacher is None` 并打印缺失警告，不发生跨轨迹错配。

---

### 第三部分：低优先级与边界问题

---

#### R4-04：`--distill_experiment` 不识别相对目录路径
- **位置**：[train.py:51-57](../scripts/sugar_rl/train.py#L51-L57)、[train.py:249-255](../scripts/sugar_rl/train.py#L249-L255)
- **说明**：参数帮助文档注明 `--distill_experiment` 接受“Path or experiment name”，但 L250 仅判断 `if os.path.isabs(args_cli.distill_experiment):`，当用户传入项目内相对目录路径（如 `--distill_experiment outputs/CarryBox_exp/logs/distill`）时，会被无条件拼接成 `logs/rsl_rl/outputs/...` 导致找不到目录。
- **建议**：改为 `if os.path.isabs(args_cli.distill_experiment) or os.path.isdir(args_cli.distill_experiment): distill_log_path = os.path.abspath(args_cli.distill_experiment)`。

#### R4-05：`train_generator_workspace.py` 直接入口 `main(cfg)` 未调用 `OmegaConf.resolve(cfg)`
- **位置**：[train_generator_workspace.py:434-441](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L434-L441)、[sugar_il_wrapper.py:74-78](../source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py#L74-L78)（对照 [scripts/sugar_il/train.py:23](../scripts/sugar_il/train.py#L23)）
- **说明**：通过 `scripts/sugar_il/train.py` 启动时会先执行 `OmegaConf.resolve(cfg)`，但直接运行 `train_generator_workspace.py` 时未调用 `OmegaConf.resolve(cfg)`，导致保存的 `payload['cfg']` 残留未解析的 `${now:...}` 插值；后续在 `scripts/sugar_rl/play.py`（未初始化 Hydra `now` resolver）中调用 `GeneratorWrapper.load()` 执行 `OmegaConf.resolve(cfg)` 时会抛出 `UnsupportedInterpolationType`。
- **建议**：在 `train_generator_workspace.py` 的 `main(cfg)` 开头补上 `OmegaConf.resolve(cfg)`。

#### R4-06：`observations.contact_label()` 直接返回 `torch.bool` 张量
- **位置**：[observations.py:710-712](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/observations.py#L710-L712)
- **说明**：`command.contact_label` 的 dtype 为 `torch.bool`（[commands.py:122](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L122)），而 `observations.py` 中其余所有观测均返回 `float32`。目前因 `base_tracker_env_cfg.py:228` 未对该项配置 noise/clip/history 且 `concatenate_terms=True` 在 `torch.cat` 时隐式提升为 `float32` 才未暴露；一旦为该项开启噪声、裁剪或关闭拼接即触发 dtype 报错。
- **建议**：改为 `return command.contact_label.float().reshape(env.num_envs, -1)`。

#### R4-07：`GeneratorDataset` 启用 `max_train_episodes` 时验证集被丢弃的训练轨迹污染
- **位置**：[generator_dataset.py:123-134](../source/sugar_il/sugar_il/dataset/generator_dataset.py#L123-L134)、[generator_dataset.py:155-175](../source/sugar_il/sugar_il/dataset/generator_dataset.py#L155-L175)
- **说明**：`__init__` 中先生成 `val_mask`，再对 `train_mask = ~val_mask` 执行 `downsample_mask(..., max_n=max_train_episodes)`；随后 `get_validation_dataset()` 使用 `~self.train_masks[i]` 构造验证采样器。若 `max_train_episodes` 非 `None`，被下采样剔除的训练轨迹也会进入 `~self.train_masks[i]` 污染验证指标。
- **建议**：在 `__init__` 中同步保存 `self.val_masks.append(val_mask)`，并在 `get_validation_dataset()` 中使用 `episode_mask=self.val_masks[i]`。

#### R4-08：`BaseWorkspace.load_checkpoint` 与 `create_from_checkpoint` 的 `**kwargs` 透传不一致
- **位置**：[base_workspace.py:105-135](../source/sugar_il/sugar_il/workspace/base_workspace.py#L105-L135)
- **说明**：`load_checkpoint(..., **kwargs)`（L105-L120）将 `**kwargs` 全部透传给 `torch.load()`，未传递给 `self.load_payload()`；而 `create_from_checkpoint(..., **kwargs)`（L123-L135）将 `**kwargs` 传给 `instance.load_payload()`。若调用方按 Diffusion Policy 习惯传入 `load_checkpoint(..., strict=False)` 会直接在 `torch.load()` 抛出 `TypeError`。
- **建议**：显式列出 `map_location='cpu', weights_only=False` 作为 `load_checkpoint` 的具名参数，并将剩余 `**kwargs` 统一透传给 `self.load_payload()`（仅对 `nn.Module` 传递 `strict` 等参数，避免 `Optimizer.load_state_dict` 拒收）。

---

## 5. 非功能配置与文档维护提示

1. **`base_tracker_env_cfg.py` 残留 `debug_vis=True`**
   - 位置：[base_tracker_env_cfg.py:155](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/base_tracker_env_cfg.py#L155)
   - 说明：Refiner 基类（[base_refiner_env_cfg.py:154](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_refiner/base_refiner_env_cfg.py#L154)）与 Inference 基类（[base_inference_env_cfg.py:159](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/base_inference_env_cfg.py#L159)）均已设为 `debug_vis=False`，仅 Tracker 基类仍为 `debug_vis=True`，在 4096 环境训练时会创建额外可视化 marker，建议改为 `False`（或在 `RobotPlayEnvCfg` 中按需开启）。
2. **历史排查文档快照说明**
   - [docs/ROUND3_BUG_AUDIT_REPORT.md](./ROUND3_BUG_AUDIT_REPORT.md) 保留作为三轮修复前的阶段性快照，其 `R3-01` ~ `R3-04` 落地状态已汇总于本报告第 2 节，后续排查以本四轮报告为最新基线。

---

## 6. 推荐修复优先级

1. **P1（影响非默认 GPU / 多卡续训与数据对齐健壮性）**：
   - **R4-01**：`train.py` 与 `play.py` 补齐 `agent_cfg.device = env_cfg.sim.device`。
   - **R4-02**：`TrainGeneratorWorkspace` 按 `effective_processes` 修正多卡 `resume=True` 的 `last_epoch` 与 `max_train_steps` 总步数。
   - **R4-03**：`MotionCommand.__init__` 仅在 `source_motion_name.txt` 缺失/为空时启用旧 ID 回退，杜绝跨轨迹静默错配。
2. **P2（边界清理与 API 一致性）**：
   - **R4-04** ~ **R4-08** 及 `base_tracker_env_cfg.py` 的 `debug_vis=False`。

---

## 7. 核验边界声明

- **已在本机证实**：
  - 全仓库 72 个 `.py` 文件通过 Python 3.10 `py_compile` 编译检查（0 错误）；
  - 全量 AST 静态检查确认：全仓无运行时未定义标识符；所有自定义 MDP 函数与环境配置中 `ObsTerm` / `RewTerm` / `EventTerm` / `DoneTerm` 的 `params` 键值完全匹配；全部 30 个 `gym.register` 任务入口模块与配置类均存在；全部 6 处 `torch.load` 均包含 `weights_only=False` 与 `map_location`；
  - 纯 Python 脚本已确定性复现 **R4-02**（4 卡 `P=4` 时 `actual_lr_steps=400` vs `resumed_lr_steps=100`，回退 4×）与 **R4-03**（`source_motion_name.txt="data_002"` 缺失时静默错配到 `data_001`）。
- **未在本机实测**：
  - 当前机器未安装 IsaacLab、PyTorch、RSL-RL、Accelerate、NumPy 与 GPU 仿真环境，因此 **R4-01**（多卡 `--device cuda:1`）、**R4-02**（`accelerate launch` 多卡 DDP 续训）及全流程仿真训练回归需在具备完整 IsaacLab + GPU 环境的机器上实测验证。
