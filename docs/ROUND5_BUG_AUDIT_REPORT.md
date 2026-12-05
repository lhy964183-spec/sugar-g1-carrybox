# SUGAR 项目五轮 Bug 排查与剩余缺陷报告

> **排查日期**：2026-12-04  
> **排查范围**：全仓库 72 个 `.py` 文件、全部 YAML 配置、`setup.py` / `pyproject.toml`、`train.sh` 与 `inference.sh`  
> **基线说明**：在一轮 [BUG_AUDIT_REPORT.md](./BUG_AUDIT_REPORT.md)（`BUG-01` ~ `BUG-13`）、[GENERATOR_NOISE_MATCHING_BUG.md](./GENERATOR_NOISE_MATCHING_BUG.md)、二轮 [REMAINING_BUGS_REPORT.md](./REMAINING_BUGS_REPORT.md)（`NEW-01` ~ `NEW-09`）、三轮 [ROUND3_BUG_AUDIT_REPORT.md](./ROUND3_BUG_AUDIT_REPORT.md)（`R3-01` ~ `R3-04` 与 `MotionLoader` 预切片优化）以及四轮 [ROUND4_BUG_AUDIT_REPORT.md](./ROUND4_BUG_AUDIT_REPORT.md)（`R4-01` ~ `R4-08` 与 Tracker `debug_vis=False`）**均已落地修复**的基础上，进行第五轮全量独立复核。  
> **方法与边界**：基于全量源码逐行通读、端到端数据/张量/坐标系与时序对齐推演、全仓 AST 静态检查（CLI 参数消费、MDP 函数签名与配置参数匹配、类属性读写、6 任务 × 3 阶段配置矩阵）、Python 3.10 `compileall` 编译验证，以及纯 Python 实测复现；本机未安装 IsaacLab / PyTorch / RSL-RL / Accelerate / GPU 仿真环境（详见第 7 节）。

---

## 1. 端到端流水线剩余缺陷分布

- **总体结论**：默认单卡端到端主链路（[train.sh](../train.sh) + [inference.sh](../inference.sh)）**无新的高危（P0 / P1）阻断性 bug**；剩余缺陷均为**低或低-中优先级边界问题**，集中在 CLI 参数覆写、多卡 DDP 验证采样分支、Rollout 低并发缩放以及未启用的可选功能分支。

```mermaid
flowchart LR
    R["Refiner 训练<br/>(train_refiner)"] --> RR["Refiner Rollout<br/>& process_refiner_rollout"]
    RR --> T["Tracker 训练<br/>(BCPPO)"]
    T --> TR["Tracker Rollout<br/>& process_tracker_rollout"]
    TR --> G["Generator 训练<br/>(sugar_il)"]
    G --> INF["联合推理<br/>(Inference)"]

    R -.- R5_1a["R5-01: --experiment_name 失效 & --resume 覆写 Hydra<br/>R5-05: push_by_setting_velocity_on_contact 缺 env_ids=None 兜底"]
    RR -.- R5_3a["R5-03: num_envs 小于 num_motion 时静默漏轨迹"]
    T -.- R5_4["R5-04: BCPPO symmetry 残留 assert False 与 shape 混用"]
    TR -.- R5_3b["R5-03: 短轨迹期望计数为 0"]
    G -.- R5_2["R5-02: DDP 主进程独自迭代 DataLoaderShard"]
    INF -.- R5_1b["R5-01: play.py 同样静默忽略 --experiment_name"]
```

---

## 2. 四轮报告（`R4-01` ~ `R4-08` 及配置提示）复核状态对照表

| 历史编号 | 当前状态 | 复核结论与落地位置 |
|---|---|---|
| **R4-01** | ✅ 已修复 | [train.py:201](../scripts/sugar_rl/train.py#L201) 与 [play.py:143](../scripts/sugar_rl/play.py#L143) 均已补齐 `agent_cfg.device = env_cfg.sim.device` |
| **R4-02** | ✅ 已修复 | [train_generator_workspace.py:165-185](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L165-L185) 已按 `effective_processes = 1 if accelerator.split_batches else accelerator.num_processes` 缩放 `max_train_steps` 与 `lr_scheduler_step` |
| **R4-03** | ✅ 已修复 | [commands.py:239-250](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L239-L250) 已将非空 `source_motion_name.txt` 视为权威源名称，仅在缺失/为空时才回退 `parse_motion_id` |
| **R4-04** | ✅ 已修复 | [train.py:251-252](../scripts/sugar_rl/train.py#L251-L252) 已改为 `if os.path.isabs(...) or os.path.isdir(...):` 识别存在的相对目录路径 |
| **R4-05** | ✅ 已修复 | [train_generator_workspace.py:442-445](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L442-L445) 直接入口 `main(cfg)` 开头已补上 `OmegaConf.resolve(cfg)` |
| **R4-06** | ✅ 已修复 | [observations.py:710-712](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/observations.py#L710-L712) 已改为 `command.contact_label.float().reshape(env.num_envs, -1)` |
| **R4-07** | ✅ 已修复 | [generator_dataset.py:104, 124-135, 157-179](../source/sugar_il/sugar_il/dataset/generator_dataset.py#L124-L179) 已保留真实 `self.val_masks`，并在 `get_validation_dataset()` 中使用 `val_mask = self.val_masks[i]` |
| **R4-08** | ✅ 已修复 | [base_workspace.py:94-124](../source/sugar_il/sugar_il/workspace/base_workspace.py#L94-L124) 已将 `map_location='cpu', weights_only=False` 显式具名，剩余 `**kwargs` 统一透传给 `load_payload()` 且仅向 `nn.Module` 传递 |
| **R4 配置提示** | ✅ 已修复 | [base_tracker_env_cfg.py:155](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/base_tracker_env_cfg.py#L155) 已将 `debug_vis` 改为 `False`，与 Refiner / Inference 基类一致 |

---

## 3. 五轮新发现剩余 Bug 总览表

| 编号 | 级别 | 类型 | 所属模块 | 精确位置 | 摘要 | 影响阶段 |
|---|---|---|---|---|---|---|
| **R5-01** | 低-中 | CLI 参数缺陷 | `scripts` | [cli_args.py:25-30, 56-97](../scripts/sugar_rl/cli_args.py#L25-L97)<br>[train.py:179, 214-215](../scripts/sugar_rl/train.py#L179)<br>[play.py:142, 151-152](../scripts/sugar_rl/play.py#L142) | `--experiment_name` 已声明但从未写入 `agent_cfg.experiment_name`，被静默忽略；且 `--resume` 默认值 `False` 通过 `is not None` 无条件覆写 Hydra 的 `agent.resume=True` | Refiner / Tracker 训练、Play 与推理 |
| **R5-02** | 低-中 | 分布式迭代风险 | `sugar_il` | [train_generator_workspace.py:210-212, 341-367](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L341-L367)<br>[train_generator_workspace.yaml:70-75](../source/sugar_il/sugar_il/config/train_generator_workspace.yaml#L70-L75) | 多卡 DDP 下主进程在 `is_main_process` 内独自调用 `next(iter(val_dataloader))`（经 `accelerator.prepare` 包装为 `DataLoaderShard`）；开启 `val_dataloader.shuffle=True` 必触发 NCCL 死锁，默认也会导致迭代器/worker 状态不对称 | Generator 多卡 DDP 训练 |
| **R5-03** | 低 | Rollout 边界缺陷 | `sugar_rl` | [commands.py:632, 720-732, 1147](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L720-L732) | Rollout 模式下若 `--num_envs < num_motion`，超出部分的轨迹被静默跳过且无告警；且 `motion_length <= 100` 的短轨迹期望数误计为 `0`（实际仍会跑并保存 1 条） | Refiner / Tracker 低并发 Rollout |
| **R5-04** | 低 | 死代码 / 适配缺陷 | `sugar_rl` | [rsl_rl_bcppo.py:118, 125-138, 276-284](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L125-L138) | `BCPPO` 的 `symmetry` 分支残留调试语句 `assert False, "please check symmtry"`，且 L283 使用 `obs_batch.shape[0]` 而非与 `TensorDict` 匹配的 `obs_batch.batch_size[0]` | Tracker（仅当启用 `symmetry` 时） |
| **R5-05** | 低 | 边界与注解缺陷 | `sugar_rl` | [events.py:95-119](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/events.py#L95-L119) | `push_by_setting_velocity_on_contact()` 未处理 `env_ids is None`（与同文件其余两个事件函数不一致），若配置 `is_global_time=True` 会触发 `TypeError`；局部注解 `RigidObject` / `MotionCommand` 未导入 | RL 事件扩展（全局定时推送） |

---

## 4. 详细技术分析

### 第一部分：低-中优先级 Bug

---

#### R5-01：`cli_args.py` 忽略 `--experiment_name` 且 `--resume` 默认值覆写 Hydra 配置

- **涉及文件**：
  - [cli_args.py:25-30](../scripts/sugar_rl/cli_args.py#L25-L30)、[L56-L59](../scripts/sugar_rl/cli_args.py#L56-L59)、[L62-L97](../scripts/sugar_rl/cli_args.py#L62-L97)
  - [train.py:179, 214-215](../scripts/sugar_rl/train.py#L179)
  - [play.py:142, 151-152](../scripts/sugar_rl/play.py#L142)

- **当前代码**：

```python
# scripts/sugar_rl/cli_args.py:25-30
arg_group.add_argument(
    "--experiment_name", type=str, default=None, help="Name of the experiment folder where logs will be stored."
)
arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")
# -- load arguments
arg_group.add_argument("--resume", action="store_true", default=False, help="Whether to resume from a checkpoint.")
```

```python
# scripts/sugar_rl/cli_args.py:72-97
if hasattr(args_cli, "seed") and args_cli.seed is not None:
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)
    agent_cfg.seed = args_cli.seed
if args_cli.resume is not None:
    agent_cfg.resume = args_cli.resume
if args_cli.load_run is not None:
    agent_cfg.load_run = args_cli.load_run
if args_cli.checkpoint is not None:
    agent_cfg.load_checkpoint = args_cli.checkpoint
if args_cli.run_name is not None:
    agent_cfg.run_name = args_cli.run_name
...
if agent_cfg.experiment_name == "":
    task_name = args_cli.task
    agent_cfg.experiment_name = task_name.lower().replace("-", "_").removesuffix("_play")
```

- **根因分析**：
  1. `add_rsl_rl_args()` 暴露了 `--experiment_name`，但全仓没有任何代码读取 `args_cli.experiment_name`。当用户运行 `train.py --task ... --experiment_name my_exp` 或 `play.py --task ... --experiment_name my_exp` 时，`agent_cfg.experiment_name` 仍被自动填充为小写的任务名，日志读写落入错误目录 `logs/rsl_rl/<task_name>/`。
  2. `--resume` 的默认值为 `False` 而非 `None`，导致 L78 `if args_cli.resume is not None:` 恒成立。当用户利用 `train.py` 的 `@hydra_task_config` 传入 `agent.resume=True`（或配置类默认 `resume=True`）但未同时传 CLI `--resume` 时，会被 L79 静默改回 `False`。

- **本机纯 Python 复现输出**：

```text
[Bug Check 1a] CLI --experiment_name='custom_exp' -> cfg.experiment_name='sugar_g129dof_carrybox_refiner' (expected 'custom_exp')
[Bug Check 1b] Hydra cfg.resume=True without CLI --resume -> cfg.resume=False (clobbered to False!)
```

- **修复方案**：
  - 在 [cli_args.py:78-80](../scripts/sugar_rl/cli_args.py#L78-L80) 处调整为：
    ```python
    if getattr(args_cli, "experiment_name", None) is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.resume:
        agent_cfg.resume = True
    ```
    （或在 L30 将 `--resume` 默认值改为 `default=None` 保持与其它 CLI 参数一致。）

- **验证方式**：
  - 直接运行纯 Python 单元测试：构造 `args_cli = parser.parse_args(["--experiment_name", "custom_exp"])` 断言 `agent_cfg.experiment_name == "custom_exp"`；构造 `agent_cfg.resume = True` 且不传 `--resume` 断言 `agent_cfg.resume is True`。

---

#### R5-02：`TrainGeneratorWorkspace` 多卡 DDP 下主进程独自迭代 `DataLoaderShard`

- **涉及文件**：
  - [train_generator_workspace.py:210-212](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L210-L212)、[L341-L367](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L341-L367)
  - [train_generator_workspace.yaml:70-75](../source/sugar_il/sugar_il/config/train_generator_workspace.yaml#L70-L75)

- **当前代码**：

```python
# source/sugar_il/sugar_il/workspace/train_generator_workspace.py:210-212
train_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler = accelerator.prepare(
    train_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler
)
```

```python
# source/sugar_il/sugar_il/workspace/train_generator_workspace.py:341-367
if (self.epoch % cfg.training.sample_every) == 0 and accelerator.is_main_process:
    with torch.no_grad():
        ...
        if len(val_dataloader) > 0:
            val_sampling_batch = next(iter(val_dataloader))
            batch = dict_apply(val_sampling_batch, lambda x: x.to(device, non_blocking=True))
            ...
            pred_action = policy.predict_action(batch['obs'], output_path)
            log_action_mse(step_log, 'val', pred_action, gt_action)
```

- **根因分析**：
  - 经 `accelerator.prepare()` 包装后，`val_dataloader` 在多卡 DDP 下是 `accelerate.data_loader.DataLoaderShard`。每次执行 `iter(val_dataloader)` 都会进入 `DataLoaderShard.__iter__()`：
    1. 若 `self.rng_types` 非空（例如用户覆写 `val_dataloader.shuffle=True` 启用随机验证采样时，`synchronized_generator` 非 `None`、`"generator"` 保留在 `rng_types` 中），`__iter__()` 会调用 `synchronize_rng_states()`，底层执行 **`torch.distributed.broadcast(rng_state, 0)`**；因为仅 rank 0 进入 `is_main_process` 分支，其它 rank 未参与该集体通信，导致**确定性 NCCL 死锁**。
    2. 即使在默认 `val_dataloader.shuffle=False` 下（`accelerate` 会移除 `"generator"` 避免广播），rank 0 独自 `next(iter(val_dataloader))` 且未耗尽迭代器，仍会使 rank 0 与其它 rank 的 `DataLoaderShard.iteration` 和 `persistent_workers=True` 预取队列状态失步。

- **修复方案**：
  - 在 `accelerator.prepare()` 之前（或直接在 `val_dataset` 上用单进程小批量 `DataLoader(..., num_workers=0)`）提前取好一份 `val_sampling_batch` 供主进程每 `sample_every` 轮固定/独立采样评估，彻底避免在 `if accelerator.is_main_process:` 内迭代经过 DDP 包装的 `val_dataloader`：
    ```python
    val_sampling_batch = None
    if accelerator.is_main_process and len(val_dataset) > 0:
        val_sample_loader = DataLoader(
            val_dataset,
            batch_size=min(cfg.val_dataloader.batch_size, len(val_dataset)),
            shuffle=False,
            num_workers=0,
        )
        val_sampling_batch = next(iter(val_sample_loader))
    ```

- **验证方式**：
  - 使用 `accelerate launch --num_processes 2` 并传入 `training.debug=True val_dataloader.shuffle=True`，确认第 0 轮与第 1 轮采样评估均不发生 NCCL 挂起，且正常完成训练退出。

---

### 第二部分：低优先级与边界问题

---

#### R5-03：Rollout 模式 `num_envs < num_motion` 静默遗漏轨迹，且短轨迹期望计数为 0

- **位置**：[commands.py:632](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L632)、[commands.py:720-732](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L720-L732)、[commands.py:1147](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1147)
- **说明**：
  1. `_init_rollout_collection()` 与 `_sample_init_state()` 固定按 `env_ids % self.motion.num_motion` 分配轨迹。在 [train.sh](../train.sh#L31) 与 [train.sh](../train.sh#L60) 中均为 `--num_envs 1000`，默认流程下 `rl_dataset` 最多 1000 条尚可覆盖；但若用户因显存受限减小 `--num_envs` 使其小于 `num_motion`（例如 `rl_dataset` 有 900 条而传 `--num_envs 256`），索引 `256..899` 的轨迹会被静默跳过且无任何告警。
  2. L726 对 `motion_length <= 100` 统计 `num_rollouts = 0`，但 `_record_rollout_termination()`（L995-L1025）仍会从 `t=0` 执行并保存 1 条完整轨迹后再置 `rollout_completed=True`，导致 `rollout_expected_total` 偏小（若全部轨迹均 `<= 100` 帧，进度始终显示 `0.0%`）。
- **建议**：
  - 在 `_init_rollout_collection()` 检测到 `self.num_envs < self.motion.num_motion` 时打印显著警告（或按队列机制在 env 完成后领取未覆盖的 `motion_id`）；
  - 将 L726-L727 改为 `if motion_length <= 100: num_rollouts = 1`。

---

#### R5-04：`BCPPO` 的 `symmetry` 分支残留调试 `assert False` 且混用 `TensorDict` 属性

- **位置**：[rsl_rl_bcppo.py:118](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L118)、[L125-L138](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L125-L138)、[L276-L284](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py#L276-L284)
- **说明**：当前 [BCPPORunnerCfg](../source/sugar_rl/sugar_rl/tasks/locomanip/agents/rsl_rl_bcppo_cfg.py#L10-L36) 未配置 `symmetry`，默认不进入该分支。但若后续启用对称数据增强或镜像损失：L127 残留 `assert False, "please check symmtry"` 会直接中止；L283 写为 `int(obs_batch.shape[0] / original_batch_size)`，与 L118 / L138 针对 `TensorDict` 的 `obs_batch.batch_size[0]` 不一致。
- **建议**：若暂不支持对称增强，可在 `__init__` 明确抛出 `NotImplementedError`；若需支持，则移除调试断言并将 L283 统一为 `obs_batch.batch_size[0]`，同时按镜像样本对齐 `teacher_obs_batch`。

---

#### R5-05：`push_by_setting_velocity_on_contact` 缺少 `env_ids is None` 守卫且注解符号未导入

- **位置**：[events.py:95-119](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/events.py#L95-L119)（对照 [L33-L34](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/events.py#L33-L34)、[L70-L73](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/events.py#L70-L73)）
- **说明**：同文件中 `randomize_joint_default_pos` 与 `randomize_rigid_body_com` 均允许 `env_ids: torch.Tensor | None` 并在 `None` 时回退 `torch.arange(env.scene.num_envs, device=...)`，但 `push_by_setting_velocity_on_contact` 未做该守卫。默认 `EventTerm(mode="interval")` 中 `is_global_time=False` 会传入张量因此未触发；若未来改为 `is_global_time=True`（IsaacLab 传 `env_ids=None`），L111 `env_ids[contact_label]` 将抛 `TypeError`。此外 L105-L106 局部注解 `RigidObject` / `MotionCommand` 未在该文件导入（因文件顶部启用了 `from __future__ import annotations`，运行时不报错，但静态类型检查会报错）。
- **建议**：补充 `if env_ids is None: env_ids = torch.arange(env.scene.num_envs, device=asset.device)`，并在 `if TYPE_CHECKING:` 下补齐 `RigidObject` 与 `MotionCommand` 导入。

---

## 5. 工程、依赖与文档维护提示（非运行阻断）

1. **`sugar_il/pyproject.toml` 冗余锁定 `xformers` 与隐式依赖 `dill`**
   - 位置：[source/sugar_il/pyproject.toml:4-23](../source/sugar_il/pyproject.toml#L4-L23)、[README.md:78](../README.md#L78)、[base_workspace.py:8](../source/sugar_il/sugar_il/workspace/base_workspace.py#L8)、[sugar_il_wrapper.py:11](../source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py#L11)
   - 说明：`xformers==0.0.29.post1` 在全仓 72 个 `.py` 文件中**零引用**，但会与 README 为 RTX 5090 推荐的 `torch==2.8.0`（cu128）产生版本约束冲突；同时源码多处直接 `import dill`（10 处引用），但 `pyproject.toml` 未显式声明 `dill`，仅靠 `datasets==2.6.1` 传递安装。建议移除未使用的 `xformers` 锁定并显式添加 `dill`。
2. **Rollout 后处理脚本 `np.load()` 未显式关闭文件句柄且重复导入 `numpy`**
   - 位置：[process_refiner_rollout.py:4-6, 153-154](../scripts/sugar_rl/process_refiner_rollout.py#L153-L154)、[process_tracker_rollout.py:4-6, 114](../scripts/sugar_rl/process_tracker_rollout.py#L114)
   - 说明：两脚本均在第 4、6 行重复 `import numpy as np`，且读取上千个 `.npz` 文件时未使用 `with np.load(npz_path, allow_pickle=True) as data:` 上下文管理器，底层 `ZipFile` 句柄依赖 GC 释放。
3. **18 个任务配置中的 `RobotPlayEnvCfg` / `RobotRolloutPlayEnvCfg` 省略 `@configclass`**
   - 位置：全部 18 个 `source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/*/*_env_cfg.py`（如 [carry_box_inference_env_cfg.py:89-93](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/carry_box_inference_env_cfg.py#L89-L93)、[carry_box_refiner_env_cfg.py:146-161](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_refiner/carry_box_refiner_env_cfg.py#L146-L161)、[carry_box_tracker_env_cfg.py:145-165](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/carry_box_tracker_env_cfg.py#L145-L165)）
   - 说明：目前两子类仅覆写 `__post_init__`、未声明新字段，因此能继承父类 `@configclass` 正常工作；若后续在子类上新增字段会导致 dataclass 字段元数据与 Hydra 覆写异常，建议补齐 `@configclass`。
4. **`JsonLogger.start()` 在 Windows CRLF 文本模式下的边界行为**
   - 位置：[json_logger.py:19-55](../source/sugar_il/sugar_il/common/json_logger.py#L19-L55)
   - 说明：本机实测在 Unix LF（`\n`）下多行、单行及截断残行恢复均完全正确；但在 Windows `\r\n` 文本模式下因任意字节偏移 `seek()` 会导致重开时 `last_log=None`（不丢行，且 `train_generator_workspace.py` 当前不调用 `get_last_log()`，训练环境亦为 Linux）。
5. **历史排查文档状态同步**
   - 位置：[ROUND4_BUG_AUDIT_REPORT.md](./ROUND4_BUG_AUDIT_REPORT.md)
   - 说明：四轮报告仍保留作为四轮修复前的阶段性快照，其 `R4-01` ~ `R4-08` 与配置清理落地状态已汇总于本报告第 2 节，后续排查以本五轮报告为最新基线。

---

## 6. 推荐修复优先级

1. **P1（CLI 正确性与多卡 DDP 健壮性）**：
   - **R5-01**：在 `cli_args.update_rsl_rl_cfg()` 中应用 `--experiment_name` 并避免 `--resume` 默认值覆写 Hydra 配置。
   - **R5-02**：在 `TrainGeneratorWorkspace` 中将主进程 `val_sampling_batch` 采样与 DDP 包装的 `val_dataloader` 解耦。
2. **P2（边界防御与工程清理）**：
   - **R5-03** ~ **R5-05**，以及第 5 节中的 `pyproject.toml` 依赖清理、`with np.load(...)` 与 `@configclass` 补齐。

---

## 7. 核验边界声明

- **已在本机证实**：
  - 全仓库 72 个 `.py` 文件通过 Python 3.10 `compileall` 编译检查（0 语法错误）；
  - 全仓 AST 静态检查确认：全部 6 任务 × 3 阶段配置与自定义 MDP 函数签名参数完全匹配；四轮报告 `R4-01` ~ `R4-08` 及 Tracker `debug_vis=False` 均已在当前源码落地；
  - 纯 Python 实测已确定性复现 **R5-01**（`--experiment_name='custom_exp'` 被忽略、`cfg.resume=True` 被覆写为 `False`），并验证了四元数乘法/旋转/6D 列表示一致性（最大数值误差 `< 3e-15`）、`TopKCheckpointManager`（NaN 保护与路径冲突）以及 `JsonLogger`（LF vs CRLF）行为。
- **未在本机实测**：
  - 当前机器未安装 IsaacLab、PyTorch、RSL-RL、Accelerate、NumPy 与 GPU 仿真环境，因此 **R5-02**（`accelerate launch` 多卡 DDP + `val_dataloader.shuffle=True` 死锁复现）及完整仿真训练/推理回归需在具备完整 IsaacLab + GPU 环境的机器上实测验证。
