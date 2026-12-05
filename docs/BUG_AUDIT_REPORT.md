# SUGAR 项目 Bug 全面排查报告

> **排查日期**：2026-12-04  
> **排查范围**：全仓库代码、脚本与配置（`train.sh`、`inference.sh`、`scripts/`、`source/sugar_il/`、`source/sugar_rl/`）  
> **基线说明**：已排除 [docs/GENERATOR_NOISE_MATCHING_BUG.md](./GENERATOR_NOISE_MATCHING_BUG.md) 中已诊断并修复的 Generator 匈牙利噪声匹配 bug。  
> **方法与边界**：基于全量源码通读、端到端数据/张量流对照、AST 静态检查及最小纯 Python 复现；当前检查环境未安装 IsaacLab/PyTorch，未进行仿真端到端训练回归（详见第 5 节）。

---

## 1. 端到端流水线缺陷分布

```mermaid
flowchart LR
    R["Refiner 训练<br/>(train_refiner)"] --> RR["Refiner Rollout<br/>& process_refiner_rollout"]
    RR --> T["Tracker 训练<br/>(BCPPO)"]
    T --> TR["Tracker Rollout<br/>& process_tracker_rollout"]
    TR --> G["Generator 训练<br/>(sugar_il)"]
    G --> INF["联合推理<br/>(Inference)"]

    RR -.- B6["BUG-06: SystemExit(str) 退出码=1<br/>BUG-11: 尾窗口漏检 / 空输入静默"]
    T -.- B2["BUG-02: BCPPO Stage2 LR飙升 /<br/>resume 归零 / assert False<br/>BUG-04: teacher_motion 越界与重排序"]
    TR -.- B7["BUG-07: end-padding 晚于<br/>last_action 构造"]
    G -.- B8["BUG-08: use_ema / resume /<br/>start_ckpt_path / 竞态删除"]
    INF -.- B1["BUG-01: 步0全零指令 /<br/>reset全零last_action / 80ms错位<br/>BUG-03: PyTorch>=2.6 weights_only<br/>BUG-05: 超长后零四元数 NaN"]
```

---

## 2. 问题总览表

| 编号 | 级别 | 所属模块 | 精确位置 | 摘要 | 影响阶段 |
|---|---|---|---|---|---|
| **BUG-01a** | 高 | `sugar_rl` | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1276-1283, 1485`<br>`scripts/sugar_rl/play.py:227-239` | 首次 `env.reset()` 后未触发 Generator，第 0 步向 Tracker 发送全零 36 维指令 | 联合推理 |
| **BUG-01b** | 高 | `sugar_rl` / `sugar_il` | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1280`<br>`scripts/sugar_rl/process_tracker_rollout.py:139, 150-154`<br>`source/sugar_il/sugar_il/config/train_generator_workspace.yaml:21` | 每次 reset 将 `last_command` 置全零，而训练时 `last_action[0] = action[0]`，造成首次扩散采样输入严重 OOD | 联合推理 |
| **BUG-01c** | 高 | `sugar_rl` | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1299, 1485, 1494`<br>`scripts/sugar_rl/process_tracker_rollout.py:117, 138-139`<br>`scripts/sugar_rl/play.py:227-229` | 重规划步 `last_action` 滞后 1 步（20 ms）而非训练时的 5 步（100 ms），且 `@property generated_command` 带状态写入副作用 | 联合推理 |
| **BUG-02a** | 高 | `sugar_rl` | `source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:63-66, 152-186, 243-248` | BCPPO Stage 2 尚未启用 PPO `surrogate_loss` 即开启 `adaptive` KL 调度，导致学习率飙升至上限 `1e-2`（10×） | Tracker 训练 |
| **BUG-02b** | 高 | `sugar_rl` | `source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:18, 237-260, 370` | `BCPPO.update_step` 未持久化，`--resume` 续训退回 Stage 1 纯 BC 覆盖已收敛 RL 策略 | Tracker 续训 |
| **BUG-02c** | 高 | `sugar_rl` | `source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:57-60, 207-229`<br>`source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/__init__.py:1-143`<br>`train.sh:50-58` | `teacher_ckpt=None` 在 `__init__` 直接 `assert False`，阻断单独 `play.py` 评估 Tracker；且 `update_step >= 2000` 仍冗余执行 teacher 前向 | Tracker 推理 / 训练 |
| **BUG-03** | 高 | `sugar_il` / `sugar_rl` | `source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py:72`<br>`source/sugar_il/sugar_il/workspace/base_workspace.py:109, 121, 146`<br>`source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:22` | `torch.load` 未传 `weights_only=False`，在 PyTorch >= 2.6（含 README 推荐的 `torch==2.8.0`）上加载含 OmegaConf/dill 的 checkpoint 必崩 | 推理 / 续训 / Tracker 训练 |
| **BUG-04** | 高 | `sugar_rl` | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:60-64, 121-126, 188-234, 1452-1469, 1500-1504`<br>`source/sugar_rl/sugar_rl/tasks/locomanip/mdp/observations.py:248-638` | `teacher_motion` 索引仅按 `self.motion` 长度截断导致 OOB 或零四元数 `NaN` 崩；`MotionLoader` 对有序 `motion_names` 二次 `sorted()` 破坏对齐；`obj`/`contact` 短于 `robot` 时崩溃 | Tracker 训练 |
| **BUG-05** | 高 | `sugar_rl` | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:84-94, 981-1007, 1384-1395`<br>`source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/base_inference_env_cfg.py:153, 345-352` | 推理模式超过原始轨迹帧数后读取零四元数 `[0,0,0,0]`，`body_quat_relative_w` / `body_pos_relative_w` 与误差 metrics 全部变 `NaN` | 联合推理 |
| **BUG-06** | 中 | `sugar_rl` / 脚本 | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:878-879, 925-930`<br>`train.sh:1-80` | Rollout 正常完成 `raise SystemExit(msg)` 返回退出码 `1` 并跳过 `close()`；`train.sh` 缺 `set -e`；step 0 确定性失败会死循环 | 全自动训练流水线 |
| **BUG-07** | 中 | `scripts` | `scripts/sugar_rl/process_tracker_rollout.py:138-162` | 末尾 7 帧 padding 在 `last_action` 构造之后执行，导致末尾 `last_action` 错填 `action[-2]` 且 `action[-1]` 从未进入 `normalizer['last_action']` | Generator 数据处理 |
| **BUG-08** | 中 | `sugar_il` | `source/sugar_il/sugar_il/workspace/train_generator_workspace.py:57-65, 146-150, 231-241, 270, 353-376`<br>`source/sugar_il/sugar_il/workspace/base_workspace.py:46, 93-98`<br>`source/sugar_il/sugar_il/common/checkpoint_util.py:57-58` | `use_ema=True` 缺 `cfg.ema` 必崩；`resume=True` 未实现；`start_ckpt_path` 早于 `optimizer` 创建且覆盖 `_output_dir`；`max_train_steps` 下 `global_step` 双增；异步保存与 Top-K 删除存在竞态 | Generator 训练 |
| **BUG-09** | 低 | `sugar_rl` | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:363-366` | `generator_call_interval=None` 回退公式混用 10 Hz 与 50 Hz 单位，且缺边界校验 | 联合推理（自定义配置） |
| **BUG-10** | 低 | `sugar_il` | `source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py:178-206` | `rot6drow_to_quaternion()` 仅支持 `trace > 0` 单分支，旋转角接近 180° 时奇异失效 | 潜在 helper（当前未调用） |
| **BUG-11** | 低 | `scripts` | `scripts/sugar_rl/process_refiner_rollout.py:117, 224-250` | `find_first_stable_frame` 漏检最后 1 个合法窗口；输入为空目录时静默退出不报错 | Refiner 数据处理 |
| **BUG-12** | 低 | 打包配置 | `source/sugar_il/setup.py:6`<br>`source/sugar_rl/setup.py:11` | `packages` 未用 `find_packages()`（非 editable 安装丢子包），且 `install_requires=[]` 与 `pyproject.toml` 冲突 | 安装 / 打包 |
| **BUG-13** | 低 | 杂项 | `base_inference_env_cfg.py:219-222`<br>`scripts/sugar_rl/train.py:51-57, 208-218`<br>`commands.py:1423-1432` | 重复 `@configclass` 装饰器；`--distill_experiment` 自动推导分支为死代码；`debug_vis` 重开未恢复物体可视化 | 代码质量 / 调试 |

---

## 3. 详细技术分析

### 第一部分：高优先级 Bug

---

#### BUG-01：Generator 推理初始化与 `last_action` 训练/推理不一致

- **涉及文件**：
  - `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1276-1305, 1475-1498`
  - `scripts/sugar_rl/play.py:227-239`
  - `scripts/sugar_rl/process_tracker_rollout.py:117, 138-162`
  - `source/sugar_il/sugar_il/config/train_generator_workspace.yaml:21`
  - `source/sugar_il/sugar_il/model/encoder/generator_state_encoder.py:118-121`

- **原始代码**：

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1276-1305
        # ========== Generator reset logic ==========
        # Fill the entire observation buffer with the current observation during reset
        # Because time_steps=0 after reset and 0 % call_interval == 0, the generator will be triggered automatically
        if self.generator is not None and len(env_ids) > 0:
            self.last_command[env_ids_tensor] = 0.0
            self.generated_command_buffer['action'][env_ids_tensor] = 0.0
            self._fill_generator_obs_buffer(env_ids_tensor)

    def _update_command(self):
        # Generator logic
        if self.generator is not None:
            # 1. Update the observation buffer
            self._update_generator_obs_buffer()
            
            # 2. Call the generator
            # Condition: for each env, time_steps % call_interval == 0
            env_ids = (self.time_steps % self.generator_call_interval == 0).nonzero(as_tuple=False).squeeze(-1)
            self._call_generator(env_ids)
        ...
        self.time_steps += 1
```

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1475-1497
    @property
    def generated_command(self) -> Optional[dict]:
        if self.generator is None:
            return None
        future_frames = 1
        idx = (self.time_steps - 1) % self.generator_call_interval  # (num_envs,) long tensor
        e = torch.arange(self.num_envs, device=self.device).unsqueeze(1)
        t = idx.unsqueeze(1) + torch.arange(future_frames, device=self.device)
        buf = self.generated_command_buffer
        self.last_command = buf['action'][e, t]
        return {'action': buf['action'][e, t]}
```

- **根因分析**：
  1. **BUG-01a（初始 reset 后步 0 全零命令）**：IsaacLab 的 `ManagerBasedRLEnv.reset()` 会调用 `_reset_idx()` → `command_manager.reset()` → `_resample_command()`，但**不会调用 `command_manager.compute()`（即 `_update_command()`）**。因此 `play.py:227` 在 `env.reset()` 后首次调用 `env.get_observations()` 时：
     - `self.time_steps` 仍为 `0`；
     - `generated_command` 算得 `idx = (0 - 1) % 20 = 19`；
     - `generated_command_buffer['action'][:, 19]` 全为 `0.0`，Tracker 在第 0 步收到全零 36 维指令并执行一次错误的物理步进。
     - 而后续因 `eval_timeout` 在 `env.step()` 内部触发 `_reset_idx()` 时，紧接着同一 `step()` 就会执行 `command_manager.compute()`，从而立刻调用 `_call_generator()` 并把 `time_steps` 增至 `1`，首次与后续 reset 行为不一致。
  2. **BUG-01b（每次 reset 首次生成 `last_action` 为全零导致严重 OOD）**：默认训练配置 `use_last_action: True`，此时 `GeneratorStateObsEncoder`（L118–121）只编码 `obs_dict['last_action']`，不再输入 `joint_pos` / `project_gravity`。
     - 训练数据（`process_tracker_rollout.py:139, 150-154`）中：`last_action[0] = action[0]`，即轨迹第 0 帧的真实参考关节角/速度/接触标签（如 G1 站姿 `knee ≈ +0.67`、`hip_pitch ≈ -0.31`、`elbow ≈ +0.60`）。
     - 推理时（`commands.py:1280`）：每次 reset 强制 `self.last_command = 0.0`。经过 `LinearNormalizer`（`mode='limits'`）归一化后，训练范围不含 `0` 的关节维度会被映射到 `[-1, 1]` 之外，首窗扩散采样在 OOD 条件下运行。
  3. **BUG-01c（80 ms 滞后错位 + `@property` 副作用）**：
     - 训练数据以 `stride = 5`（10 Hz）下采样，`last_action[k]` 对应 `action_50hz[5k - 5]`（**5 个控制步 / 100 ms 前**）；
     - 推理时在 `time_steps == 20` 触发重规划前，`generated_command` 在第 19 步将 `self.last_command` 覆写为 `buf['action'][e, 19]`，即 **1 个控制步 / 20 ms 前**的插值帧，与训练存在 4 步（80 ms）系统性偏差；
     - 同时在 `@property generated_command` 中修改 `self.last_command` 带有隐蔽副作用（如 `play.py:227-229` 在 `rsl-rl-lib 2.3.x` 下调用了两次 `env.get_observations()`）。

- **修复方案**：
  - 在 `_resample_command()` 中用当前初始参考命令 `[joint_pos[t=0], root_lin_vel_b[t=0], root_ang_vel_b[t=0], contact_label[t=0]]`（若部署无参考轨迹则用 `[robot_joint_pos, zeros(3), zeros(3), zeros(1)]`）初始化 `self.last_command[env_ids]`，再调用 `_fill_generator_obs_buffer()`。
  - 在初始 reset 后（或在 `_resample_command` 尾部）确保第 0 步已有有效生成命令，避免步 0 输出全零指令；明确区分“刚 reset 尚未步进”与“已步进”，防止 `_reset_idx` + `command_manager.compute()` 在同一步重复触发两次扩散采样。
  - 去掉 `@property generated_command` 中对 `self.last_command` 的写操作，改为在 `_update_command()` 中按固定步距更新 `last_command`（与 10 Hz `stride=5` 对齐）。

- **验证方式**：
  - 单元测试模拟 `reset()` → `get_observations()` → 连续 `step()` 25 步：断言第 0 步 `generated_command` 非零、`t=0` 传给 `Generator.predict` 的 `last_action` 落在 `normalizer['last_action']` 的 `[-1, 1]` 内，且 `t=20` 重规划时的 `last_action` 等于 `t=15` 的动作。

---

#### BUG-02：`BCPPO` 算法与流程缺陷（Stage 2 LR 飙升 / 续训状态丢失 / 推理崩溃）

- **涉及文件**：
  - `source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:12-67, 151-187, 207-261, 370`
  - `source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/__init__.py:1-143`
  - `train.sh:50-58`

- **原始代码**：

```python
# source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:57-66
        else:
            self.teacher_model = None
            print("[Warning] No teacher_ckpt provided")
            assert False

    def update(self):  # noqa: C901
        if self.update_step >= self.bc_only_steps:
            self.schedule = "adaptive"
        else:
            self.schedule = "fixed"
```

```python
# source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:173-176 & 243-260
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
...
            elif self.update_step < self.critic_warmup_steps:
                alpha = min((self.update_step - self.bc_only_steps) / (self.critic_warmup_steps - self.bc_only_steps), 1.0)
                loss = (
                    self.distill_loss_coef * distill_loss 
                    + alpha * self.value_loss_coef * value_loss
                    )
```

- **根因分析**：
  1. **BUG-02a（Stage 2 LR 失控飙升至 `1e-2`）**：Stage 2（`500 <= update_step < 1000`）仅优化 `distill_loss + alpha * value_loss`，没有 PPO `surrogate_loss`。但 L63 在 `update_step >= 500` 就启用了 `adaptive` KL 调度。经过 500 步纯 BC 后策略已逼近 teacher，minibatch 间 actor 的 `kl_mean` 极小（`< 0.005`），每个 minibatch 持续执行 `lr *= 1.5`，只需约 6 个 minibatch（不到 1 个 iteration）就会把 LR 从 `1e-3` 推到上限 `1e-2`（10 倍），用 10× LR 冲击 Stage 2 critic warmup 和 Stage 3 初期的 PPO 更新。
  2. **BUG-02b（`update_step` 未持久化，`--resume` 退回 Stage 1）**：`self.update_step = 0` 未存入 checkpoint，也未从 `OnPolicyRunner.current_learning_iteration` 恢复。若在迭代 15000 处 `--resume` 续训 Tracker，`update_step` 重置为 `0`，会强行执行 500 步纯 BC + 500 步 Stage 2 + 1000 步 Stage 3，用 Refiner 行为覆盖掉已经过万步 RL 优化的 Tracker。
  3. **BUG-02c（`teacher_ckpt=None` 直接 `assert False` + 冗余计算）**：
     - 所有 `*-Tracker` / `*-Tracker-Rollout` 任务均注册 `BCPPORunnerCfg`，`play.py:190` 创建 `OnPolicyRunner` 时会实例化 `BCPPO`。未提供 `--teacher_ckpt` 时直接在 L60 `assert False` 崩溃（导致 `train.sh:57` 连纯推理的 Tracker-Rollout 都必须额外加载 `refiner.pt` 和 `teacher_motion_folder`）。
     - 附注：在 `update_step >= 2000` 后，`max(1.0 - alpha, 0.0) == 0.0`，但 L207–229 仍对余下 28,000 次迭代的每个 minibatch 执行 teacher 前向并构建 `distill_loss` 计算图，浪费算力和显存。

- **修复方案**：
  - 将 L63 改为 `if self.update_step >= self.critic_warmup_steps:`，确保进入 Stage 3 开启 `surrogate_loss` 后再启用 `adaptive` KL 调度。
  - 在 `update()` 中将 `self.teacher_model is None` 的校验延迟到实际需要计算 `distill_loss`（即 `distill_weight > 0`）时，并抛明确 `ValueError`；当 `self.update_step >= self.full_ppo_warmup_steps` 时跳过 teacher 前向与 `distill_loss` 计算。
  - 在 `train.py` 恢复 checkpoint 后同步 `runner.alg.update_step = runner.current_learning_iteration`（或将 `update_step` 存为 `nn.Module` buffer 随 `model_state_dict` 自动持久化）。

- **验证方式**：
  - 构造 mock `BCPPO` 测试：① `teacher_ckpt=None` 可成功初始化用于 `get_inference_policy()`；② `update_step=500..999` 期间 `schedule == "fixed"` 且 LR 保持 `1e-3`；③ `update_step >= 2000` 时不调用 `teacher_model`；④ 模拟 resume 后 `update_step` 与 `iter` 一致。

---

#### BUG-03：PyTorch >= 2.6（含 `README.md` 推荐的 `torch==2.8.0`）加载 checkpoint 必崩

- **涉及文件**：
  - `source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py:72`
  - `source/sugar_il/sugar_il/workspace/base_workspace.py:109, 121, 146`
  - `source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:22`
  - 对照已适配处：`scripts/sugar_rl/train.py:248`（已写 `weights_only=False`）

- **原始代码**：

```python
# source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py:71-72
with open(checkpoint_path, 'rb') as f:
    payload = torch.load(f, pickle_module=dill, map_location='cpu')

# source/sugar_il/sugar_il/workspace/base_workspace.py:108-109, 120-121, 145-146
payload = torch.load(f, pickle_module=dill, **kwargs)
payload = torch.load(f, pickle_module=dill)
return torch.load(f, pickle_module=dill)

# source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:22
checkpoint = torch.load(teacher_ckpt, map_location=self.device)
```

- **根因分析**：PyTorch >= 2.6（包含 [README.md:78](../README.md) 明确建议 5090 安装的 `torch==2.8.0`）将 `torch.load(..., weights_only=...)` 的默认值由 `False` 改为 `True`。Generator checkpoint 的 `payload` 包含 `OmegaConf` `DictConfig`（`payload['cfg']`）与 `dill` 序列化的 Python 对象，`weights_only=True` 会直接抛出 `_pickle.UnpicklingError: Weights only load failed`。`rsl_rl_bcppo.py:22` 一旦 checkpoint 的 `infos` 中包含非白名单对象同样会失败。

- **修复方案**：在上述 5 处 `torch.load` 调用中统一显式传入 `weights_only=False`（`base_workspace.py:109` 使用 `kwargs.setdefault('weights_only', False)`）。

- **验证方式**：在 PyTorch >= 2.6 环境下对含 `OmegaConf.create(...)` 的模拟 `.ckpt` 执行 `GeneratorWrapper.load()` 与 `BaseWorkspace.load_checkpoint()`，确认无 `UnpicklingError`。

---

#### BUG-04：`teacher_motion` 索引未按自身长度截断 & `MotionLoader` 二次排序破坏对齐

- **涉及文件**：
  - `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:60-64, 84, 91, 121-126, 188-234, 1452-1469, 1500-1504`
  - `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/observations.py:248-253, 324-329, 400-405, 478-483, 550-554, 616-620`
  - `source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py:212-213`

- **原始代码**：

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:60-63
if motion_names is not None:
    motion_list = sorted([Path(motion_folder) / name for name in motion_names])
else:
    motion_list = sorted(list(Path(motion_folder).glob("data_*")))
```

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:232
assert not ((self.teacher_motion.time_step_total_permotion - self.motion.time_step_total_permotion).abs() > 2.0).any(), print('teacher motion is not aligned with student motion!!!!!!!!!')
```

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1460-1468
motion_lengths = self.motion.time_step_total_permotion[self.motion_id]  # (num_envs,)
future_offsets = torch.arange(num_future_frames, device=self.device)
future_timesteps = self.time_steps.unsqueeze(-1) + future_offsets.unsqueeze(0)
future_timesteps = future_timesteps.clamp(min=0).clamp_max(motion_lengths.unsqueeze(-1) - 1)
```

- **根因分析**：
  1. **越界与零四元数 `NaN` 崩溃**：L232 允许 `abs(teacher_len - student_len) <= 2`。但 `get_future_index()` 只按 `self.motion.time_step_total_permotion - 1` 截断，全部 7 个 `teacher_*_future` 观测函数直接拿它索引 `self.teacher_motion`。当某条轨迹 `len(teacher_motion) < len(motion)` 时：
     - 若它恰好是 `teacher_motion` 中最长轨迹，会直接触发 CUDA 越界；
     - 若不是最长轨迹，则会读到 `MotionLoader` 补零区域的全零四元数 `[0, 0, 0, 0]`（L84, L91）→ `subtract_frame_transforms` / `matrix_from_quat` 除零产生 `NaN` → `rsl_rl_bcppo.py:213` 触发无信息的 `assert False` 崩溃。
  2. **二次 `sorted()` 破坏对齐**：`MotionCommand.__init__`（L201–211）刻意构造按索引一一对应的 `motion_file_names` 与 `teacher_motion_names`，但 `MotionLoader.__init__`（L61）对 `motion_names` 再次执行字典序 `sorted(...)`。只要 `teacher_motion_folder` 命名与 `data_{mid:03d}_{env:03d}_t{t}` 字典序不同（如 `data_0`..`data_10` 未补零或 4 位补零 `data_0000`），两者排序结果不同，轻则在 L232 报 `AssertionError: None`（因用了 `print(...)` 作 assert 消息），重则在长度恰好差 `<= 2` 时**静默拿错误轨迹的 teacher 蒸馏**。
  3. **长度对齐不完整**：`MotionLoader.__init__`（L121–126）仅按机器人帧数 `t` 做 `[:t]` 切片；若 `object_data` 或 `contact_label` 比机器人短，会直接报张量形状不匹配错误。

- **修复方案**：
  - `MotionLoader.__init__` 在 `motion_names is not None` 时保持调用方顺序，不再调用 `sorted()`；`t = min(len(robot), len(obj), len(contact))`；四元数缓冲区（`_body_quat_w`、`obj_quat`）的无效帧填充单位四元数 `[1, 0, 0, 0]` 而非全零（或复制末帧）。
  - 为 `get_future_index()` 增加 `use_teacher: bool = False` 参数（或提供 `get_teacher_future_index()`），用 `self.teacher_motion.time_step_total_permotion - 1` 截断；L232 将 `print(...)` 改为字符串错误消息。

- **验证方式**：构造 `data_0`..`data_10` 与 `data_000_000_t0`..`data_010_000_t0` 且某条 teacher 短 1 帧的测试目录，验证加载对齐、无 OOB、无 `NaN`。

---

#### BUG-05：推理模式（`eval_mode=True`）超过原始轨迹长度后持续产生 `NaN`

- **涉及文件**：
  - `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:84-94, 981-1007, 1384-1395`
  - `source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/base_inference_env_cfg.py:153, 345-352`

- **原始代码**：

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1384-1395
        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        ...
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)
```

- **根因分析**：推理环境（`base_inference_env_cfg.py:345-352`）仅配置 `eval_timeout`（默认 `eval_max_time = 1501`），没有 `trajectory_complete`。`MotionLoader` 用零填充至 `eval_max_time + 5`，超出原始轨迹真实帧数后 `self.anchor_quat_w` 和 `self.obj_ref_quat_w` 为 `[0, 0, 0, 0]`。每步 `_update_command()` 计算 `yaw_quat([0,0,0,0])` 会除零产生 `NaN`，继而污染 `body_quat_relative_w`、`body_pos_relative_w` 及 `_update_metrics()` 中的 `error_anchor_rot` / `error_body_pos` / `error_body_rot` / `error_obj_rot`。

- **修复方案**：在 `MotionLoader.__init__` 中将超过 `t` 的帧用该轨迹末帧 `t - 1` 填充（或至少将四元数填充为 `[1, 0, 0, 0]`），并在 `MotionCommand` 读取参考帧属性时对 `self.time_steps` 按 `time_step_total_permotion[self.motion_id] - 1` 做 `clamp_max`。

- **验证方式**：推理运行超过原始轨迹长度（如 `time_steps > 400`），断言 `body_quat_relative_w`、`body_pos_relative_w` 与所有 `command.metrics` 中均无 `NaN`。

---

### 第二部分：中优先级 Bug

---

#### BUG-06：Rollout 正常完成退出码为 `1`、`train.sh` 缺 `set -e` 及 Step 0 失败死循环

- **涉及文件**：
  - `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:878-879, 925-930`
  - `train.sh:1-80`

- **原始代码**：

```python
# source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:925-930
        if self.rollout_completed.all():
            total_saved = self.rollout_save_count.sum().item()
            msg = f"\n[Rollout] ====== All {self.num_envs} envs completed, total {total_saved} trajectories saved to {self.rollout_base_dir} ======"
            print(msg)
            # Raise SystemExit so the program exits cleanly at this point
            raise SystemExit(msg)
```

- **根因分析**：
  1. Python 中 `raise SystemExit(非整数且非 None 的字符串)` 会把字符串再次打印到 stderr 并以 **退出码 `1`** 终止进程（已实测验证 `EXIT_CODE=1`），且绕过了 `play.py:252, 259` 的 `env.close()` 和 `simulation_app.close()`。
  2. `train.sh` 未设置 `set -euo pipefail`：目前既掩盖了 rollout 每次返回 `1` 的问题，也会在前面任意训练阶段失败时盲目继续执行后续 `cp` 和下一阶段。
  3. `_record_rollout_termination`（L878）在 `len(self.rollout_trajectories['anchor_pos_w'][env_id]) == 0` 时直接 `continue` 而不推进 `rollout_start_timesteps`：如果某条轨迹在第 0 步确定性触发早停，该 env 将无限重试，导致 `rollout_completed.all()` 永不为真、rollout 挂死。

- **修复方案**：
  - 在 `MotionCommand` 上暴露 `rollout_finished` 标志，`play.py` 主循环检测该标志后正常 `break`（走完 `env.close()` 与 `simulation_app.close()` 并返回退出码 `0`）；或至少改为 `raise SystemExit(0)`。
  - 给 `train.sh` 加上 `set -euo pipefail` 和参数校验。
  - 为 step-0 连续失败增加最大重试次数上限，超限后推进 `rollout_start_timesteps`。

- **验证方式**：运行 rollout 至完成，检查 `$? == 0` 且 stdout/stderr 无重复打印；在 `train.sh` 首步模拟失败，确认脚本立即中止。

---

#### BUG-07：`process_tracker_rollout.py` 末尾 padding 晚于 `last_action` 构造

- **涉及文件**：
  - `scripts/sugar_rl/process_tracker_rollout.py:138-162`
  - `source/sugar_il/sugar_il/dataset/generator_dataset.py:229`

- **原始代码**：

```python
# scripts/sugar_rl/process_tracker_rollout.py:138-161
        'action': action_full[::stride], 
        'last_action': np.concatenate([action_full[::stride][0:1], action_full[::stride][:-1]], axis=0), # t,36
    }
    ...
    if rollout_end >= original_max_timestep - 1:
        for key in episode_data.keys():
            last_frame = episode_data[key][-1:]
            padding = np.repeat(last_frame, 7, axis=0)
            episode_data[key] = np.concatenate([episode_data[key], padding], axis=0)
```

- **根因分析**：`last_action` 在 padding 之前构造，其末元素是 `a_{N-2}` 而非 `a_{N-1}`。随后末尾重复最后 1 帧 7 次时，`action` 末尾变为 `[..., a_{N-1}, a_{N-1}×7]`，但 `last_action` 末尾变为 `[..., a_{N-2}, a_{N-2}×7]`。
  - 在当前默认 `n_obs_steps=1, n_action_steps=8, pad_after=0` 下，`SequenceSampler` 最大起点为 `N-1`，观测切片暂不直接读到 `N..N+6`，但 `get_normalizer()` 会全量读取 `rb['last_action']`，导致**轨迹最终姿态 `a_{N-1}` 从未进入 `normalizer['last_action']` 的统计范围**；一旦调整 `n_action_steps < 8` 或 `pad_after > 0`，训练样本还会直接把 `a_{N-2}` 错配给已到达终点的帧。

- **修复方案**：先对观测与 `action` 完成 start/end padding，最后再根据 padding 后的 `episode_data['action']` 统一构造：
  ```python
  episode_data['last_action'] = np.concatenate(
      [episode_data['action'][0:1], episode_data['action'][:-1]], axis=0
  )
  ```

- **验证方式**：对模拟 rollout `.npz` 运行 `process_data_to_dict()`，断言对所有 `t >= 1` 满足 `np.array_equal(last_action[t], action[t - 1])`，且 `last_action[-1] == action[-1]`。

---

#### BUG-08：`sugar_il` 训练框架中的多个配置/恢复开关坏掉

- **涉及文件**：
  - `source/sugar_il/sugar_il/workspace/train_generator_workspace.py:57-65, 103, 146-150, 231-241, 270, 353-376`
  - `source/sugar_il/sugar_il/workspace/base_workspace.py:46, 93-98`
  - `source/sugar_il/sugar_il/common/checkpoint_util.py:57-58`
  - `source/sugar_il/sugar_il/config/train_generator_workspace.yaml:86, 94`

- **问题详情**：
  1. **`use_ema=True` 必崩 + 验证未使用 EMA**：L148 调用 `hydra.utils.instantiate(cfg.ema, model=self.ema_model)`，但 `train_generator_workspace.yaml` 中缺少 `ema` 配置段，开启即抛 `ConfigAttributeError`；且 L270 计算验证 loss 时调用了 `self.model(batch, training=False)`，而非 L252 已切换好的 `policy`（`self.ema_model`）。
  2. **`training.resume=True` 未实现**：`__init__` 仅在 `resume=False` 时将 `optimizer` 加入 `exclude_keys`，但 `run()` 中没有任何加载 `latest.ckpt` 恢复训练的逻辑。
  3. **`policy.start_ckpt_path` 加载缺陷**：
     - 在 `__init__`（L62）调用 `self.load_checkpoint()`，但 `self.optimizer` 直到 `run()`（L103）才创建；若源 checkpoint 保存了 `optimizer`，`BaseWorkspace.load_payload`（L95）会抛 `KeyError: 'optimizer'`；若 `use_ema` 配置与源 checkpoint 不同则抛 `AttributeError: 'NoneType'`。
     - `BaseWorkspace.save_checkpoint`（L46）无条件把 `'_output_dir'` 写入 `payload['pickles']`，`load_payload`（L96–98）会将其覆写回 `self._output_dir`，可能将新训练的日志和 checkpoint 写进旧实验目录。
  4. **`max_train_steps` / `debug=True` 下 `global_step` 双重自增**：当 L239 提前 `break` 时 `is_last_batch`（L231）为 `False`，L237 已经执行 `self.global_step += 1`，退出循环后 L376 又再执行一次 `self.global_step += 1`。
  5. **异步保存与 Top-K 删除存在竞态**：L353 调用 `topk_manager.get_ckpt_path(metric_dict)` 会立即 `os.remove(delete_path)`（`checkpoint_util.py:58`），早于 L356 `save_checkpoint()` 内的 `wait_for_saving_thread()`；如果上一 epoch 的写盘线程仍在写该文件，会发生竞态（Windows 下直接报 `PermissionError`）。

- **修复方案**：
  - 在 `train_generator_workspace.yaml` 补齐 `ema` 默认配置段，验证阶段改为按 `use_ema` 评估 `policy`。
  - 实现 `cfg.training.resume` 逻辑（在创建 `optimizer` 与 `ema` 后加载 `latest.ckpt`）；`start_ckpt_path` 加载时默认 `exclude_keys=('optimizer',)`、`include_keys=()`（不覆盖 `_output_dir` / `epoch` / `global_step`），并跳过缺失或为 `None` 的状态字典键。
  - 修复 `is_last_batch` 判断为 `batch_idx == len(train_dataloader) - 1 or (cfg.training.max_train_steps is not None and batch_idx >= cfg.training.max_train_steps - 1)`。
  - 在调用 `topk_manager.get_ckpt_path()` 之前先调用 `self.wait_for_saving_thread()`。

---

### 第三部分：低优先级与潜在问题

---

#### BUG-09：`generator_call_interval=None` 单位混用与越界风险
- **位置**：`source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:363-366`
- **说明**：`self.generator_call_interval = n_action_steps - future_frames + 1` 将 10 Hz 的 `n_action_steps`（8）直接减去 50 Hz 的 `future_frames`（8）得到 50 Hz 间隔 `1`；且未校验 `1 <= generator_call_interval <= (n_action_steps - 1) * DOWNSAMPLE_RATE + 1`（默认上限 36），配置不当会在 L1485/L1496 触发除零或缓冲区越界。
- **建议**：回退值按 50 Hz 计算（如 `((n_action_steps - 1) * DOWNSAMPLE_RATE + 1) // 2`）并加 `ValueError` 范围校验。

#### BUG-10：`rot6drow_to_quaternion()` 在 180° 旋转处奇异失效
- **位置**：`source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py:178-206`
- **说明**：仅采用 `qw = torch.sqrt(torch.clamp(trace + 1.0, min=1e-8)) / 2.0` 单分支公式，当旋转角接近 180°（`trace ≈ -1`）时 `qw → 5e-5`，分母 `4 * qw` 剧烈放大数值误差并丢失旋转轴符号（该函数目前未被调用，属于潜在工具缺陷）。
- **建议**：替换为标准 Shepperd 分支法（或直接复用 `isaaclab.utils.math.quat_from_matrix` / `scipy` / `pytorch3d` 实现）。

#### BUG-11：`process_refiner_rollout.py` 尾窗口 off-by-one 与空输入静默退出
- **位置**：`scripts/sugar_rl/process_refiner_rollout.py:117, 224-250`
- **说明**：`for t in range(T - window_size):` 漏检最后一个合法窗口 `t = T - window_size`（应为 `T - window_size + 1`）；另外当 `raw_npz/trajectory_complete` 为空时，脚本不会像 `process_tracker_rollout.py:199` 那样抛出 `RuntimeError`，而是静默输出 `Total: 0` 退出 0，导致后续 Tracker 训练报晦涩的 `ValueError: max() arg is an empty sequence`。

#### BUG-12：`setup.py` 打包配置缺陷
- **位置**：`source/sugar_il/setup.py:6`、`source/sugar_rl/setup.py:11`
- **说明**：两处均写死 `packages=["sugar_il"]` / `packages=["sugar_rl"]`（`sugar_il/setup.py` 甚至已导入 `find_packages` 却未使用），非 editable 安装（`pip install .`）会丢失所有子包；同时 `install_requires=[]` 与各自 `pyproject.toml` 中的 `[project].dependencies` 存在冗余/冲突。建议改用 `find_packages()` 或完全由 `pyproject.toml` 托管构建元数据。

#### BUG-13：轻微代码瑕疵
- **重复装饰器**：`source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/base_inference_env_cfg.py:219-222` 对 `TrackerCfg` 重复写了两次 `@configclass`。
- **死代码分支**：`scripts/sugar_rl/train.py:51-57, 208-218` 给 `--distill_experiment` 设了非空默认字符串，导致 `else:` 中的自动推导分支永远不可达。
- **调试可视化未恢复**：`source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py:1423-1432` 关闭 `debug_vis` 时隐藏了 `current_obj_visualizer` 与 `goal_obj_visualizer`，但重新打开 `debug_vis` 时漏掉了将二者 `set_visibility(True)`。

---

## 4. 推荐修复优先级

1. **P0（优先修复，直接影响训练/推理正确性与运行稳定性）**：
   - `BUG-01`（Generator 推理步 0 全零命令、reset 全零 `last_action` 与 80 ms 滞后）
   - `BUG-02`（BCPPO Stage 2 LR 飙升、`update_step` 续训归零、`teacher_ckpt=None` 崩溃）
   - `BUG-03`（PyTorch >= 2.6 `weights_only=False` 兼容）
   - `BUG-04`（`teacher_motion` 独立长度截断 + `MotionLoader` 去除二次 `sorted()`）
   - `BUG-05`（`eval_mode=True` 超过轨迹长度后零四元数 `NaN`）
2. **P1（保障全流程自动化训练与实验复现）**：
   - `BUG-06`（Rollout 退出码 0 正常退出 + `train.sh` 加 `set -euo pipefail` + step-0 死循环防护）
   - `BUG-07`（`process_tracker_rollout.py` 先 padding 再构造 `last_action`）
   - `BUG-08`（`sugar_il` 的 `use_ema` / `resume` / `start_ckpt_path` / `global_step` / Top-K 线程竞态）
3. **P2（清理潜在缺陷与打包规范）**：
   - `BUG-09` ~ `BUG-13`

---

## 5. 核验边界声明

- **已证实**：
  - 全部 13 组问题均对应仓库中的确切文件、行号与代码逻辑；
  - 全仓库 72 个 `.py` 文件已通过 `py_compile` 与 AST 语法/模式检查；
  - `BUG-06` 的 `raise SystemExit("...")` 返回退出码 `1` 已在本地 Python 3.10 实测复现。
- **未在当前环境实测**：
  - 本机未安装 IsaacLab、PyTorch、RSL-RL 与 GPU 训练环境，因此各高危数值/分布 bug（如 `BUG-01` 的 OOD 首帧生成、`BUG-02a` 的 Stage 2 LR 曲线）的**定量任务成功率影响**需在 GPU 仿真环境中通过同种子 A/B 实验实测确认。
