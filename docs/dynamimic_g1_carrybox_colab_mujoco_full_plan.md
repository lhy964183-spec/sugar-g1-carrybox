# G1 平地搬箱实施方案 · 补齐 DynaMimic、Colab G4 三阶段训练与本地 MuJoCo 验证

审查日期为 2026-12-04。本文是实施设计。已有能力以仓库入口和实测记录为依据，新增脚本、Notebook 和跨引擎验收在下文列为交付项。[原行动方案](dynamimic_g1_carrybox_unimplemented_action_plan.md) · [本机复验记录](dynamimic_g1_carrybox_runbook.md) · [双脚本使用说明草案](carrybox_sync_and_mujoco_scripts_guide.md)

## 1. 系统全链路

本地修改代码后，用 `scripts/git_sync.ps1` 推送至指定 GitHub 私密仓库。上传 `notebooks/colab_g4_sugar_carrybox_train.ipynb` 到 Colab，选择 G4，重建环境。新实验获取分支最新提交，续训恢复原提交及对应输入。训练期间可在 TensorBoard 查看曲线、下载各阶段已生成的最新 Isaac Lab 视频。训练结束后，将带清单的模型、参考、日志与视频包解压到本地。`scripts/mujoco/verify_model.py` 只需一个输入路径，即可在 Windows 上回放参考或验证三阶段策略。

```mermaid
flowchart LR
    Local["本地修改"] --> GH["GitHub 私密仓库"]
    GH --> Cloud["Colab G4 新会话"]
    Assets["带版本和哈希的数据、标定及世界模型"] --> Cloud
    Cloud --> R["Refiner"]
    R -->|合格演示| T["Tracker"]
    T -->|合格演示| G["Generator"]
    R & T & G --> View["TensorBoard 与 Isaac Lab 阶段视频"]
    R & T & G --> Save["持久化断点与可下载验证包"]
    Save --> MJ["本地 MuJoCo 参考回放和策略闭环"]
```

任务验收从自由 G1 和地面静置箱体出发。机器人走到箱体正前方，屈膝、用双掌对称夹持，贴合后抬箱、搬到目标平地、轻放、撤手并保持箱体稳定。“无空隙”按已标定的几何分辨率、掌面覆盖、双侧压力和滑移共同计量。深度穿透、固定箱体或播放预录姿态都不能提供夹持承重证据。下文的六个参考相位、五个物理验收阶段和三个训练阶段各有独立含义。[五阶段评分实现](../source/sugar_rl/sugar_rl/dynamimic/qualification.py)

## 2. 对照原行动方案的代码审计

| 原项 | 当前可复核的结果 | 对后续工作的影响 |
|---|---|---|
| B1–B4，掌面与固定基座标定 | 两个独立来源、两档压力的自由箱体承重通过 4/4，地面连续起放通过 3/4。20 N 抓姿在两个来源均通过，另一回合撤手间隙为 2.85 cm，要求为 3 cm。T2 掌面留出试验 240/240 可评分，冻结参数已有文件。 | 可沿用抓姿和阈值开展自由机器人试验。[承重](../outputs/dynamimic_action/grasp/independent_hold/driven_trials.json) · [起放](../outputs/dynamimic_action/grasp/independent_lift/driven_trials.json) · [T2](../outputs/dynamimic_action/grasp/t2_collider_offsets/report.json) |
| B5 / R1，自由机器人 T4 | 开发轨迹走了 72 个控制步。两个预登记父轨迹各走 54 步，分别前进 23.87、23.63 cm，左踝位置误差为 31.59、31.13 cm，超过 30 cm 终止线。资格报告唯一失败项是 T4。 | 保留落脚和卸载诊断。正式标定及 v4 仍待签发。[自由机器人报告](../outputs/dynamimic_action_plan/cold_start/swing_qualification_report.json) · [跟踪记录](../outputs/dynamimic_action_plan/cold_start/swing_tracking.json) |
| B6–B7 / R2，世界模型 | v5 的 19 个工况均有效，模型通过 15 个。单侧推箱、主动撤手、偏心和双掌不等高四项超差。实验版本 v6 独立复验为 13/19。 | 保留 v5 作对照，逐项复现超差。[v5 套件](../outputs/dynamimic_action_plan/active_release_validation/suite.json) · [v6 套件](../outputs/dynamimic_action_plan/self_contact_validation/suite.json) |
| B8，评测并行 | 在 11 个均终止于走近阶段的场景中，双环境 CPU 闭环回放提速 1.64 倍，配对力最大差约 0.000061 N。 | 全任务参考评测默认单环境，取得覆盖相关阶段的等价证书后才扩大评测并行度。训练并行度另外测量。[串并行对照](../outputs/dynamimic_action_plan/reference_equivalence/closed_comparison.json) |
| C1 / R3，重定向 | 35 自由度整身求解已实现。相同开发父轨迹上整身方法通过 1/2，两段式通过 0/2。另两个留出父轨迹整身方法通过 0/2。当前数据目录有 v2、v3 和源模型。 | 改进参考生成与筛选，保留拒绝样本和原始分母。[开发结果](../outputs/dynamimic_action_plan/retarget/joint_load/whole_body/manifest.json) · [留出结果](../outputs/dynamimic_action_plan/retarget/holdout/whole_body/manifest.json) |
| C2–C6 / R4–R6，训练和交接 | 已有分条件评测、观测重建检查、分块验证、教师及世界模型导出。142 个实测控制步覆盖六个参考相位，动作与逐项奖励误差为零，奖励对照仍为 `incomplete`。指定回归日志记录执行 79 项，76 项通过、3 项跳过。 | 增补真实阶段交接、恢复、TensorBoard 和合格数据条件下的复验。[奖励对照](../outputs/dynamimic_action_plan/six_phase_reward_parity.json) · [回归记录](../outputs/dynamimic_action_plan/regression_final.log) |
| C7 / R7，正式 GPU 实验 | 正式入口仍停在标定门槛，尚无同质量三阶段加速比。 | G4 可先做开发实验。正式结果按冻结协议报告。[正式编排](../scripts/sugar_rl/run_dynamimic_pipeline.py) |
| R8，工程交付 | 项目根目前尚未初始化 Git。仓库有 `play.py --video` 和双脚本说明草案，缺少可在新 Colab 会话执行的 Notebook、私库同步脚本和本项目的单路径 MuJoCo 验证入口。 | 用已有评测、渲染和推理代码实现第 5–7 节，在新环境按第 8 节验收。[现有回放](../scripts/sugar_rl/play.py) |

## 3. 模块一 · 补齐原行动方案

### 3.1 R1 与 R2 · 自由机器人和世界模型

1. **T4 冷启动。** 在 `train` 内建立开发父轨迹名单，使用候选参考和冻结的箱体规格，通过底层 `train_dynamimic.py` 训练或热启 Refiner。正式编排要求已签发的标定和 v4，冷启动走独立输出目录。先在相同种子、初态和参考上比较首摆期载荷、踝部跟踪、真实行进距离、骨盆倾角和首次终止原因。重心侧移曾把右踝抬高从 0.77 cm 增至 2.49 cm，实测仍承重。将参考可达性、支撑转换和控制器响应作为分别可测的假设。固定迭代数仅用于限制试验开销。[重心转移对照](../outputs/dynamimic_action_plan/cold_start/support_transfer_comparison.json) · [底层训练器](../scripts/sugar_rl/train_dynamimic.py)
2. **资格签发。** 开发结束后冻结控制器、阈值、场景和未参与拟合的独立训练父轨迹，登记哈希并回放全部场景。同一连续回合保存 200 Hz 初态、实测动作、自由基座、双掌、双足和箱地接触。沿用签发器的场景完整性、来源、资格与五阶段判据，逐父公布成败。当前 T4 复核要求完成登记的清单且至少一条符合条件的完整成功轨迹。双父全部成功可单列复现结果。若某父轨迹已用于调参，下一轮另行登记。验证和测试分区保留给选模与盲测。[签发逻辑](../scripts/sugar_rl/summarize_carrybox_calibration.py)
3. **世界模型。** 对四个超差工况从同初态、动作、材料及夹具条件逐子步定位首个偏差。对照初态腕髋自碰、释放时的法向相对速度、摩擦锥、接触力时序、外力以及关节位置和速度限幅。只在训练来源上做消融和残差拟合。在独立来源恢复原始 PhysX 碰撞配置，用冻结的开环动作比较 1/4/8 步位姿、受驱关节误差和接触事件。归一化均值、方差和计数已有 `world_contract` 保存/恢复通道，补新旧检查点往返和继续训练测试。保留既有主动集驱动解法，按误差证据再选修改。[模型实现](../source/sugar_rl/sugar_rl/dynamimic/dynamics.py) · [物理套件](../scripts/sugar_rl/verify_dynamimic_physics_suite.py)
4. **套件口径。** 冻结原 19 工况的激励有效性、阈值及分母，记录模型、URDF、箱体和场景摘要。增设不同质量及配套惯量的静载对照、按轴的速度误差、落地前角点速度、首触后反弹和末段静置。新阈值按单位、采样窗口和重复测量噪声在开发组确定，独立报告扩展套件的通过数和总数。以拟进入正式训练的同一份权重完成留出验收。

### 3.2 R3 · 整身重定向与 v4 发布

- `retarget.py` 的旧抓点、肢体初值与夹持/放置期锁脚可能限制可达性。复用已有 `whole_body.py` 的浮动基座 6 + 关节 29 自由度解，把抓点、支撑脚、双手对称约束、根部轨迹和可达域放在同一求解流程。在开发父组比较源姿态软约束、前帧热启动和有缓冲的换步。只在支撑允许的窗口换步，同时重算 50 Hz 时序、接触标签、物体与目标的对齐。用现有碰撞、力矩和静力支持校验逐帧筛选，在未参与调整的父组复验并保留失败原因。[重定向](../source/sugar_rl/sugar_rl/dynamimic/retarget.py) · [整身求解](../source/sugar_rl/sugar_rl/dynamimic/whole_body.py)
- `build_unified_carrybox.py` 已支持 `--version candidate/v4`。正式构建使用原始档案、冻结的箱体模型、`--calibration`、`--lift-cycles`、`--grasp-candidate`、`--drive-trace` 与同一 URDF。新目录收齐 `train_reference.json`、`val_reference.json`、`val_autonomous.json`、`test_autonomous.json` 及分区清单，核对来源隔离、原始父覆盖、规格/标定哈希及 `training_candidate=false` 后再发布。若可选引入 HOLD，先核对实际来源的使用、修改和分发条件，保留来源版本、归属与人物隔离规则，再实现 `--hold-dir`。默认基线沿用当前 OmniRetarget 数据。[建库入口](../scripts/sugar_rl/build_unified_carrybox.py) · [v3 来源清单](../data/CarryBoxUnified/v3/manifest.json)

### 3.3 R4–R6 · 条件评测、训练和阶段交接

- **R4 条件评测。** 复用现有 `--conditions`、按父轨迹和种子配对的设置及物理回读。补可选的质量/惯量、摩擦、恢复系数分层配置，按实际生效值记录结果。固定标定任务使用无外力条件。机器人或箱体受到推动的试次另报鲁棒性及恢复率。新增 `--stratified-dr` 如实现，应将展开后的完整表持久化，供两种算法复用。[场景配置](../source/sugar_rl/sugar_rl/dynamimic/scene.py) · [评测入口](../scripts/sugar_rl/evaluate_dynamimic.py)
- **R5 训练器。** 保留结构化训练日志，为 DynaMimic 补 TensorBoard。复用既有 890/510 维观测探针，在确定性输入下按字段核对初态、动作后和异步 reset，噪声路径核对一次采样与历史复用。区分采样动作、环境实际动作、位置目标与 PPO 计算概率所用随机变量，改裁剪时验证概率比及真实执行路径。以已知状态验证倾角边界和截尾价值，再分别试验 15°→10° 课程、分相位想象时域、每轮多个模型更新。`--wm-updates`、`--horizon-by-phase` 及 Tracker 独立世界模型初始化属于拟增入口，需贯穿分段验证和总编排。真实 PPO 沿用合法的恢复 Tracker 与教师组合。[训练实现](../source/sugar_rl/sugar_rl/dynamimic/training.py) · [观测核对](../scripts/sugar_rl/verify_dynamimic_observations.py)
- **R6 交接与比较。** 阶段验证已生成 `teacher_frozen_path` 和 `wm_path`。让新阶段分别加载选定演员与兼容世界模型，核对来源、规格、关节序和输出等价。恢复同一阶段用完整训练断点。基线 BCPPO 单测覆盖首次启用 PPO 更新及状态迁移，仅为同名、形状和优化器状态兼容的参数迁移状态。首次收集和 Tracker 收集均分开处理 train/val 的合格演示，保留未导出父轨迹的记录。现有 142 步中有 10 次终止、0 次超时。补测时间截断和跨 reset 的价值处理，正式标定签发后重跑六相位奖励对照。报告按种子列达标耗时、盲测配对差异和未达标项。[阶段验证](../scripts/sugar_rl/validate_dynamimic_stage.py) · [BCPPO](../source/sugar_rl/sugar_rl/utils/rsl_rl_bcppo.py) · [奖励对照](../scripts/sugar_rl/verify_matched_reward_parity.py)

## 4. 模块二 · G4 的环境数与训练预算

Colab 已于 2026-03-25 支持在运行时菜单选择 **G4 GPU（RTX PRO 6000 Blackwell Server Edition，96 GB）**。每次会话的实际可用性、时长、本地磁盘和系统内存取决于分配结果。算力预算以实际分到的设备测量。没有 G4 时可完成代码和数据检查，或在另一台通过相同验收的 RTX 主机继续，报告里记录硬件变更。[Colab 发布记录](https://colab.research.google.com/notebooks/relnotes.ipynb) · [Colab 资源与持久化说明](https://research.google.com/colaboratory/faq.html)

“回合数”须在界面和报告里标清单位。Refiner/Tracker 以优化迭代计，`num_envs × collect_steps` 是每轮新增的真实控制转移数。64 环境 × 16 步 = 1,024 个转移，每阶段若跑满 1,500 轮就是 1,536,000 个转移。完整或提前终止的 episode 另计，四个物理子步对应一个控制步。Generator 训练以离线数据 epoch 计，训练时无需物理环境，闭环评测另计场景。

| 用途 | 建议起点与候选范围 | 决定何时停止或扩大 |
|---|---|---|
| 新机器连通性 | 1–2 个环境，Refiner/Tracker 各 2–5 次更新，有相应演示时 Generator 跑 1–2 个 epoch。用小批量验证读写、回放和下载。 | 仅验证接口。Tracker 蒸馏与联合更新若需分别测试，显式缩短该次诊断的 warmup。缺上游产物则显示等待，或选带来源的诊断样例。 |
| T4 开发 | DynaMimic 从 8 个环境、每轮收集 16 步、模型批量 8 起测。以 100 轮为一个检查点，可先给 500 轮开发预算。 | 用训练父轨迹检查摆足卸载、足跟踪、五阶段到达率，控制器稳定后冻结新一批资格样本。 |
| 正式 Refiner / Tracker | 首种子按 8→16→32→64 环境逐档短测，`collect_steps=16`，起始 `H=4`、拟合窗上限 `K=8`。单独试模型 batch 8→16→32→64。候选预算各 1,500 iter，每 100 iter 验证。 | 各档先预热，再测固定更新窗的采样/更新秒数、显存峰值、有效窗口和验证耗时。取吞吐稳定且可容纳验证的档位。早停服从两次不同进度的正式质量门槛。 |
| 正式 Generator | 一个可试预算为 600 epoch，每 100 epoch 做闭环验证。先试 batch 64/128，再试配置中的 256。依据 CPU、内存、样本数实测 worker 和实际更新数。混合精度用锁定配置验证。 | 选模按闭环搬运结果。若数据很少，检查每个 epoch 实际有优化步、验证批次及父轨迹覆盖。 |
| SUGAR 对照及多种子 | 用原版 PPO/BCPPO 编排。先试 64/256，再测 512、1,024，直至有收益的最大档位。4,096 是候选上界。原案的 10,000 轮可作对照预算候选，按实际 rollout 长度折算。两法在同型号设备上使用种子 41、42、43。 | 正式比较前登记两法的预算、并行度、验证频率及真实交互数。比较相同任务质量的端到端时间，同时报告硬件、GPU 小时、准备、评估和录屏开销。 |

独立调优时可分别使用表现最好的档位。当前同质量比较器逐项核对 `environment_count`、`budget`、`collect_steps`、验证频率、种子、主机和 GPU 等字段。正式配对组须选两法都能运行的同一档位、同一预算和同一设备协议。分别用 64 与 4,096 环境得到的结果归入各自的吞吐实验。Colab 重建会改变主机名，保留每段实际机器与中断记录。跨机器或中断耗时无法核实的种子标为不可配对。两法都从准备阶段开始计时才能给出冷启动加速比。

当前 DynaMimic 总入口默认 `--num_envs 8 --budget 1000 --interval 100 --epochs 1000 --generator-interval 100`。底层训练器默认模型批量为 8。若界面允许两阶段不同预算或传入自定义 warmup、模型 batch、Generator 数据加载设置，实施时须将其传到实际子进程并落盘最终生效配置。预估用时由预热后的每块耗时、验证场景数、持久化和编码耗时计算，预算耗尽按实际状态记录。[总入口](../scripts/sugar_rl/run_dynamimic_pipeline.py) · [基线入口](../scripts/sugar_rl/run_sugar_baseline_pipeline.py) · [Generator 配置](../source/sugar_il/sugar_il/config/train_generator_workspace.yaml)

## 5. 模块三 · GitHub 私密仓库与本地同步脚本

### 5.1 冷启动所需资产

| 位置 | 存放内容和复原方式 |
|---|---|
| 私密 GitHub 仓库 | 项目代码、Notebook、依赖锁、说明和许可。按清单纳入本任务用到的 G1 橡胶掌 URDF、递归引用的网格及已核实可存放的 `source_models`、v3 和后续发布的 v4。对 `*.STL`、`*.obj`、`data` 和 `descriptions` 的现有忽略规则逐级放行到确切文件。Linux 克隆上按大小写解析每个网格 URI。 |
| 可下载的版本化输入 | v4 从头构建还需要原始动作档案、资格试验、冻结阈值、地面连续起放和真实驱动记录。正式 DynaMimic 还要对应的物理套件、世界模型检查点。将未入 Git 的必需输入存入私有 Drive 或对象存储，清单记录相对逻辑名、来源、版本、大小、SHA-256 和恢复目的地。区分“用已发布 v4 训练”和“从源数据重建 v4”两条路径。 |
| 运行产物 | `outputs/`、`logs/`、视频、缓存、虚拟环境、临时目录、凭据、普通训练权重均排除。生成的 USD 按 URDF、网格、转换参数及软件版本缓存。证据原件和断点有独立持久化位置。文档中指向 `outputs/` 的本机记录通过输入清单定位。 |

当前 v3 清单记录了 OmniRetarget 下载地址和档案摘要。初次建仓时实际统计候选文件、许可/归属、最大文件和总量，以 `git check-ignore` 和暂存清单检验正反样例。GitHub 普通 Git 对超过 50 MiB 的文件给警告，对超过 100 MiB 的文件拒收。按需使用私有制品存储或有配额的 LFS，若用 LFS，空机克隆要验证实际内容和摘要。[当前忽略规则](../.gitignore) · [数据来源](../data/CarryBoxUnified/v3/manifest.json) · [GitHub 文件限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

### 5.2 本地一键同步

主交付为 Windows `scripts/git_sync.ps1`。原案中的 `scripts/git_sync.sh` 可作为其他平台的可选入口，共用同一套检查与推送规则。首次以 `-InitPrivateRepo owner/repo` 建库，或通过 `-RemoteUrl` 绑定已有私库。由脚本位置确定项目根，检查 Git 工作树根、目标所有者、远端和分支。先用本机 GitHub CLI 的登录身份创建空的 private 仓库，或查询给定仓库。用 `gh repo view owner/repo --json nameWithOwner,visibility` 确认目标一致且为 `PRIVATE`，再推送首个经过检查的提交。凭据保存在系统凭据管理器。[GitHub CLI 建库](https://cli.github.com/manual/gh_repo_create)

日常执行 `.\scripts\git_sync.ps1 -Message "修改说明"`。支持预览 `-DryRun` 和可选回归 `-RunTests`。脚本先列出本次增删改名及暂存内容，从将要上传的文件和本地待推提交核对大文件、显式排除项和凭据。Notebook 清除可能含凭据的输出。提交前核实所有候选项，空变更时仍处理已提交但尚未推送的改动。每次核对远端私密状态，允许正常快进。权限错误或远端分叉时保留本地修改和提交，显示原因。推送成功后返回经远端核对的提交 SHA。重试同一版本不重复提交。`-DryRun` 不写索引、本地提交或远端。

## 6. 模块四 · 可重建的 Colab Notebook、监控与录屏

### 6.1 新服务器的九个单元

| 单元 | 用户操作与可验收结果 |
|---|---|
| 1. 选择运行时和持久化位置 | 在 Colab 上传本项目 `.ipynb`，选择 G4。显示分配到的 GPU/显存、驱动、系统、glibc、可用磁盘/内存和渲染设备。托管 Colab 挂载个人 Drive。检测挂载读写和配额，数据在 `/content` 运行，按批次保存到持久化位置。 |
| 2. 获取项目和输入 | 使用仅限目标仓库的只读 `Contents` 凭据，从 Colab Secrets 向短生命周期凭据助手传递，不把令牌放进 URL、命令输出或远端配置。新实验获取配置分支最新 SHA 并使用独立检出目录。恢复时根据实验清单检出原 SHA。主分支已更新时，界面同时列出两个版本。按清单恢复资产、标定和物理套件并验证哈希。 |
| 3. 创建实际执行训练的环境 | 以项目锁固定 Python 3.11、Isaac Sim 5.1.0、Isaac Lab v2.3.0、RSL-RL、适配 Blackwell 的 PyTorch/CUDA wheel 与全部 Sugar-IL 数据/训练/推理依赖。Linux pip 安装 Isaac Sim 5.1 需要 glibc ≥ 2.35。表单说明 NVIDIA 许可，在使用者已接受时传递官方接受选项。通过固定解释器执行安装和所有子进程，Notebook 本身可保留 Colab 内核。显式安装清单应覆盖 Accelerate、Hydra、Diffusers、兼容的 Zarr/numcodecs 以及构建依赖。锁内记录上游提交和 wheel 来源，按版本恢复缓存。 |
| 4. 实机冒烟与 TensorBoard | 运行 `pip check`、Torch GPU 小计算、Kit/AppLauncher 启动、从 URDF/USD 加载橡胶掌 G1、PhysX 步进、接触读取和相机多帧渲染，编码并解码一段非空、非全黑且有运动的 MP4。记录兼容性失败的具体环节。用 Colab 内嵌 TensorBoard 监控本地当前实验的实际事件目录，检查训练环境写出的事件在 Notebook 可读。 |
| 5. 配置实验 | 表单选择新实验/恢复、DynaMimic/SUGAR、诊断/正式、阶段、种子、迭代/epoch、训练环境数、验证和视频间隔。显示输入清单和有效配置。正式模式运行入口原有门槛，诊断模式可用 v3 或候选集启动，诊断输出带有独立标识。 |
| 6. 启动与恢复 | 使用一个带实验锁和日志的后台子进程运行现有编排，使内核可继续执行预览和下载单元。重复运行单元只连接存活作业。按阶段和验证分块启动、监控、停止，并在每个已完成块验证断点和数据导出后发布快照。 |
| 7. 查看和下载最新视频 | 列出每个阶段已经发布的最新检查点编号、视频时间、终止原因和状态。在训练间隙默认依次完成录屏。点击预览或下载 MP4，可排队请求下一个可用检查点的录屏。阶段尚未开始、缺少绑定输入或渲染失败时分别显示原因。 |
| 8. 导出 | 生成带 SHA-256 的验证包，提供小包浏览器下载和大包私有持久化下载。校验模型、参考、日志、视频与清单。支持导出当前阶段诊断包和最终三阶段完整包。 |
| 9. 状态和恢复诊断 | 显示训练子进程、最新已确认快照、持久化失败、下一检查点及最近错误。支持重新提交失败的快照和视频，并保留训练进度。 |

硬件预检以 NVIDIA 的 5.1 要求和实际 Kit/PhysX/RTX 运行结果为准。仅检测到 CUDA 或成功 import 不能证明离屏视频可用。`pip install --no-deps -e` 需以已完整安装并核验的依赖锁为前提。Drive 上采用少量归档文件，本地解包后执行，首次安装/转换与缓存命中分别计时。[项目安装基线](../README.md) · [NVIDIA 5.1 安装要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) · [GPU 与驱动要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) · [Colab Drive 说明](https://research.google.com/colaboratory/faq.html) · [GitHub 细粒度凭据](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens)

### 6.2 训练交接、恢复和曲线

- **执行顺序。** 正式标定和 v4 冻结后，DynaMimic 还需通过套件并校验模型哈希。Refiner 通过验证，以选定权重分别收集 train/val，`process_refiner_rollout.py` 生成 `rl_dataset`。Tracker 使用这两份精修参考和配对的原始教师参考，然后收集自身通过验证的演示，`process_tracker_rollout.py` 生成 `il_dataset`。Generator 以独立训练和验证 Zarr 训练，使用选定 Tracker 闭环评测。缺合格演示时保留失败日志和诊断视频，恢复时从最后完成的交接点继续。[正式编排](../scripts/sugar_rl/run_dynamimic_pipeline.py)
- **恢复协议。** 用 `run_id + method + seed + stage + progress` 定位快照。存入 Git SHA、锁文件、配置、数据/场景/标定/世界模型摘要，验证报告、阶段状态、已采集的演示及后处理数据、父轨迹对应关系、可用断点、优化器/调度器及适用的随机数状态。DynaMimic 的完整断点标有 `fresh_environment_and_replay`，恢复后重建环境与经验缓存。现有总编排 `--resume`、单阶段 `--resume PATH` 和 Generator 的 `training.resume` 语义不同。补上**阶段内部**的持久化游标和两次连续达标历史，避免重启覆盖已完成验证或将一次结果重复计分。[训练断点](../source/sugar_rl/sugar_rl/dynamimic/training.py) · [阶段编排](../scripts/sugar_rl/validate_dynamimic_stage.py)
- **发布与恢复测试。** 先在本地关闭写入并生成带哈希的快照，复制到持久化位置后复查大小和摘要，最后发布完成清单。保留上一个完整版本。单独存储原始不可改证据和路径映射，恢复时用相对路径或固定工作目录重建引用。分别模拟训练中断、拷贝中断、阶段交接和 Generator 中断，在一个全新会话验证继续的进度、选模历史、上游产物与日志。恢复同一配置时屏蔽重复启动和混用不同 SHA 的断点。
- **TensorBoard。** DynaMimic 现写 `training.jsonl`，补事件写入或支持从 JSONL 幂等重建。记录真实/想象步数、实际 episode 数、模型/策略/价值损失、滚动采样和更新耗时及验证时的五阶段、有效/失败/无效数和原始父成功率。记录每个指标适用的阶段和单位。基线复用 RSL-RL 事件，Generator 复用已有 Accelerate TensorBoard 及其实际输出目录。按方法/种子/阶段/训练进度组织事件，用真实绝对迭代或 epoch 连接各块，验证恢复后曲线可读。[Generator 训练器](../source/sugar_il/sugar_il/workspace/train_generator_workspace.py)

### 6.3 训练期的三阶段 Isaac Lab MP4

拟建 `scripts/sugar_rl/record_stage_video.py`。沿用正式回放的场景初始化、动作处理、终止和检查点加载，复用 `play.py` 的摄像机/编码入口，启动前传 `--headless --enable_cameras`。固定少量开发或验证场景录制，禁止用盲测集反复挑视频。记录相同初态、目标、摄像机和时间基准，便于与第 7 节比对。[现有回放](../scripts/sugar_rl/play.py) · [冻结场景评测](../scripts/sugar_rl/evaluate_dynamimic.py)

| 阶段 | 录像输入 |
|---|---|
| Refiner | 当前最新已完成的 `model_{end-1}.pt`（DynaMimic）或基线对应演员，搭配该版本原始验证参考、箱体规格和冻结场景。 |
| Tracker | 当前最新 Tracker 搭配由该实验选定 Refiner 导出的精修验证参考、原始父映射以及评测所需教师参考。 |
| Generator | 当前最新 `generator_<end>/checkpoints/latest.ckpt` 搭配训练清单指定的选定 Tracker。以独立场景给定的初态和目标启动自主闭环。 |

按**实际已完成的数值进度**和成功写入清单选择 `latest`，区别于通过正式验证的 `selected`。不同种子各自记录。默认在分块结束、训练进程释放 GPU 后用单环境渲染，同时到达的请求按阶段合并。运行中手动请求进入队列。如另有可用设备，可在隔离进程上立即录。视频从 reset 起录到任务终止、失败或该场景的超时，保留失败的最后一帧和原因。按控制时间戳采样，元数据记录帧率、时长、场景 ID、种子、演员/Generator 哈希和真实阶段结果。跟拍画面包含双手、箱体、地面与目标，可叠加倾角、净空和实测掌力。发布经解码验证的 MP4 和伴随 JSON，录屏错误单独重试。

### 6.4 下载包契约

`bundle_manifest.json` 为每项文件记录相对路径、大小、SHA-256、格式版本、阶段与角色，声明 `latest`、`selected`、诊断或正式状态、默认回放场景、配套 Tracker 和参考版本。解压到任意目录应能离线运行。建议布局如下。

```text
carrybox_run/
  bundle_manifest.json
  metadata/       # 代码/依赖版本、箱体、标定、场景表、阶段状态和验证结果
  assets/         # 橡胶掌 URDF 和完整网格、MuJoCo 场景或可复建输入、逐轴驱动及关节顺序
  references/     # 随包原始参考、Refiner 精修参考、父映射、标签和默认场景
  ckpts/          # 各种子/阶段的 latest 和 selected、配对关系、推理配置和归一化
  parity/         # Isaac 初始状态、观测/动作测试向量、子步接触和回放轨迹
  logs/           # 各阶段事件、训练记录、状态、逐场评估与计时
  videos/         # 阶段 MP4 和各自的场景/检查点记录
```

用于继续训练的大型快照可独立归档。离线验证包须提供推理所需的选定权重、模型结构与规范化状态、参考数据和驱动上下文。若某个私有共享资产包单独下载，解包时一并核验并自动解析，以“断网后仅给一个路径能运行”验收。训练中下载的不完整包在清单列出已就绪阶段。

## 7. 模块五 · 本地 MuJoCo 环境与单路径验证

### 7.1 Windows 环境与模型加载

实施时提交 Windows / Python 3.11 的依赖锁和建环境命令。用 `uv venv .venv-mujoco --python 3.11` 建独立环境，用该环境的绝对解释器安装经验证的 MuJoCo、PyTorch 和推理、数据、录屏依赖。默认支持 CPU，若选择本机 CUDA 推理则使用对应的锁。MuJoCo 入口在干净环境测试导入，避免间接导入 `isaaclab`、`omni` 或启动 Kit。分别验收交互窗口与离屏 MP4，记录单步物理耗时、Generator 推理延迟和实际录制帧率。

场景构建用包内同版本的橡胶掌 URDF、网格和 `box_spec.json` 生成 MJCF。保留碰撞几何和用于观测的固定连杆名称，机器人骨盆与箱体各有一个自由关节。按名称检查 29 个关节的 `qpos`、`qvel` 地址和执行器索引一一对应，分开处理两个自由基座的地址。MuJoCo 盒几何输入半边长，取 `size_m / 2`，按规格读取质量和主惯量。v3 例子为 0.75 kg，静/动摩擦为 0.8/0.7。MuJoCo 的三个摩擦参数表示滑动、扭转和滚动，需用静载、滑移、夹持、低速/偏角落箱分别测量响应。把拟合后的接触参数及适用范围随包保存。[箱体规格](../data/CarryBoxUnified/v3/box_spec.json) · [关节顺序](../source/sugar_rl/sugar_rl/dynamimic/names.py) · [MuJoCo 接触参数](https://mujoco.readthedocs.io/en/stable/XMLreference.html)

### 7.2 四种回放与跨引擎核对

| 模式 | 输入和执行 | 验证内容 |
|---|---|---|
| 参考轨迹 | 读取同一条 `robot_50hz.npz`、`obj_motion_global_50hz.pkl`、`contact_labels_50hz.npy`、`phase_meta_50hz.npz` 和来源信息。`kinematic` 按时间写参考姿态，用于几何检查。`pd_track` 只对机器人发关节目标，基座和箱子自由。 | 分别输出轨迹时序、掌面/脚部几何误差及自由仿真结果。 |
| Refiner | 用原始参考的实际未来帧、被跟踪连杆、箱体状态及上一动作构造 890 维特权观测，复用 `ObsRebuilder`，确定性演员输出 29 维动作。 | 校验指定原始父轨迹、每个字段和动作，报告从走近到撤手的实际到达阶段。 |
| Tracker | 用选定 Refiner 导出的精修参考和相位/接触命令，复用 `TrackerObsBuilder` 构造 510 维输入。5 帧历史按观测项分组，每组从旧到新，reset 用首帧填满。参考字段按训练时序读取。 | 核对 29 维输出、动作历史、目标与终止结果。基线演员使用其自己的归一化状态。 |
| Generator + Tracker | 从冻结场景设置初始机器人、箱体、固定目标和种子，用模拟状态与上一条 36 维命令（按权重配置启用）生成新计划，经配套 Tracker 输出 29 维动作。目标闭环要求 `use_target=true`。 | 在同一时刻核对目标/箱体相对姿态、生成的 36 维命令、插值和重规划结果。盲测时策略只接收在线可用信息。 |

Generator 从可信包内检查点重建 cfg、调度器、归一化、EMA 或普通权重、`n_obs_steps`、`n_action_steps` 及采样步数。实现按 `DOWNSAMPLE_RATE=5` 将原始计划线性插值到控制步，插值后长度为 `(n_action_steps−1)×5+1`。推理环境的默认配置显式取 20 个控制步重规划一次，加载时读取实际配置及其合法范围。有固定种子的同输入推理样例时还应记录扩散初始噪声，避免把采样差异误判为迁移误差。[生成器加载与插值](../source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py) · [命令调度](../source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py) · [推理配置](../source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/base_inference_env_cfg.py)

1. **先核接口。** 导出 Isaac 的同一初态、第二个动作、五帧历史填充后、接触切换和首次重规划的输入/输出样例。核对米/弧度、`wxyz`、世界/机体坐标、连杆位姿、质心世界速度、`torso_link` 锚点、默认位置、末端 FK、上一动作和 6D 旋转表示。MuJoCo 自由关节的 `qvel` 须按参照点和坐标转换。先在同一输入上对比逐项观测、策略动作、驱动目标，记录最大绝对误差及首次超差字段。确定性 FP32 算术可先用 `1e-4` 比较，异构精度和扩散采样单列容差。[Refiner 观测](../source/sugar_rl/sugar_rl/dynamimic/obs_rebuild.py) · [Tracker 历史](../source/sugar_rl/sugar_rl/dynamimic/tracker_obs.py)
2. **再核驱动和接触。** 从 Isaac 实际上下文导出逐轴 `kp/kd`、`armature`、速度/力矩上限、动作 scale/offset 与实际裁剪。以 0.02 s 下发位置目标，每个控制步以 0.005 s 积分四次。使用单一的驱动实现，测试阶跃、饱和及卸载，防止显式 PD 与模型内驱动力重复。对每个物理子步的 `mj_contactForce` 从接触系转换到世界系，按受力物体统一符号。按现有采集器的顺序输出双足–地、双掌–箱、箱–地五路三维配对力，另存禁止接触的 `other/nonfeet`。以静载合力、单掌推箱方向和落地首触校验符号与时序。[Isaac 实际驱动与采样](../source/sugar_rl/sugar_rl/dynamimic/runtime.py) · [MuJoCo 接触模型](https://mujoco.readthedocs.io/en/stable/computation/index.html)
3. **最后验任务。** 输出连续 200 Hz 的 `state[N,84]`、`pairs[N,5,3]`、双掌位姿、足位置、两路禁止接触、固定目标、材料、质量、初态、时间戳、步号及七路有效标记。用同一评分逻辑评估正面走近、对称贴合、抬升、搬运和轻放。评分器要求起升前双侧贴合连续 0.15 s，箱角净空至少 10 cm 且连续 0.20 s，并检查落地冲击、撤手后至少 0.50 s 的稳定窗口及最终位置误差 ≤5 cm。先用 MuJoCo 自身的静载、双掌和落地对照验证其观测与力传感口径，跨引擎用相同初态、资产哈希、条件、目标和策略做成对回放，报告成功数/总数、首次分歧、间隙、承重、倾角、放置偏差及失败时间。冷启动失败也出逐场报告。MuJoCo 计分标注后端和标定适用性，正式 PhysX 签发沿用原入口。[五阶段评分](../source/sugar_rl/sugar_rl/dynamimic/qualification.py)

**画面与交互。** 保留原方案的蓝灰网格地面、橙棕箱体与橙色足部、绿色目标圈、四条手足轨迹带、黄色参考锚点、箱体拖拽和平滑跟拍。轨迹带标明数据来自未来参考、生成计划或实测历史。目标圈大小与数值放置容差分别显示。交互窗口与离屏视频共用场景、相机及叠层配置。拖箱或移动目标有独立开关，只用于有目标输入的自主重规划演示，并记录外力、目标变化和是否恢复。无外力固定目标的任务录像另存。本次审查未取得原案所指 `baae0dd73274b3225c602b6a32aea611.mp4` 的可核对画面，实施时登记视频来源或哈希、选定对照时间点，用相同视角并排检查走近、首次夹持、起箱、落箱和撤手。跨引擎任务以实测指标验收。

### 7.3 单路径入口与双脚本说明

一次建好环境后，用户只改 `scripts/mujoco/verify_model.py` 顶部的一行，再从项目根执行 `.\.venv-mujoco\Scripts\python.exe scripts\mujoco\verify_model.py`。

```python
MODEL_PATH = r"D:\models\carrybox_run\ckpts\generator.ckpt"
```

脚本接受轨迹目录、包内 Refiner/Tracker/Generator 文件，或整个解压目录。对于模型文件向上定位 `bundle_manifest.json`，用相对路径、哈希和阶段角色解析参考、规格、配套 Tracker、配置与默认场景。目录默认选择清单指定的就绪阶段，`--stage all` 按参考与三阶段顺序执行。单独的参考轨迹通过其分区清单解析同版本规格。历史模型如无清单，只有在格式、来源和依赖可唯一验证时才自动加载，否则提示缺少的具体文件。正式验证拒绝混用同名 Tracker、不同版本箱体或凑齐维数的其他模型。可选 `--headless --record out.mp4 --report report.json` 生成视频与量化结果。

实现后把已有双脚本说明草案更新为简短实操文档。保留两条日常命令，另列一次性私库初始化、干净 Windows 环境安装、Colab 首次/恢复入口、下载解包布局、四种 `MODEL_PATH` 样例及报告/视频位置。更新其中的单元号、开关、目录和实测条件，由一份新克隆按说明完整执行。[双脚本说明草案](carrybox_sync_and_mujoco_scripts_guide.md)

## 8. 分期交付与验收

| 交付 | 可以验证完成的条件 |
|---|---|
| 剩余算法缺口 | R1–R6 各有对应的输入、比较与结果。登记原回归套件的通过/失败/跳过，增加能够检出本次具体回归的测试。自由 T4 签发、正式 v4、原 19 工况和扩展套件分别出具报告。 |
| 私库与同步 | 经认证的仓库可见性为 private。首次推送、第二次含修改和删除的推送、空变更重试及远端分叉处理均符合第 5 节。独立 Linux 克隆可加载全部必要资产，远端 SHA 与本地报告一致。 |
| 新建与恢复 Colab | 一个空白 G4 会话完成安装、最新代码识别、真实物理及相机冒烟。持久化后删除该运行时，在第二个空白会话恢复相同实验，显示正确阶段和训练进度。TensorBoard 可查看已开始阶段的曲线，浏览器可下载并播放各阶段最新 MP4。 |
| 三阶段及速度 | Refiner/Tracker 在两个不同进度连续通过冻结验证，按**原始验证父轨迹**计成功率 ≥90%，清单完整、无无效样本。Generator 在同一冻结的 200 个验证场景连续两次 ≥90%，完整且无无效样本，才选权重。每个选定种子在独立 200 个测试场景盲测一次，保留成功、失败、无效和缺失结果。两方法用相同协议，按共同达标种子计算配对耗时比，披露未达标种子、准备时间和三种子范围。诊断样本与演示视频有独立状态。 |
| 离线验证与说明 | 在新 Windows 环境解压包，按同一份说明仅改变 `MODEL_PATH` 即可逐一运行参考、Refiner、Tracker、Generator。检查缺依赖、错误哈希、失败回合与成功回合都能给出正确结果。交付同场景 Isaac/MuJoCo 视频、逐子步原始记录、阶段评分与差异表，对每个声称复现成功的阶段，至少保留一个冻结同场景在两端都完整通过五阶段的无剪辑回合。对预登记场景全数公布配对成败，参考几何回放单独评分。 |

私库、环境重建、断点恢复、视频编码和参考轨迹回放可以先用诊断数据开发。三阶段**正式搬运成功率、同质量加速比和跨引擎效果**分别以各自的验收记录为准。
