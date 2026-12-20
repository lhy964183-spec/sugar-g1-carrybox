# Unitree G1_edu_u2 本地部署代码 vs 真机实测差距报告

> **测试时间**：2026-12-20（UTC+8）  
> **测试分支与提交**：`carrybox-v6` @ `6a500027c21e65887e8c34a646ce6f34bcf03bcb`（本地工作区含未提交的 MuJoCo HUD 修复）  
> **目标真机**：`unitree@192.168.50.164`（Jetson Orin NX 16GB / `eth0: 192.168.123.164/24`）  
> **测试环境**：`~/fusion-venv`（Python `3.8.10` + `TensorRT 8.5.2.2` + `CUDA 11.4` + `pycuda` + `onnxruntime 1.19.2` + `pyrealsense2` + `unitree_sdk2py` + `rclpy`）  
> **安全边界**：严格执行 **零运动 / 零 `LowCmd` / 零 `MotionSwitcher` 释放 / 零 `API 7110/7111` 写入**；未触碰 `~/g1-bringup`、`~/fusion_ros2_ws`、`~/cyclonedds_ws`、`~/fusion-venv` 及正在运行的 `g1_onboard_server.py`（PID `11812`）；测试文件仅暂存于 `/tmp/sugar_g1_audit`，测试完成后已清理完毕（`tmp_exists=NO`，`leftover_audit_procs=NONE`，PID `11812` 保持运行）。

---

## 一、执行摘要

| 维度 | 实测结论 | 当前状态 |
| :--- | :--- | :--- |
| **算力 / TensorRT 8.5.2 部署链路** | 3 个 ONNX 全部成功在 Orin NX 编译为 FP16 TRT 8.5 引擎；Tracker `0.114 ms`、Generator（8 步 DDIM）`51.56 ms`、数值误差 `0.000925`、`sim_depth` `40/40` 有效 | **核心推理已就绪**（性能达标） |
| **机载离线单元测试（ARM64 Py3.8）** | `test_onboard_faults` `28/28`、`test_yoloe_pickup` `5/5`、`test_real_entry` `15/15`、`test_depth_equivalence` `11/11`（合计 `59/59`） | **全部通过** |
| **`run_real.sh check` 全链路验收** | 因 `dry_run` 在第 `45` 步触发 `pelvis_collapse_fk(0.343m)`，`offline_screen_pass=false`，无法生成 `orin_pass.json`（会拦截后续所有实机测试） | **P0 阻塞** |
| **末端执行器 / 头部相机硬件** | 真机当前挂载并运行 **BrainCo Revo2 灵巧手（RS-485）+ Orbbec Gemini 335 + 双腕相机**；代码/策略按 **170g 被动橡胶手 + D435i** 标定 | **P0 阻塞** |
| **Livox Mid-360 / FAST-LIO2** | 雷达点云与 IMU 当前发往 **PC1 `192.168.123.161`** 而非 PC2 `192.168.123.164`；且代码生成的 YAML 缺失 `timestamp_unit: 3`（NS） | **P0 阻塞** |
| **LowCmd 控制交接协议** | 真机处于 `ai` 模式（FSM `4`），`rt/lowcmd` 活跃；代码默认 `classic_rt_lowcmd`，且 `userctrl_7110` 分支与真机 `user_ctrl_runner.py` 安全时序不一致 | **P0 阻塞** |
| **D435i 实机深度质量** | USB 3.2 与 `RealSense` 流（30.12 Hz）正常，但当前视野仅 `0.30%` 像素落在 `[0.25, 2.4] m`（有效中位数 `0.095 m`），`ground` 检出 `0` 内点 | **P1 现场排查** |
| **打包 / 入口脚本 / 主机调优** | `.sha256` 含 Windows CRLF、`run_real.sh` 写死系统 `python3`、`scaling_governor=schedutil`、`net.core.rmem_max=212992` | **P1 高优修复** |

> **总体判断**：当前本地代码在 **Orin NX 推理引擎、数值一致性、纯 NumPy 运动学/深度算法和 ARM64 Python 3.8 兼容性** 上已经跑通；但距离“可以安全执行实机挂起/站立/搬箱测试”仍有 **5 项 P0 级阻塞差距** 和 **5 项 P1 级高优差距** 必须先关闭。

---

## 二、测试环境与实机基线

| 项目 | 真机实测值 | 本地配置假设（`g1edu_u2_ppo_onboard.yaml`） | 是否一致 |
| :--- | :--- | :--- | :--- |
| 计算平台 | `NVIDIA Orin NX Developer Kit`（Orin GPU，统一显存 `15,388 MB`，`MAXN`） | Jetson Orin NX 16GB | 一致 |
| OS / 内核 / JetPack | `Ubuntu 20.04.6 LTS` · `5.10.104-tegra aarch64` · `R35.3.1` | Ubuntu 20.04.6 | 一致 |
| 内存 / 磁盘 | RAM `15 GiB`（可用 `13 GiB`）；NVMe `1.9 TB`（已用 `2%`，余 `1.8 TB`） | — | 充足 |
| CUDA / cuDNN / TRT | `CUDA 11.4.315`、`cuDNN 8.6.0.166`、`TensorRT 8.5.2.2`、`/usr/src/tensorrt/bin/trtexec` | CUDA 11.4 / TRT 8.5.2 | 一致 |
| CPU 调频策略 | `schedutil` | 建议 `performance`（`jetson_clocks`） | **不一致（P1）** |
| UDP 接收缓冲 `rmem_max` | `212992`（208 KB） | 建议 `>= 26214400`（25 MB） | **不一致（P1）** |
| Python（系统） | `/usr/bin/python3`（`3.8.10`）：仅 `numpy 1.17.4`、`scipy 1.3.3`、`cv2 4.2.0`、`tensorrt 8.5.2.2` | `run_real.sh` 直接调用 `python3` | **不一致（P1）** |
| Python（推荐） | `~/fusion-venv`（`3.8.10`）：`numpy 1.23.5`、`scipy 1.10.1`、`cv2 4.2.0`、`yaml 5.3.1`、`tensorrt 8.5.2.2`、`pycuda`、`onnxruntime 1.19.2`、`pyrealsense2`、`unitree_sdk2py`、`cyclonedds`、`pyorbbecsdk 2.1.3`、`rclpy`（source Foxy 后） | Python 3.8.10 全套机载依赖 | 一致 |
| ROS / SLAM 工作空间 | `/opt/ros/foxy` + `/opt/ros/noetic`；`~/fusion_ros2_ws`（已编译 `fast_lio` + `livox_ros_driver2`）；`~/cyclonedds_ws`（`eth0`, `Domain Id="any"`） | ROS 2 Foxy + `ROS_DOMAIN_ID=42` | 需注意隔离 |
| 网络接口 | `eth0 = 192.168.123.164/24`，`wlan0 = 192.168.50.164/24` | `eth0 = 192.168.123.164` | 一致 |
| 后台占用进程 | PID `11812`: `g1-sdk311/bin/python -u ~/g1-bringup/g1_onboard_server.py --port 8765 --hands-only --tri-cameras`（CPU `~160%–167%`，占用 `video0..7` Gemini 335 与 `video8,9,14,15` 双腕相机） | 假设 Orin NX 独占 | **冲突（P0/P1）** |
| D435i 设备节点 | `video10,11,12,13,16,17`（`sn=263422073071`, `fw=5.15.1.55`, `USB 3.2`），未被 PID `11812` 占用 | `RealSenseDepthThread` 直接打开 | 可访问 |

---

## 三、Orin NX `~/fusion-venv` 实测性能与基准结果

打包结果：`sugar-g1-runner.tar.gz` **`79.33 MB`**。

### 3.1 TensorRT 8.5.2 FP16 引擎编译与单模型耗时

| 模型 | 产物大小 | Orin NX 编译耗时 | `trtexec` 吞吐 | Latency（mean / med / p99 / max） | GPU Compute mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `generator_obs_encoder_fp16.engine` | `2.0 MB` | `30.33 s` | `3489.31 qps` | `0.279 / 0.269 / 0.386 / 2.935 ms` | `0.269 ms` |
| `generator_denoiser_step_fp16.engine` | `31 MB` | `288.02 s`（4.8 min） | `185.59 qps` | `5.403 / 5.375 / 5.763 / 6.225 ms` | `5.383 ms` |
| `yoloe-11s-seg_fp16.engine` | `23 MB` | `728.90 s`（12.15 min） | `199.66 qps` | `5.266 / 5.258 / 5.350 / 5.368 ms` | `4.999 ms` |

总首次编译耗时约 **`17.5 分钟`**（未使用 `--timingCacheFile`）。

### 3.2 端到端机载指标（`orin_check` + `dry-hanging` + `CartonMasks`）

| 指标 | 实测值 | 门限 / 预算 | 结果 |
| :--- | :---: | :---: | :---: |
| `tracker_dummy_p99_ms`（ORT CPU, 2 线程） | **`0.114 ms`** | `< 3.5 ms` | PASS（余量 30×） |
| `generator_dummy_max_ms`（8 步 DDIM TRT FP16） | **`51.56 ms`**（warmup `50.4 ms`） | `< 80 ms` | PASS |
| `plan_max_abs_error_3_probes`（TRT FP16 vs ORT FP32） | **`0.000925`** | `< 0.005` | PASS |
| `synthetic_depth_frames`（`sim_depth.npz`） | **`40/40`** 有效（`invalid=[]`） | `40/40` | PASS |
| `synthetic_depth` 耗时（med / p99 / max） | **`3.18 / 11.44 / 11.80 ms`** | `< 12 ms` | **PASS（余量仅 `0.20 ms`）** |
| `dry-hanging`（200 步离线） | `passed=true`, `ticks=200`, `fault=""`, `damping_writes=125`, `handoff_max_deg=0.0°`, `worst_period_ms=22.83 ms`, **`compute_p99_ms=6.48 ms`** | `loop < 5 ms` | dry-hanging 自身通过，但 **P99 超 5 ms 预算**（受 `schedutil` 与 PID `11812` 负载影响） |
| `dry_auto.npz`（`4_autonomous` 200 步离线） | **`step=45` 触发 `pelvis_collapse_fk(0.343m)`**，`loop P99=4.78 ms` | `200` 步无故障 | **FAIL（阻塞 `orin_pass.json`）** |
| `YOLOE ORT_CPU`（`CartonMasks`, 10 次） | `init=4660.2 ms`, `med=18.84 ms`, `p95=23.19 ms`, `max=23.67 ms` | 仅启动阶段调用 | 可用（仅初始化慢 4.5s） |
| `YOLOE TRT_FP16`（`CartonMasks`, 10 次） | `init=144.6 ms`, `med=15.83 ms`, `p95=19.91 ms`, `max=20.07 ms` | 仅启动阶段调用 | 比 ORT 快 `3.0 ms`（预处理/后处理占 `~10.6 ms`） |

---

## 四、真机只读硬件探测结果

### 4.1 控制器与 `rt/lowstate`（`probe-ctrl` + 附加只读 DDS 订阅）
- `lowstate_ok: true`，`lowstate_age_ms: 1.94 ms`，实测频率 **`~788.9 Hz`**
- `mode_machine: 5`，`mode_pr: 0`
- `MotionSwitcher.CheckMode()`: `(0, {'form': '0', 'name': 'ai'})`
- `LocoClient.GetFsmId(7001)`: `(0, '{"data":4}')`（`GetFsmMode(7002)` 返回 `(3104, None)`）
- `rt/lowcmd` 活跃（0.6 s 内收 `3247` 帧），`rt/user_lowcmd` 无外部流量（`0` 帧）
- `motor_lost_indices: []`，`motorstate != 0: []`（29 个电机无故障位）
- 当前静站 FK：`pelvis_h_fk=0.758 m`，`max_ankle_h=0.036 m`，`palm_span=0.409 m`，`z_floor_gt=-0.802 m`
- 当前 IMU：`gyro=[-0.0032, 0.0032, -0.0053]`，四元数 `[-0.917, -0.004, 0.014, 0.399]`

### 4.2 Livox Mid-360（只读 `0x0101` 参数查询）
- 固件：`DevType:Mid-360 FmType:App FmVer:35010108 BuildTime:2025/06/09`
- 状态：`current_state: SAMPLING (0x01)`，`target_mode: SAMPLING (0x01)`，`imu_enabled: enabled`
- **点云目的地址**：`192.168.123.161:56301`（**PC1**）
- **IMU 目的地址**：`192.168.123.161:56401`（**PC1**）
- 对比 `~/fusion_ros2_ws/src/livox_ros_driver2/config/MID360_config.json`：配置为 `192.168.123.164`（**PC2**）→ **不匹配！**

### 4.3 RealSense D435i（只读实流 + `run_real.sh ground`）
- `pipe.start = 170.3 ms`，首帧就绪总耗时 **`726.9 ms`**（符合 `ISS-02` 的 2000 ms 首帧等待假设）
- 对齐 RGB-D（`640×480` → `424×240`）：**`30.12 fps`**，`p95_dt = 36.9 ms`，`align_mean = 2.52 ms`，`align_p95 = 4.21 ms`
- `depth_scale = 0.0010000000474974513`
- **真实内参** vs **代码假设（`from_fovy(424, 240, 58.0)`）**：
  - 真实：`fx=211.98`, `fy=211.98`, `cx=211.44`, `cy=118.64`（`brown_conrady`, coeffs 全 `0.0`）
  - 假设：`fx=216.49`, `fy=216.49`, `cx=211.50`, `cy=119.50`（**`fx/fy` 偏大 `4.51 px` ≈ `2.1%`**）
- 传感器参数：`emitter_enabled=1.0`，`laser_power=150.0`（范围 `0–360`），`enable_auto_exposure=1.0`，`exposure=8500.0`，`gain=16.0`，`visual_preset=0.0`
- **原始深度分布**：`shape=(240, 424)`，非零像素 `8692/101760 (8.54%)`，`[0.25, 2.4] m` 占比仅 **`0.30%`**；非零值 `min=0.089 m`、`p5=0.092 m`、`med=0.095 m`、`p95=65.535 m`、`max=65.535 m`
- **RGB 像素统计**：`mean=[6.5, 60.6, 121.2]`，`std=77.1`
- **`run_real.sh ground --net_if eth0` 结果**：`valid=false`, `num_inliers=0`, `fk_floor_z_in_g_torso=-0.805 m`, `tilt_error_deg=999.0` → `EXIT_GROUND=1`（现场大概率镜头前约 `9.5 cm` 处存在遮挡物/支架/蓝色表面或朝向异常，需现场目视确认镜头视角后再复测地面标定）。

---

## 五、本地部署代码 vs 真机差距清单（Gap Matrix）

### P0 阻塞项（不修复禁止任何实机上电动作）

| 编号 | 差距描述 | 本地代码位置 | 真机证据 / 风险 | 建议修复 |
| :--- | :--- | :--- | :--- | :--- |
| **P0-1** | **末端执行器与头部传感器硬件不一致** | `sim2real/configs/g1edu_u2_ppo_onboard.yaml:14`（`rubber_hand`, 170g）；`scripts/sim2real/kinematics_np.py` 双掌 FK | 真机当前挂载并运行 **BrainCo Revo2 灵巧手（RS-485 `1a86:55ec`）+ Orbbec Gemini 335 + 双腕相机**（`g1_onboard_server.py --hands-only --tri-cameras`）；灵巧手质量、惯量、抓持几何及碰撞体均与训练 URDF 不符 | 实机起控前确认换回官方橡胶手并停用 `g1_onboard_server.py`；或按灵巧手重新建 URDF/动力学/策略 |
| **P0-2** | **Mid-360 UDP 目的 IP 指向 PC1（`ISS-12`）** | `scripts/sim2real/real_localization.py:59-63`；`g1edu_u2_ppo_onboard.yaml:43` | `g1_mid360_status.py` 实测 `pointcloud_destination` 和 `imu_destination` 均为 **`192.168.123.161`**（PC1），而 PC2 `livox_ros_driver2` 配置为 `192.168.123.164` | 将 Mid-360 目的 IP 改至 PC2 `192.168.123.164`（确认不影响 PC1 其他功能），或用 Livox 配置工具核验后复测 `/livox/lidar` 与 `/livox/imu` |
| **P0-3** | **`emit_g1_fastlio_config_yaml` 缺失 `timestamp_unit: 3`（NS）且默认 `--odom_frame lidar` 错误** | `scripts/sim2real/fastlio_udp_bridge.py:97-101`（缺少 `timestamp_unit` 与 `scan_rate`）；`:201`（`default="lidar"`） | 真机 `~/fusion_ros2_ws/src/FAST_LIO/src/preprocess.h:21-27` 定义 `US=2, NS=3`；`laserMapping.cpp:826` 默认 `US=2`，真机 `mid360.yaml` 设 `timestamp_unit: 3`；漏写将导致 **1000× 点云时间戳畸变**！且 `laserMapping.cpp:618` 发布 `state_point.pos`（`imu` 系），而非 `pos_lid` | 在 `emit_g1_fastlio_config_yaml` 显式写入 `timestamp_unit: 3`、`scan_rate: 10`、`pcd_save.pcd_save_en: false`；并将 `--odom_frame` 默认值或文档强制改为 `imu`（避免直接运行默认参数出错） |
| **P0-4** | **LowCmd 交接协议与真机安全基线（`user_ctrl_runner.py`）存在多处缺口** | `g1edu_u2_ppo_onboard.yaml:17`（默认 `classic_rt_lowcmd`）；`scripts/sim2real/deploy_g1_onboard.py:604-625` | 真机当前处于 `ai` 模式（FSM `4`），`rt/lowcmd` 被原厂以 ~500+ Hz 占用；在 `userctrl_7110` 分支中：1) 先调 `API 7110` **后**才创建 `rt/user_lowcmd` publisher 与发纯阻尼待命帧；2) 未校验 `GetFsmId() == 1000`；3) 未监控 `wireless_remote`（`L2+B = 0x0220`）；4) 未检查 `motor_state[i].motorstate != 0` 硬件故障位；5) 退出/故障时未调用 `API 7111`（`SwitchToInternalCtrl(PASSIVE)`） | 对齐真机 `~/g1-bringup/user_ctrl_runner.py`：先在 `rt/user_lowcmd` 预发纯阻尼帧 → 确认 `FSM == 1000` 后进入 ACTIVE → 每帧监控 `L2+B` 与 `motorstate` 故障位 → 故障/退出时异步触发 `API 7111` 切回 PASSIVE；确认默认协议是否改为 `userctrl_7110` |
| **P0-5** | **`run_real.sh check` 在 `dry_auto.npz` 第 45 步崩溃，无法生成 `orin_pass.json`** | `scripts/sim2real/orin_check.py:162,175-178`；`scripts/sim2real/deploy_g1_onboard.py:679-685` | 新模型 `23e0fc1` 在 `--dry_run` 无重力/无接触积分器（仅一阶低通追赶目标角）中，第 45 步腿部 FK 跌破 `0.36 m`（`0.343 m`），触发 `SafetyGuard` 熔断，`offline_screen_pass=false`，`real_test.py:166` 因此拒绝启动任何实机测试 | 区分“验证 `SafetyGuard` 熔断逻辑”与“开环策略运动学回放”：在 `dry_run` 无物理引擎下校验通信/时延/数值有限性（或使用固定站立观测流/放宽 dry_run 的 `allow_ground_checks` 仅限离线验证），**严禁放宽真机 `SafetyGuard` 的 `0.36 m` 阈值** |

### P1 高优项（实机调试前必须解决）

| 编号 | 差距描述 | 本地代码位置 | 真机证据 / 风险 | 建议修复 |
| :--- | :--- | :--- | :--- | :--- |
| **P1-1** | **`run_real.sh` 写死系统 `python3` 且未 source ROS2 Foxy 环境** | `run_real.sh:6-9` | 默认 `PATH` 执行 `bash run_real.sh check` 直接报错 `Missing unitree_sdk2py in the current environment`；且 `localization` 子命令不会自动 source `/opt/ros/foxy/setup.bash` 与 `~/fusion_ros2_ws/install/setup.bash` | 支持 `PYTHON="${PYTHON:-$HOME/fusion-venv/bin/python}"`；在 `localization` 分支自动 source ROS2 Foxy 及 `fusion_ros2_ws` 并设 `ROS_DOMAIN_ID=42` |
| **P1-2** | **Windows 下生成的 `.tar.gz.sha256` 含 CRLF** | `scripts/sim2real/pack_g1_runner.py:115` | 在 Ubuntu 上执行 `sha256sum -c sugar-g1-runner.tar.gz.sha256` 失败：`'sugar-g1-runner.tar.gz'$'\r': No such file or directory`（包内 `SHA256SUMS` 与 `.sh` 为 LF，正常） | `sha_file.write_text(..., encoding="utf-8", newline="\n")` |
| **P1-3** | **Orin NX 主机调优与 CPU 资源争用** | `orin_check.py:19-41`（已有告警） | 实测 `scaling_governor=schedutil`、`net.core.rmem_max=212992`（仅 208 KB），且 PID `11812` 占 `~160%` CPU，导致 `dry-hanging` P99 升至 `6.48 ms`（超 5 ms 门限），`synthetic_depth` max 达 `11.80 ms`（距 12 ms 仅差 `0.20 ms`） | 实测前执行 `sudo jetson_clocks`、调大 `net.core.rmem_max=26214400`，并确认停用无关视觉服务 `g1_onboard_server.py` |
| **P1-4** | **`orin_check.py` 不支持断点续编部分缺失的 TRT 引擎** | `scripts/sim2real/orin_check.py:65-68` | `if not any(e.exists() for e in engines):` —— 若前次编译中断仅生成了 `obs_encoder`，重跑会直接报 `Incomplete TensorRT build. Rebuild in a fresh bundle.`，浪费已有引擎 | 改为 `if not all(e.is_file() and e.stat().st_size for e in engines):` 并让 `build_trt85_engines.sh` 按需跳过已存在引擎、启用 `--timingCacheFile` |
| **P1-5** | **D435i 现场遮挡 / 深度有效率极低 & 外参未标定** | `sim2real/configs/g1edu_u2_ppo_onboard.yaml:40-41` | `calib_delta_rpy_deg` / `calib_delta_xyz_m` 仍为 `[0,0,0]`；现场 D435i 深度 `med=0.095 m`、`[0.25,2.4] m` 仅 `0.30%`，`ground` 内点为 `0`；另实时内参 `fx=fy=211.98`（与假设 `216.49` 差 `2.1%`） | 目视检查 D435i 镜头前 `9.5 cm` 处是否被 Orbbec 支架/护罩/物体遮挡；在空旷平地静站后复跑 `run_real.sh ground` 并回填 `calib_delta_rpy_deg` |

### P2 中低优与配置卫生项

| 编号 | 差距描述 | 本地代码位置 | 说明与建议 |
| :--- | :--- | :--- | :--- |
| **P2-1** | **配置与导出模型元数据漂移** | `sim2real/configs/g1edu_u2_ppo_onboard.yaml:6-7` vs `sim2real/exports/v6.0_onboard/tracker_meta.json:2` | YAML 仍写着 `logs/ppo/8679315/.../model_5000.pt` 与 `epoch=250.ckpt`，实际打包的 ONNX 导出自 `logs/ppo/23e0fc1/stage2_tracker/model_9999.pt`；同时存在旧版 `g1edu_u2_v6_onboard.yaml`（`opset_version: 17`, `generator_interval_steps: 20`, 无 `lowcmd_protocol`），易混淆 |
| **P2-2** | **YOLOE TRT 编译耗时过长（12.15 min）且收益仅 `3 ms`** | `sim2real/exports/v6.0_onboard/build_trt85_engines.sh:15-23` | `yoloe-11s-seg.onnx` 仅在启动抓取前用一次；ORT CPU 中位 `18.84 ms`（`init 4.66 s`），TRT FP16 中位 `15.83 ms`（`init 145 ms`），但首次 `trtexec` 编译耗时 `728.9 s`。建议默认可选或加 `--timingCacheFile` |
| **P2-3** | **`probe-ctrl` 输出重复打印 JSON** | `scripts/sim2real/deploy_g1_onboard.py:1080-1083` + `scripts/sim2real/real_test.py:176-177` | `app.main()` 打印一次，`real_test.py` 调 `write_report()` 又打印一次 |
| **P2-4** | **`cyclonedds.xml` 默认 `Domain Id="any"`** | G1 `~/cyclonedds_ws/cyclonedds.xml` | 虽 `fastlio_udp_bridge.py` 已拦截 `ROS_DOMAIN_ID=0`，建议启动 `localization` 时同时检查 `CYCLONEDDS_URI` 与 `ROS_LOCALHOST_ONLY` / `ROS_DOMAIN_ID=42`，避免跨进程 DDS 互扰 |

---

## 六、上机前建议修复顺序（Pre-Flight Checklist）

1. **硬件与现场确认**：
   - 确认末端是否换回官方橡胶手（`rubber_hand`, 170g）；确认停用 `g1_onboard_server.py`（PID `11812`）。
   - 检查 D435i 镜头前 `~9.5 cm` 是否存在遮挡物，并在空旷平地准备静站标定。
   - 将 Livox Mid-360 点云/IMU 目的 IP 确认调整至 PC2 `192.168.123.164`（注意保留回退记录）。
2. **代码修复（最小改动闭环）**：
   - 修复 `pack_g1_runner.py:115`（`newline="\n"`）。
   - 修复 `run_real.sh`（默认优先使用 `~/fusion-venv/bin/python`，`localization` 自动 source ROS2 Foxy 与 `fusion_ros2_ws`）。
   - 修复 `fastlio_udp_bridge.py`（补齐 `timestamp_unit: 3`、`scan_rate: 10`、`pcd_save_en: false`，默认 `odom_frame=imu`）。
   - 修复 `orin_check.py`（缺失引擎逐个编译 + 解决 `dry_auto.npz` 开环积分误触发 `pelvis_collapse_fk`）。
   - 对齐 `deploy_g1_onboard.py` 的 `userctrl_7110` 状态机与真机 `user_ctrl_runner.py`（预发阻尼 → `FSM==1000` → `L2+B` & `motorstate` 监控 → `API 7111` 退出恢复）。
   - 同步 `g1edu_u2_ppo_onboard.yaml` 中的模型来源路径与实测 `calib_delta_rpy_deg`。
3. **Orin NX 主机与分阶段重测**：
   - 执行 `sudo jetson_clocks` 与 `sudo sysctl -w net.core.rmem_max=26214400`。
   - 依次通过：`run_real.sh check`（产生 `orin_pass.json`）→ `run_real.sh ground` → `run_real.sh vision` → `run_real.sh localization --odom_frame imu` + `run_real.sh udp` → 吊装 `hanging` → `stand` → `stand-vision` → `carry`。
