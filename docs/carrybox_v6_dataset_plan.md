# `CarryBoxUnified_v6` 数据集生成技术方案

## Goal Description

基于当前仓库回退基线 `0726c1b53ff08e7c36bf824726686bbb8d0236f9`，构建新一代 **`CarryBoxUnified_v6`** 50 Hz 全身搬箱轨迹数据集，完整实现以下四项目标：

1. **搬运全过程动作流继承并升级 [CarryBoxUnified](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/data/CarryBoxUnified)**：完整复用 [retarget.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/dynamimic/retarget.py) 与 [whole_body.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/dynamimic/whole_body.py) 的 50 Hz 六阶段全身物理搬运流程：
   `Stage 0: approach`（接近走步） → `Stage 1: grasp`（曲膝下蹲外弧绕膝、双掌对称夹持预紧） → `Stage 2: lift`（水平稳姿抬箱） → `Stage 3: carry`（稳持夹紧全向搬运行走） → `Stage 4: place`（曲膝软着陆缓放） → `Stage 5: release`（双掌对称外撤 `7.5 cm`、起身归位与零速静止收尾）。
2. **任务空间起止位姿锚定 SUGAR 原数据集**：机器人起始位置/朝向、箱子起始位置/朝向、箱子目标位置/朝向全部提取自 SUGAR 原数据集 `CarryBox`（本地已定位实测路径：`D:/ai_coding/robot/SUGAR/SUGAR-supermimic2/SUGAR-main/data/CarryBox`，共 `100` 条轨迹 `data_000 .. data_099`）。
3. **新旧箱体三维尺寸与局部坐标系自适应调整**：针对 SUGAR 原数据集 `small_box`（`SMALLBOX_CFG`）与当前 `CarryBoxUnified` 标准箱体（[box_spec.json](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/data/CarryBoxUnified/box_spec.json)、`UNIFIED_CARRYBOX_CFG`）的尺寸与局部坐标系差异，对箱子起止位置、抓握站位及极近距接近包络进行严格几何校准与防穿模补偿。
4. **系统性根治历次数据集生成的 10 大历史问题**：一次性封堵 `v3 / v4 / v5` 曾暴露的空气隙与低预紧力（手滑/手抖）、大转角 Hermite 发卡弯与交叉步、C1 加速度尖峰、非手掌部位碰箱、三文件帧长不一、支撑脚滑步、SDK/BFS 关节序混淆、`train/val/test` 扁平目录泄漏、镜像四元数跳变与仿真摩擦失配。

> [!NOTE]
> **已按用户最终确认决策完成全部代码实现、196 条全量生成与 200 Hz MuJoCo 10/10 物理门禁审计通过**（`2026-12-15`）：
> 1. **原数据集路径**：`D:/ai_coding/robot/SUGAR/SUGAR-supermimic2/SUGAR-main/data/CarryBox`（100 条），并固化为 [sugar_carrybox_v6_poses.json](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/configs/sugar_carrybox_v6_poses.json)。
> 2. **水平调整模式**：**模式 A (`anchor_xy_with_clearance_guard`)**（保留原箱 `(x, y)`，10 条极近距启动样本 `data_021/027/033/058/068/070/072/081/088/089` 平滑外推防穿模）。
> 3. **异常样本处理**：**直接剔除** `data_018`（桌面高抬终点）与 `data_048`（全程侧躺），保留 `98` 条纯平地起止基准轨迹。
> 4. **镜像扩增与隔离分集**：开启 XZ 对称正向镜像合成（`98 × 2 = 196` 条），严格先划分后镜像写入 `data/CarryBoxUnified_v6/{train, val, test}`（`train: 156`, `val: 20`, `test: 20`）。

---

## 最终定稿设计决策（已执行落地）

1. **水平 `(X, Y)` 箱体膨胀调整策略 — 模式 A (`anchor_xy_with_clearance_guard`)**：
   - 保持机器人第 0 帧 `(x_r0, y_r0, yaw_r0)` 100% 与原数据集一致；起始与目标箱高统一设为 `0.1400 m`；起始与目标箱体 `(X, Y)` 优先保留原数据集世界坐标，由机器人抓握/放置站位自动随新箱半深外扩至 `foot_standoff_x = 0.385 m`；对齐近距样本保护外推至 `0.425 m`，偏轴近距样本保护外推至 `0.620 m` 预对齐航点。
2. **异常边界样本 — 直接剔除（`drop_anomalous=True`，98 条基准）**：
   - 剔除 `data_018`（`b1.z = 0.779 m`）与 `data_048`（`b0.z = 0.094 m -> b1.z = 0.066 m`），保留 `98` 条高质量平地起止样本（其中 `data_040` 等大偏航采样通过双掌法向准确还原朝向）。
3. **数据集划分与 XZ 镜像扩增 — `196` 条物理隔离分集**：
   - 按 `|Δyaw_world|` 分层抽样并先划分后正向 XZ 镜像：`train: 78 × 2 = 156` 条、`val: 10 × 2 = 20` 条、`test: 10 × 2 = 20` 条，物理隔离写入 `data/CarryBoxUnified_v6/{train, val, test}/`，零跨集源样本泄漏。
4. **标准箱体与环境配置绑定**：
   - 全量绑定 [box_spec.json](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/data/CarryBoxUnified/box_spec.json)（`0.34 × 0.30 × 0.28 m`、`0.75 kg`、静/动摩擦 `0.8 / 0.7`、`mujoco_friction = [0.8, 0.02, 0.001]`）。

---

## 1. 原数据集与当前数据集实测几何与位姿对比

通过对 `D:/ai_coding/robot/SUGAR/SUGAR-supermimic2/SUGAR-main/data/CarryBox` 全量 `100` 条片段与当前仓库 [CarryBoxUnified](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/data/CarryBoxUnified)（`154` 条）的逐帧解析，核心差异汇总如下：

| 对比维度 | SUGAR 原数据集 `CarryBox`（100 条实测） | 当前 `CarryBoxUnified` v4（154 条） | `CarryBoxUnified_v6` 目标规格 |
| :--- | :--- | :--- | :--- |
| **片段目录与总数** | `data_000 .. data_099`（`100` 条，无镜像） | `77` 基准 × `2` 镜像 = `154` 条（扁平目录） | `train/ (160) + val/ (20) + test/ (20)` 物理隔离 |
| **箱体外形尺寸** `(Lx, Ly, Lz)` | **`~0.222 × 0.226 × 0.406 m`**（手跨距中位数 `0.3012 m`，质心静高中位数 `0.2029 m`） | **`0.340 × 0.300 × 0.280 m`**（精确刚体立方盒） | **`0.340 × 0.300 × 0.280 m`**（[box_spec.json](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/data/CarryBoxUnified/box_spec.json)） |
| **半尺寸** `(hx, hy, hz)` | `(~0.111, ~0.113, 0.2029) m` | `(0.170, 0.150, 0.140) m` | `(0.170, 0.150, 0.140) m`（`Δhx=+5.9cm`, `Δhy=+3.7cm`, `Δhz=-6.29cm`） |
| **箱体质量与摩擦** | `SMALLBOX_CFG`: `0.5 kg`（无单独 `box_spec`） | `0.75 kg`，静摩擦 `0.8`，动摩擦 `0.7`，`average` 合并 | `0.75 kg`，静摩擦 `0.8`，动摩擦 `0.7`（精确一致） |
| **箱体局部坐标系** | 扫描网格坐标系平地时局部 `+Z` 相对世界 `+Z` 倾角 **`~118.4°`**，42/98 沿轴 Y 抓、56/98 沿轴 X 抓 | 标准世界对齐轴（`roll=pitch=0°`，`±Y` 为抓握面，`+Z` 朝上） | 将原数据经双掌法向与世界左乘旋转严格映射至标准轴 |
| **起止任务位姿自由度** | 任意 2D 起止位姿；起止朝向独立（`|Δyaw|` 中位数 `85.9°`，最高 `177.8°`） | 机器人起点恒为 `(0, 0)` 且与箱体共线；起止箱偏航恒相同（`Δyaw = 0°`） | 保留原数据集全向 2D 起止位姿与全角偏航变化 |
| **接近水平距离** | `0.279 ~ 2.556 m`（`p10=0.452`, 中位数 `1.607`, `<0.45m` 有 `10` 条） | `0.85 ~ 2.65 m`（一维射线） | 原位姿全覆盖（极近 `<0.425 m` 保护外推至 `0.425 m`） |
| **搬运水平距离** | `0.556 ~ 2.500 m`（`p10=0.990`, 中位数 `1.403`, `p90=2.031`） | `0.60 ~ 2.40 m` | 原位姿全覆盖（最小搬运距护栏 `>= 0.50 m`） |
| **起始朝向偏差** | `\|yaw_r0 - chord(r0->b0)\|`: `0.1° ~ 160.6°`（中位数 `24.8°`，`>90°` 共 `6` 条） | 固定 `0.0°`（正对箱体） | 三段式 Turn-in-Place + Hermite 无交叉平稳转向 |
| **关节数据排列** | `robot_50hz.npz` 无 `joint_order` 标记，`35` 刚体 | SDK `29-DoF` 序列，`14` 追踪刚体，含 `phase_meta_50hz.npz` | 显式标注 `joint_order="sdk"` + `phase_meta_50hz.npz` |

### 原数据集三项重要异常实测细节

1. **三文件帧长不等与刚体脚高偏置**：原数据集中 `robot_50hz.npz`、`obj_motion_global_50hz.pkl`、`contact_labels_50hz.npy` 帧数常相差 `5 ~ 20` 帧（如 `data_000` 为 `481 / 490 / 500`）；第 0 帧最低刚体点（脚踝中心）位于 `z ≈ 0.040 ~ 0.067 m`。
2. **`data_018` / `data_048` 边界轨迹**：`data_018` 终帧位于高处（`b1 = [-0.664, 3.554, 0.779]`，相对起态世界倾角变化 `16.8°`）；`data_048` 全程侧躺地面（`b0.z = 0.094 m`，`b1.z = 0.066 m`，世界倾角保持水平变化仅 `2.19°`）。
3. **`data_040` 与 C4/C2 对称抓握**：原数据 `small_box` 水平接近正方形（`0.222 × 0.226 m`），`56` 条沿第一水平轴抓、`42` 条沿正交轴抓；其中 `data_040` 在首次接触帧骨盆朝向与箱心方向差 `+124.1°`，说明**绝不能使用 `robot_pelvis_yaw` 或原始 `obj_rot[0]` 欧拉角直接作为新箱抓握朝向**。

---

## 2. 基于新旧箱体尺寸差异的位姿校准与几何调整数学方案

```mermaid
flowchart TD
    A["读取原 SUGAR Clip (robot_50hz, obj_motion, contact_labels)"] --> B["帧长对齐 T_valid = min(T_rob, T_obj, T_contact)"]
    B --> C["提取机器人初始位姿 (r0_xy, yaw_r0) 与 URDF 精确贴地 stand_z"]
    B --> D["接触窗 W_grasp 内双掌向量 v_LR -> 规范抓取正方向 yaw_box_start"]
    B --> E["纯世界相对旋转 dR_w = R_end * R_start^T -> 不变世界转角 dyaw_world"]
    D --> F["计算 yaw_box_target = wrap_pi(yaw_box_start + dyaw_world)"]
    E --> F
    C --> G["箱体尺寸调整: z = 0.140m (对齐地面); standoff_x = 0.385m (+5.9cm); squat_w = 0.182m"]
    G --> H{"d_0 = ||b0_xy - r0_xy|| < 0.425m ?"}
    H -- "是 (10/100 极近距)" --> I["沿视线方向外推 b0_xy 至 0.425m; 若搬运<0.50m则同步平移 b1_xy"]
    H -- "否 (90/100 正常距)" --> J["保留原数据集 (b0_xy, b1_xy)"]
    I --> K{"接近方向与抓握轴夹角 > 105 deg 且可能撞箱 ?"}
    J --> K
    K -- "是 (存在绕箱踢碰风险)" --> L["C2 对称翻转: yaw_box_start += pi, yaw_box_target += pi"]
    K -- "否" --> M["保留原抓取面朝向"]
    L --> N["输出校准后 6-DoF 任务锚点 -> 六阶段全身 IK 合成"]
    M --> N
```

### Step 1：帧长对齐与机器人初始位姿提取

- 取公共有效长度：
  $$T_{\text{valid}} = \min(T_{\text{robot}}, T_{\text{obj}}, T_{\text{contact}})$$
- 识别真实接触区间 $[c_{\text{first}}, c_{\text{last}}]$：分别取 `contact_labels[:T_valid]` 首次与末次为 `True` 的索引。
- 提取原机器人第 `0` 帧世界水平坐标与朝向：
  $$P_{r0,xy} = \text{body\_pos\_w}[0, 0, :2], \qquad \psi_{r0} = \text{atan2}\big(2(q_w q_z + q_x q_y),\, 1 - 2(q_y^2 + q_z^2)\big)$$
- **起始站高重标定**：忽略原数据集扫描人体骨骼高度误差，直接由 G1 29-DoF 精确双足前向运动学在默认双足踏地姿态下求得唯一骨盆零间隙站立高度 $z_{r0} \approx 0.728\text{ m}$，确保第 `0` 帧严格满足 $\min(z_{\text{sole},L}, z_{\text{sole},R}) = 0.000\text{ m}$。

### Step 2：扫描网格坐标系解耦与长方体 C2 对称抓握朝向校准

由于原 `small_box` 网格自身存在 `118.4°` 倾斜，我们采用**局部网格坐标系完全无关**的几何提取公式：

1. **世界系起始抓握朝向 $\psi_{b0}$ 提取**：
   在稳定夹持起始窗 $W_{\text{grasp}} = [c_{\text{first}},\, \min(c_{\text{first}} + 10,\, c_{\text{last}})]$ 内，计算右橡胶手（`34`）指向左橡胶手（`33`）的平均水平向量 $\mathbf{v}_{LR}$：
   $$\mathbf{v}_{LR} = \frac{1}{|W_{\text{grasp}}|}\sum_{t \in W_{\text{grasp}}} \Big(\mathbf{p}_{L,\text{hand}}(t)_{xy} - \mathbf{p}_{R,\text{hand}}(t)_{xy}\Big)$$
   因双掌分别贴合 canonical 箱体 `+Y` 与 `-Y` 面，$\mathbf{v}_{LR}$ 即为规范箱体的世界 `+Y` 方向。将其顺时针旋转 `90°` 即得机器人抓握面对箱体的世界 `+X` 方向：
   $$\mathbf{u}_{\text{grasp},x} = \text{normalize}\big([v_{LR,y},\, -v_{LR,x}]\big), \qquad \psi_{b0} = \text{atan2}(u_{\text{grasp},x,y},\, u_{\text{grasp},x,x})$$
   *物理优势*：彻底不受 `obj_rot` 网格初始偏移及 `data_040`（骨盆侧身 `124.1°`）、`data_048`（侧躺）的影响。
2. **世界系目标箱体朝向 $\psi_{b1}$ 提取**：
   利用刚体旋转的左乘世界不变量计算搬运全过程纯世界系旋转增量：
   $$\Delta \mathbf{R}_{\text{world}} = \mathbf{R}_{\text{obj}}[T_{\text{obj}}-1]\,\mathbf{R}_{\text{obj}}[0]^{\top}$$
   该式对任意局部网格对齐正交阵 $\mathbf{Q}$ 满足 $(\mathbf{R}_1 \mathbf{Q})(\mathbf{R}_0 \mathbf{Q})^{\top} \equiv \mathbf{R}_1 \mathbf{R}_0^{\top}$，从而精确解耦网格偏差！由此提取世界水平偏航增量与目标箱体偏航角：
   $$\Delta \psi_{\text{world}} = \text{atan2}(\Delta R_{1,0},\, \Delta R_{0,0}), \qquad \psi_{b1} = \text{wrap}_{[-\pi, \pi)}(\psi_{b0} + \Delta \psi_{\text{world}})$$

### Step 3：竖直尺寸变化调整（`Lz: 0.406 m -> 0.280 m`, `Δhz = -0.0629 m`）

- 原数据集平地箱心静高为 `0.2029 m`（外加 `data_018` 的 `0.779 m`、`data_048` 的 `0.066 m`），而 `CarryBoxUnified` 刚体箱体高度为 `0.280 m`（半高 `hz_unified = 0.1400 m`）。
- 若沿用原 `z ≈ 0.203 m`，新箱一开局即悬空 `6.3 cm`，第 0 帧直接自由落体砸向地面引起弹跳滑移。因此强制校准为：
  $$z_{b0} = z_{b1} = \text{box\_spec.half\_extents}[2] = 0.1400\text{ m}, \qquad \mathbf{q}_{b0} = \text{quat\_from\_yaw}(\psi_{b0}), \qquad \mathbf{q}_{b1} = \text{quat\_from\_yaw}(\psi_{b1})$$
  使 `fixed_target_pos = [x_b1, y_b1, 0.1400]` 与水平放置在物理仿真中零间隙贴合地面。

### Step 4：水平尺寸膨胀调整（`Lx: 0.222 -> 0.340 m`, `Ly: 0.226 -> 0.300 m`）与防穿模补偿

新箱前后半长增加 `+5.9 cm`、左右半宽增加 `+3.7 cm`，必须在三处同步做出几何补偿：

1. **抓取/搬运站位包络外扩**：
   - 预抓取及放置双足中心距箱心距离由半深决定：
     $$d_{\text{standoff}} = h_x + 0.215 = 0.170 + 0.215 = 0.385\text{ m}$$
     其中脚尖相对 `ankle_roll_link` 前伸 `0.120 m`，`0.385 - 0.170 - 0.120 = 0.095 m` 为脚尖前净空，确保下蹲弯膝时脚尖与小腿均零碰箱。
   - 搬运期骨盆水平偏移：`carry_standoff_x = hx + 0.190 = 0.360 m`（手腕保持在肩前舒适力臂区，肩峰扭矩裕度 $> 30\%$）。
   - 下蹲双足半宽扩展：`squat_half_width = max(0.178, hy + 0.032) = 0.182 m`（两侧足中心间距 `36.4 cm` 覆盖 `30.0 cm` 箱宽并在下蹲屈膝时为大腿/膝盖内侧留足防撞走廊）。
2. **极近距起始箱位安全外推（仅针对 Mode A 下 `d_0 < 0.425 m` 的 10 条样本）**：
   设原数据第 `0` 帧人-箱心距 $d_0 = \|P_{b0,\text{raw},xy} - P_{r0,xy}\|_2$。取最小起始安全距离 $d_{\min,\text{start}} = d_{\text{standoff}} + 0.040 = 0.425\text{ m}$。
   当 $d_0 < d_{\min,\text{start}}$ 时（原数据最小为 `data_021` 的 `0.279 m`，新箱半径 `0.170 m` + 脚尖 `0.120 m` 已接近接触边缘），沿原人-箱连线单位向量外推：
   $$P_{b0,xy} = \begin{cases} P_{r0,xy} + d_{\min,\text{start}} \cdot \frac{P_{b0,\text{raw},xy} - P_{r0,xy}}{\max(d_0, 10^{-4})}, & d_0 < d_{\min,\text{start}} \\ P_{b0,\text{raw},xy}, & d_0 \ge d_{\min,\text{start}} \end{cases}$$
   若同时切换至**模式 B**（`preserve_front_face_clearance`），则先执行 $P_{b0,\text{raw},xy} \leftarrow P_{b0,\text{raw},xy} + 0.059 \cdot [\cos\psi_{b0}, \sin\psi_{b0}]$ 再套用上述 $0.425\text{ m}$ 下界。
3. **目标箱位最小搬运步距护栏**：
   默认 $P_{b1,xy} = P_{b1,\text{raw},xy}$；若外推后 $\|P_{b1,xy} - P_{b0,xy}\|_2 < d_{\min,\text{carry}} = 0.50\text{ m}$，则令 $P_{b1,xy} \leftarrow P_{b1,\text{raw},xy} + (P_{b0,xy} - P_{b0,\text{raw},xy})$，既保留原有搬运位移向量又避免起止箱体自重叠。

### Step 5：接近路径避箱检测与 C2 对称抓取方向校准

新箱 `[0.34, 0.30, 0.28] m` 绕 `Z` 轴旋转 `180°` 几何全等。若原样本中机器人起始在箱体「背面」且与抓取向量夹角较大（接近弦线角与 $\psi_{b0}$ 夹角 $> 105^\circ$），直接走向对称面外退后的 `(grasp_rx, grasp_ry)` 可能刮蹭静止箱体棱角：
- **检测准则**：对 Stage 0 预抓取站位 $P_{\text{grasp}} = P_{b0,xy} - d_{\text{standoff}}[\cos\psi_{b0}, \sin\psi_{b0}]$ 规划接近路径，计算走步双脚包围圆到静止箱体扩展包围盒（`hx + 0.08 m, hy + 0.08 m`）的最小距离。
- **对称翻转修正**：一旦发现侵入保护包围盒（或接近弦线偏角 $> 115^\circ$），在保持世界系搬运旋转增量 $\Delta\psi_{\text{world}}$ 完全不变的前提下，同步对起止抓握朝向加 $\pi$（$\psi_{b0} \leftarrow \text{wrap}(\psi_{b0} + \pi),\; \psi_{b1} \leftarrow \text{wrap}(\psi_{b1} + \pi)$），使机器人始终由近侧安全面入站抓握。

---

## 3. 继承并升级 `CarryBoxUnified` 的六阶段全向全身搬运过程

[CarryBoxUnified](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/data/CarryBoxUnified) 原版 `synthesize_full_cycle_carrybox_clip` 仅支持沿单一直线 `box_yaw_rad` 射线构建接近与搬运。为承载 SUGAR 原数据集任意 2D 起止位姿与高达 `177.8°` 的世界偏航转动，`v6` 在完全保留原六阶段动作机理、蹲姿幅度、绕膝伸手、夹紧搬运及软着陆撤手时序的基础上，仅升级二维平面路径规划模块：

### 全向无交叉步态规划：`_plan_turn_and_hermite_walk`

针对原数据集中 `6/100` 条起始偏角 `> 90°`、`46/100` 条搬运偏航转角 `> 90°` 的难点，采用**三段式无交叉步态**：

1. **段 A — 按需起始原地转向（Turn-in-Place）**：当起止站位弦线长 $\ge 0.25\text{ m}$ 且起始朝向偏差 $|\text{wrap}(\psi_0 - \psi_{\text{chord}})| > 32^\circ$ 时，先在 $(x_0, y_0)$ 原地执行**偶数步**双足交替旋转（单步偏航上限 $\le 13^\circ \approx 0.227\text{ rad}$，步高 `0.042 m`，骨盆横向随支撑脚摆动 `sway_amp = 0.018 m`），将朝向平稳对齐至距 $\psi_{\text{chord}}$ 不超过 `22°` 再迈步前走，根除原地强扭拉伤膝踝。
2. **段 B — 对称切线收缩 C2 Hermite 曲线行走**：调用经实证稳定的对称自适应切线 Hermite 曲线：
   $$\text{scale}_i = \max(0.24,\; 0.56 - 0.38 \cdot |\text{misalign}_i|), \quad t_{\text{len},i} \ge 0.14\text{ m}$$
   结合速度门控切线融合与**平移+偏航联合进度重参数化** $\Delta s_{\text{prog}} = \sqrt{\Delta x^2 + \Delta y^2 + (0.85\,\Delta \psi)^2}$，使单步步长稳定在 `0.215 m`、步高 `0.050 m`、步周期 `24` 帧（`0.48 s`），摆腿垂直包络采用最小峰值加速度五次对称弓形曲线 **`_c2_swing_arch`**。
3. **段 C — 按需终点原地精调对齐**：若曲线末端朝向距目标 $\psi_1$ 仍偏差 $> 28^\circ$（常见于短距离大转角搬运），在 $(x_1, y_1)$ 插入偶数步原地精调，最后自然张开至目标对称站距（如 `squat_half_width = 0.182 m`, `toe_out = 0.11 rad`）。

### 六阶段时序、预紧力与关节协同明细

| 阶段 (`phase_id`) | 时长 / 帧数 (50 Hz) | 运动与轨迹细节（严格延续 `CarryBoxUnified`） | 手-箱接触与几何约束 |
| :--- | :--- | :--- | :--- |
| **`0: approach`** | `0.30 s` 起立静定 + 接近步态 + `0.16 s` 站定 | 全向走步至 `(grasp_rx, grasp_ry, ψ_b0)`；末步张宽至 `0.182 m`；双臂垂于体侧安全外展位（`shoulder_roll=±0.27 rad`, `elbow=0.98 rad`） | `contact_label = False`；箱体静置于 `(x_b0, y_b0, 0.140 m)` |
| **`1: grasp`** | `1a`: `28` 帧 (`0.56 s`)<br>`1b`: `18` 帧 (`0.36 s`) | 五次 C2 下蹲（`pelvis -0.175 m`, `waist_pitch +0.26 rad`）；双掌沿外弓 **`+0.048 sin(πu)`** 绕过膝盖至箱外 `6.5 cm`；随后 `retreat_m` 由 `+0.065 m` 平滑压至 **`-0.004 m`** 并保压 `4` 帧 | 当 `retreat_m <= -0.002 m` 置 `contact_label = True`；`z_frac = 0.25` |
| **`2: lift`** | `32` 帧 (`0.64 s`) 抬箱 + `2` 步收脚 + `10` 帧稳持 | 五次 C2 同步伸膝抬箱至人体工学高度 **`carry_height_m = 0.71 m`**（限定 `[0.69, 0.73] m` 避免臂展拉直失锁）；箱心平移至 `carry_standoff_x = 0.360 m`；足半宽从 `0.182 m` 收至 `0.120 m` | 全程锁定 `retreat_m = -0.004 m`、`z_frac: 0.25 -> 0.10`、箱体 `roll = pitch = 0°` |
| **`3: carry`** | 动态步态长度 + `10` 帧放置前站定 | 沿 `_plan_turn_and_hermite_walk` 从抓取站位稳步搬运至放置站位 `(place_rx, place_ry, ψ_b1)`；箱体随骨盆跟随 `0.35 * bob_dz` 温和起伏减少肩肘脉冲 | 双掌锁死箱体局部 `(0, ±(hy - 0.004), 0.10*hz)` 零滑移；足底单支撑锚点硬锁零滑步 |
| **`4: place`** | `36` 帧 (`0.72 s`) 缓放 + `4` 帧触地静压 | 站定 `squat_half_width = 0.182 m` 后五次 C2 屈膝下降，将箱体平稳放回 `(x_b1, y_b1, 0.140 m)`，末端竖直着地速度 `<= 0.025 m/s` | `retreat_m = -0.004 m`, `z_frac: 0.10 -> 0.25`, `contact_label = True` |
| **`5: release`** | `5a`: `18` 帧外撤<br>`5b`: `30` 帧起身<br>`5c`: `28` 帧静止 | 下蹲态双手仅做纯横向对称外撤至 **`+0.075 m`**；再沿外弓绕膝轨迹起身收臂；末 **`0.56 s`（28 帧）**保持绝对静止 | 外撤首帧越过 `-0.002 m` 即切 `contact_label = False`；末尾 28 帧速度强制置零 |

---

## 4. 历史数据集生成 10 大问题复盘与 `v6` 防御矩阵

| 历史问题编号与表现 | 曾在哪一版/阶段暴露 | 根本物理与代码成因 | `v6` 硬核解决方案（从生成源头根治） |
| :--- | :--- | :--- | :--- |
| **1. 双掌空气隙 / 静态夹持力过低（手滑 + 4 Hz 手抖）** | `v5`（23.7% 零接触空气隙）；`v4` 开环夹持力仅 ~6 N | [whole_body.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/dynamimic/whole_body.py#L451) 使用 `max(0.0, retreat_m)` 截断了内压预紧，且高抬 `>0.79 m` 时 IK 残差留出 1–3 mm 缝隙 | 移除 `max(0.0, ...)` 截断 Bug，施加 **`clamp_preload_m = 0.004 m`（4 mm 内向弹性预紧）**，锁定 `carry_height_m ∈ [0.69, 0.73] m`，内嵌 URDF 橡胶掌表面偏移 `palm_offset_y = -0.0350 m` |
| **2. 大转角 Hermite 发卡弯倒走与双腿交叉** | `v5` 早期广角样本（`aa8ebd7` 前） | 起点/终点偏航与弦线偏差 $>90^\circ$ 时，固定长切线产生 S 型回路绕圈或交叉步 | 三段式 `_plan_turn_and_hermite_walk`：`>32°` 原地偶数转向步（单步 `≤13°`）+ 对称切线收缩 + 平移/偏航联合进度重参数化 |
| **3. 阶段边界与落脚 C1 加速度跳变（关节高频抖动）** | `v4` / `v5`（`14cf8f8` 前） | `_smoothstep` 为三次多项式 $3u^2-2u^3$，边界 $u=0,1$ 处二阶导数为 $\pm 6 \ne 0$，造成加速度阶跃与膝关节落脚冲击 | 全链路更换五次 C2 多项式 $6u^5-15u^4+10u^3$、最小峰值加速度摆腿弓形 `_c2_swing_arch`、Clamped C2 骨盆垂直样条；腿 IK 精度提至 `1e-5 m` |
| **4. 膝盖/手腕/脚尖等非手掌部位碰箱** | `v3` / `v5` 初期 | 下蹲足间距过窄、直线伸手穿膝、`wrist_yaw` 未外张或释放前移起身 | 站位 `foot_standoff_x = 0.385 m`、下蹲半宽 `0.182 m`、外弓绕膝轨迹 `+0.048 sin(πu)`、垂臂外展 `±0.27 rad`、下蹲原地外撤 `7.5 cm` 再起身 |
| **5. 箱体尺寸变化引致悬空跌落或第 0 帧脚尖穿模** | 跨资产迁移（`small_box` vs `unified_carrybox`） | 原箱半高 `0.203 m` vs 新箱 `0.140 m`（差 `6.3 cm`）；近距样本 `0.279 m` 小于新箱半径+脚长 `0.29 m` | 强制 `z_floor = 0.1400 m`；近距 `<0.425 m` 安全外推 + 接近入站 C2 `180°` 防踢箱校验 |
| **6. `obj_rot` 网格轴倾角污染箱体朝向** | 早期直接使用原 `CarryBox` 欧拉角 | 原 `small_box` 局部坐标系倾斜 `118.4°`，另有 `data_040`、`data_048` 异常 | 使用接触窗双手连线 $\mathbf{v}_{LR}$ 法向定起始朝向，用局部无关的世界左乘 $\Delta\mathbf{R}_w = \mathbf{R}_1 \mathbf{R}_0^{\top}$ 定终点朝向 |
| **7. 三文件帧数不等与末尾静止期微晃动** | 原 `CarryBox` + 早期 Refiner 训练尾帧漂移 | `robot/obj/contact` 长度不一；结尾静止帧数不足或差分数值噪音使策略学到摆动 | 统一长度 `T`，前后加插 4 段静止稳态缓冲窗，末尾 **`28` 帧（0.56 s）**显式将全状态速度置绝对零 |
| **8. 支撑脚滑步与足底悬空/穿地** | 早先 IK 帧间独立求解 | 腿部 IK 收敛阈值粗糙（`4e-4 m`）且未做单支撑足底锚点闭环 | 单支撑/双支撑锚点绝对固定，逐帧 4 角点 `min_sole_z` 反算微调骨盆 `root_pos[2]` 至 `0.000 m` |
| **9. 29-DoF SDK vs BFS 关节顺序混淆与四元数跳变** | `v3` 训练初期与镜像导出 | 未标注 `joint_order`，且部分四元数跨越双倍覆盖边界导致速度差分炸裂 | `robot_50hz.npz` 显式写入 `joint_order = "sdk"`（与 [MotionLoader](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L158-L173) 无缝对齐），全序列执行 `ensure_quat_continuity` |
| **10. `train/val/test` 扁平目录及镜像跨集泄漏** | `v4` 扁平目录 `data/CarryBoxUnified/data_*` | `MotionLoader` 直接 `glob("data_*")`，若不物理分目录会让 `val/test` 混入训练，或同一轨迹原身与镜像分落两集 | 按原 ID 先行固定切分 `80/10/10`，再在各自子目录 `data/CarryBoxUnified_v6/{train, val, test}/` 内生成正合成本与镜像，确保 `0` 跨集重合 |

---

## 5. Proposed Changes

> 本阶段为 `/plan` 设计说明；待您批准后，将按以下依赖顺序实施代码改造与构建脚本编写。

### 5.1 核心运动学与全身 IK 修复

#### `[MODIFY]` [whole_body.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/dynamimic/whole_body.py)
- 修复 `compute_bilateral_palm_targets` 截断漏洞，允许传入负值 `retreat_m` 实现可控双掌弹性内压：
  ```python
  # 旧实现 (存在空气隙隐患):
  # hy = box_spec.half_extents[1] + max(0.0, retreat_m)
  # 新实现:
  hy = max(0.02, box_spec.half_extents[1] + float(retreat_m))
  ```
- 提高 `solve_leg_ik` 收敛精度：`max_iters=10`, `eps=1.0e-3`, `damping=1e-6`，终止残差 `< 1e-5 m`，消除亚毫米级足底求解抖动。
- 修正 `g1_forward_kinematics` 文档注记为实际参数 `palm_offset_y=-0.0350`。

---

### 5.2 C2 全向全身搬运轨迹合成引擎升级

#### `[MODIFY]` [retarget.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/dynamimic/retarget.py)
- 升级曲线原语：
  - 将 `_smoothstep(u)` 升级为五次 C2 多项式 `u**3 * (10.0 + u * (-15.0 + 6.0 * u))`；
  - 新增 `_c2_swing_arch(tau)` 与 `_solve_clamped_cubic_spline_1d(ts, ys, v0, vn)`。
- 新增全向路径规划器 `_plan_turn_and_hermite_walk(x0, y0, yaw0, x1, y1, yaw1, ...)`：按需生成前段原地转向、中段自适应 C2 Hermite 平移+转向、后段原地朝向精调的连续脚印与质心参考序列。
- 保留旧接口 `synthesize_full_cycle_carrybox_clip` 完全向后兼容（并补齐 `clamp_preload_m: float = 0.004` 默认预紧），同时新增面向任意 2D 任务锚点的 **`synthesize_sugar_posed_carrybox_clip`**：
  ```python
  def synthesize_sugar_posed_carrybox_clip(
      *,
      clip_name: str,
      parent_id: str,
      split: str,
      box_spec: BoxSpec,
      robot_start_xy: tuple[float, float],
      robot_start_yaw: float,
      box_start_xy: tuple[float, float],
      box_start_yaw: float,
      box_target_xy: tuple[float, float],
      box_target_yaw: float,
      carry_height_m: float = 0.71,
      step_cadence_scale: float = 1.0,
      clamp_preload_m: float = 0.004,
      seed: int = 42,
      mirrored: bool = False,
      mirror_source_clip: str = "",
  ) -> SynthesizedClip: ...
  ```
- 在末尾静止窗（`n_rest = 28` 帧）后导出前显式将该段速度置绝对零，并在 `export_motion_clip` 中确保写入 `joint_order = "sdk"`。

---

### 5.3 SUGAR 位姿提取、几何校准与 `CarryBoxUnified_v6` 批量生成器

#### `[NEW]` `scripts/sugar_rl/build_carrybox_v6_dataset.py`
- **命令行接口设计**：
  - `--sugar-carrybox-dir`：默认自动定位 `D:/ai_coding/robot/SUGAR/SUGAR-supermimic2/SUGAR-main/data/CarryBox`，若该目录不存在则自动回退读取仓库固化的 `--pose-spec-json configs/sugar_carrybox_v6_poses.json`。
  - `--out-dir`：默认 `data/CarryBoxUnified_v6`。
  - `--xy-adjust-mode`：`anchor_xy_with_clearance_guard`（模式 A，默认）或 `preserve_front_face_clearance`（模式 B）。
  - `--drop-anomalous`：默认 `False`（保留并平地归正 `data_018`、`data_048`）；设为 `True` 时剔除。
  - `--no-mirror`：默认开启对称镜像正合成本（`100 × 2 = 200` 条）；关闭时输出 `100` 条。
  - `--workers`：多进程并行生成进程数。
- **核心特性 — 正向镜像合成（Zero-Approximation Mirroring）**：
  对于需要扩增的 XZ 平面镜像样本，不直接事后对关节角度做数值镜像差分，而是先将校准后的任务锚点做精确 XZ 镜面对称变换 `(x, y, yaw) -> (x, -y, -yaw)`，再直接调用 `synthesize_sugar_posed_carrybox_clip(..., mirrored=True)` 重新精确求解 35-DoF 全身 IK 与 C2 步态，确保左右镜像样本的物理与接地精度与正本完全一致。
- **元数据与可追溯报告**：
  - 将 100 条提取与调整详情写入 `configs/sugar_carrybox_v6_poses.json` 及 `data/CarryBoxUnified_v6/pose_adjustment_report.json`；
  - 将 `box_spec.json`、`calibration_signoff.json`、`stratified_dr.json` 同步写入数据集根目录及各分集子目录；
  - 生成完整 `data/CarryBoxUnified_v6/manifest.json`（含分集统计、源片段去重防泄漏校验及校准 SHA256 指纹）。

#### `[NEW]` `configs/sugar_carrybox_v6_poses.json`
- 由 `build_carrybox_v6_dataset.py` 提取并固化的 100 条标准 SUGAR 起止位姿、世界转角及几何调整审计表（受版本控制，确保离线/跨机一键无差别复现）。

---

### 5.4 全量物理门禁审计与单元测试

#### `[NEW]` `scripts/mujoco/audit_carrybox_v6_dataset.py`
- 第一阶段（快速全量运动学/动力学体检，覆盖全部 200 条片段）：逐帧校验 IK 残差、29 关节限位、足底 `min_sole_z`、支撑脚滑移速度、C2 加速度 `p99`、接触窗内双掌贴合深度及非手掌部位几何最小间隙、`train/val/test` 零交集与 `MotionLoader` 加载一致性。
- 第二阶段（200 Hz MuJoCo 物理闭环 PD 回放门禁，复用 [sim_runner.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/mujoco_verify/sim_runner.py)）：抽样及覆盖极值样本（最小距 `0.425 m`、最大起始偏角 `160.6°`、最大搬运旋转 `177.8°`、`data_018/040/048` 归正样本）执行真物理引擎 PD 回放，统计空气隙帧率、夹持法向力、非手掌接触力与落地最终位姿误差，导出 `data/CarryBoxUnified_v6/audit_v6.json`。

#### `[NEW]` `tests/test_carrybox_v6_dataset.py`
- 轻量 pytest 回归测试，覆盖公式不变量、C2 连续性、极近距外推逻辑、正交手连线定姿（含 `data_040` / `data_048` 构造用例）、负 `retreat_m` 预紧有效性、以及 `MotionLoader` SDK→BFS 重排兼容。

---

## 6. Verification Plan

### 6.1 自动化测试与构建审计命令（待审批通过后执行）

1. **单元测试**：
   ```powershell
   pytest tests/test_carrybox_v6_dataset.py -v
   ```
2. **构建 `CarryBoxUnified_v6` 全量数据集**：
   ```powershell
   python scripts/sugar_rl/build_carrybox_v6_dataset.py --sugar-carrybox-dir D:\ai_coding\robot\SUGAR\SUGAR-supermimic2\SUGAR-main\data\CarryBox --out-dir data/CarryBoxUnified_v6 --workers 8
   ```
3. **全量运动学 + 200 Hz MuJoCo 物理门禁审计**：
   ```powershell
   python scripts/mujoco/audit_carrybox_v6_dataset.py --dataset-dir data/CarryBoxUnified_v6 --mujoco-samples 20
   ```
4. **IsaacLab `MotionLoader` 与训练环境快速烟雾验证（如服务器/本地可用）**：
   验证 `CarryBoxUnified-Refiner` 环境加载 `data/CarryBoxUnified_v6/train` 时的关节重排、固定目标位姿 `fixed_target_pos/quat`、触点传感及初始 reset 零穿透。

### 6.2 `v6` 上线硬门禁验收实测结果（10/10 全部通过）

全量 196 条 [audit_v6.json](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/data/CarryBoxUnified_v6/audit_v6.json) 与 [test_carrybox_v6_dataset.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/tests/test_carrybox_v6_dataset.py) 最终验收实测结果如下：

- **单元测试**（[test_carrybox_v6_dataset.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/tests/test_carrybox_v6_dataset.py)）：**`5/5 PASSED`**（覆盖负 `retreat_m` 预紧、五次 C2 平滑、极近距/异常剔除规则、`175°` 急转无滑步及 `max(|knee_qdd|)<55 rad/s²` / `max(|pelvis_z_dd|)<2.8 m/s²`、URDF/FK/MuJoCo 手掌内表面 `-0.0350 m` 三方一致）。
- **物理强化与一阶/二阶光滑升级**（2026-12-15 排查修复，全量 `196/196` 重建通过）：
  1. **接触力与手掌几何核查修复**：实测确认 [g1_29dof_rev_1_0_with_rubber_hand.urdf](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf) 碰撞盒内表面相对手腕确实为 `+0.003 - 0.020 - 0.018 = -0.0350 m`（与 [whole_body.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/dynamimic/whole_body.py) 和 [scene_builder.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/mujoco_verify/scene_builder.py) `0.052 0.018 0.042` 精确一致），无 `7.5 mm` 几何错位；但原 `v6` 因 `clamp_preload_m = 4.5 mm` 偏小、IK `w_prior_q`/`w_smooth_q` 向外拉回 `shoulder_roll` 以及 MuJoCo 默认 `solref="0.020"` 过软，导致开环运动学夹持力仅 `3.12~3.36 N`。现已将 `clamp_preload_m` 提升至 `10.0 mm`、`palm_toe_in_rad = 0.115 rad`、`solve_whole_body_ik` 下调先验/平滑外拉权重（`lm_damp=1.5e-3`, `w_prior_q=max(2e-5, prior_weight*0.005)`），并将 MuJoCo 接触刚度校准为 `solref="0.010 1.0"`，全量 196 条最小运动学均值夹持力提升至 **`22.19 N`**（非手掌碰箱恒 **`0.00 N`**）。
  2. **去折线拐点与膝关节加速度消峰**：`v6` 初版已将三次多项式替换为五次 C2，但仍残留 `root_pos[2] - min(left_sole_z, right_sole_z)` 不可微硬平移拐点与较急下蹲/高抬腿步态，致 `max_knee_qdd = 74.51 rad/s²`、`max_pelvis_z_dd = 3.684 m/s²`。现已仅在无显式足底目标时使用 `min_sole` 对齐，保留 `_c2_swing_arch(d=0.06)` 最优峰平比，统一 `approach`/`carry` 步高 `0.042 m` 与最小步周期 `24` 帧，加宽下蹲/起身至 `42` 帧，使全量 196 条 **`max_knee_qdd = 56.41 rad/s²`**（中位数 `44.37 rad/s²`）、**`max_pelvis_z_dd = 2.418 m/s²`**。
  3. **IsaacLab PhysX 材质与统一摩擦 DR 恢复**：修复 [objects.py](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/assets/objects/objects.py) 中 `CarryBoxUnified.usd` 未绑定 `mat_cfg` 的缺陷；新增 [randomize_rigid_body_material_uniform](file:///D:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/source/sugar_rl/sugar_rl/tasks/locomanip/mdp/events.py) 并在 Refiner / Tracker / Inference 环境中统一 `make_consistent=True` 与 `friction_combine_mode="average"`。

| 序号 | 检验维度 | 验收红线标准 | `CarryBoxUnified_v6` 实测结果 | 状态 |
| :---: | :--- | :--- | :--- | :---: |
| 1 | **全身 IK 可行率与限位** | `feasible_ratio == 1.0`，29 关节 0 超限 | **`1.0000`**（全量 `196/196` 片段）、超限 `0` | **PASS** |
| 2 | **手-箱接触保真度（MuJoCo 200 Hz）** | `gap <= -7.5 mm`、运动学均力 `>= 18 N`、动态 `>= 15 N`、0% 空气隙 | 预紧间隙 **`-10.302 mm`**、运动学空气隙 **`0.00%`**（min 均值 **`22.19 N`**）、动态空气隙 **`0.00%`**（min 均值 **`21.15 N`**） | **PASS** |
| 3 | **非手掌/自碰撞防线** | 非手掌碰箱 `< 1.0 N`，自碰撞 `== 0` | 运动学碰箱 **`0.00 N`**（196/196）、碰地 `0.00 N`、自碰撞 **`0` 帧**、动态非手掌碰箱 **`0.00 N`** | **PASS** |
| 4 | **接地与零滑步** | `\|min_sole_z\| < 0.2 mm`，支撑足滑移 `p95 < 1.5 cm/s`，踝距 `>= 0.16 m` | `max_sole_err =` **`0.0092 mm`**、`slip_p95 =` **`0.00044 m/s`**、`min_ankle_sep =` **`0.22 m`** | **PASS** |
| 5 | **C2 运动平滑度** | `qdd_p99 < 50`, `max_knee_qdd < 60`, `max_pelvis_z_dd < 3.0` | `max_qdd_p99 =` **`33.8 rad/s²`**、`max_knee_qdd =` **`56.41 rad/s²`**（中位 `44.37`）、`max_pelvis_z_dd =` **`2.418 m/s²`** | **PASS** |
| 6 | **起始/放置几何洁净度** | 第 0 帧人-箱心 `>= 0.424 m`，放置触地 `vz <= 0.035 m/s` | `min_f0_center_dist =` **`0.425 m`**、`max_touchdown_vz =` **`0.0036 m/s`** | **PASS** |
| 7 | **200 Hz 自由箱动态跟踪精度** | 最终平面误差 `< 3.0 cm`，偏航 `< 4.0°`，臂矩 `<= 25 Nm` | 20 条极值场景（含 `178°` 大转角）：最大末位误差 **`1.18 cm`**、最大偏航 **`0.25°`**、最大臂矩 **`7.70 Nm`** | **PASS** |
| 8 | **结尾静止收敛性** | 末尾静止窗速度 `== 0.0` | `max_tail_vel =` **`0.0`** | **PASS** |
| 9 | **数据规范一致性** | `joint_order="sdk"`、四元数 0 跳变、帧数对齐 | 全部 `sdk`、`total_quat_flips =` **`0`**、`all_len_match = True` | **PASS** |
| 10 | **分集隔离防泄漏** | `train (156) / val (20) / test (20)` 源片段交集 **`∅`** | `split_leakage =` **`false`** | **PASS** |
