# Generator 训练中的匈牙利匹配 bug：诊断与修复

> 位置：`source/sugar_il/sugar_il/policy/generator.py` — `noise_assignment()` 及其在 `compute_loss()` 的调用
> 影响：generator 训练阶段，**所有** `CarryBox` 及其它任务的生成器（同一份代码路径）
> 结论：这是把一个**图像扩散训练加速技巧**无条件套用到 **ε-prediction DDPM** 上造成的分布性 bug。
> 修复：默认关闭，保留开关以便复现消融。

## 1. 这段代码在做什么

```python
# 修复前
def noise_assignment(data, noise):
    device = data.device
    data, noise = tuple(rearrange(t, 'b ... -> b (...)') for t in (data, noise))
    dist = torch.cdist(data, noise)
    _, assign = linear_sum_assignment(dist.cpu())
    return torch.from_numpy(assign).to(device)

# 调用处
noise = torch.randn(trajectory.shape, device=trajectory.device)
assignment = noise_assignment(trajectory, noise)
noise = noise[assignment]          # ← 配对后的噪声成了训练目标
```

每个 batch 里，把所有样本的动作窗口 x₀ 和所有噪声 ε 摆成一个 B×B 的代价矩阵，
用匈牙利算法求一个**全局最优的一一配对**，然后拿配对后的 ε 当作该样本的扩散目标。

这是 **Immiscible Diffusion**（arXiv:2406.12303, Li et al., 2024）的做法：在 **图像扩散** 训练里，
先给每张图挑一个"距离最近"的噪声，以此缩小每张图的可扩散区域，论文报告训练加速最多 3×。

来源是 `lucidrains/pi-zero-pytorch`，上游把它用在 **flow matching** 上，并且挂在
`immiscible_flow=False` 这个**默认关闭**的开关后面。本仓库（`generator.py:16` 的注释保留了这个出处）
把它**无条件启用**了，而且底层是 **ε-prediction + DDIM**，不是 flow matching。这两点差异就是 bug 的来源。

## 2. 为什么这在 ε-prediction DDPM 下是错的

DDPM 的前向过程定义为

```
x_t = √ᾱ_t · x₀ + √(1-ᾱ_t) · ε,      ε ~ N(0, I) 且 ε ⊥ x₀
```

训练目标（`prediction_type: epsilon`）是让网络从 x_t 预测出**当次实际注入的那个 ε**。
这里有三处必须成立，而配对破坏了其中两处：

1. **ε 与 x₀ 必须独立。** 配对按定义让 ε 成为 x₀ 的函数：`E[ε | x₀] ≠ 0`。
   网络会被训练成"预测一个和 x₀ 有系统性关联的噪声"，这个关联在采样时**不存在**，
   因为 `conditional_sample()` 里是从 `torch.randn` 重新独立采样的。
2. **训练/推理必须一致。** 训练用配对噪声、推理用独立噪声，两者的条件分布不同。
3. **边际保持高斯不算数。** 配对是一个**置换**，所以整批的 ε 边缘分布仍是标准正态
   （实测 `len(unique(assign)) == B`，逐维 std 不变）。但 DDPM 需要的是**条件**独立，
   不是边缘独立。很多"匹配不改变噪声分布所以无害"的直觉，错在只检查了边缘分布。

flow matching 下这一点不成立：它的目标是 `v = ε - x₀`，由**同一对** (x₀, ε) 共同构造，
配对只改变采样路径、不制造目标与条件之间的矛盾。所以上游敢用，而这里不能。

## 3. 实测：错到什么程度

全部数字用**真实 checkpoint**（`logs/CarryBox_colab_run_1107_2/ckpts/generator.ckpt`）里
`action` 归一化器的真实统计量标定，不是合成数据。batch 取训练配置的 256。

归一化器本身：per-dim 归一化后 std **mean 0.270 / min 0.135 / max 0.958**
（`scale` 范围 0.166–3.841，`offset` 范围 −1.206–0.951）。

### 3.1 代价矩阵被噪声模长主导

| 量 | 值 |
|---|---|
| `‖x₀‖`（归一化后的动作窗口，8×36=288 维） | **4.55** |
| `‖ε‖`（标准高斯） | **16.99** |
| 比值 | **3.74×** |

代价是 `‖x₀ − ε‖`。当 `‖ε‖` 是 `‖x₀‖` 的 3.7 倍时，这个距离主要由**噪声自己的模长**决定，
而 x₀ 只贡献一个小的扰动。也就是说：**这个"最优配对"退化成按噪声模长给样本排序**，
不是在做论文里说的"把噪声对齐到图像"。根因是拿 **min/max 归一化后的动作**（被压进 [-1,1]）
去和**未经缩放的 N(0,I)** 比距离。

### 3.2 条件独立被破坏

投影系数 `p = ⟨ε, x₀−x̄₀⟩ / ‖x₀−x̄₀‖²`，即匹配后噪声沿 x₀ 方向的漂移：

| | p | corr(ε, x₀) |
|---|---|---|
| 独立采样（正确） | **−0.00125** | −0.00034 |
| 匈牙利匹配 | **+0.56611** | **+0.15230** |

p 从 0 跳到 0.57。这是在 batch=256 下测的；batch 512 / 2048 分别是 0.599 / 0.659，
**batch 越大偏置越强**（配对池越大，能挑到的"近噪声"越多）。

### 3.3 换来多少收益

| 环境维度 | 随机配对距离 | 匈牙利距离 | 收益 |
|---|---|---|---|
| 2 | 1.745 | 0.269 | **84.6%** |
| 8 | 3.949 | 1.872 | 52.6% |
| 36 | 8.426 | 6.379 | 24.3% |
| 72 | 11.894 | 9.939 | 16.4% |
| **288（本任务）** | 23.972 | 22.031 | **8.1%** |
| 1152 | 48.043 | 46.124 | 4.0% |

用真实统计量复测（batch 256）：随机配对 `‖x₀−ε‖ = 17.594`，匈牙利 `16.912`，**只改善 3.9%**。

这是**距离集中**（distance concentration）：维度越高，所有点对的距离越趋同，
最优传输能利用的结构就越少。论文的加速是在 64×64×3 的图像上、且靠的是**训练步数**收益，
不是这个距离本身；这里的环境维度是 288，落在曲线的平坦尾部 —— **付出完整的条件偏置，
换回接近零的传输收益**。

## 4. 另外三个次要缺陷

主线修复之外，`noise_assignment` 还有三处会咬人的地方，一并修了：

### 4.1 `row_ind` 被丢弃（潜在 bug）

`linear_sum_assignment` 返回 `(row_ind, col_ind)`。原代码 `_, assign = ...` 丢掉 `row_ind`，
把 `col_ind` 直接当行索引用。**只有当 `row_ind == arange(B)` 时才碰巧正确。**

实测：代价矩阵是方阵时 scipy 确实按升序返回 `row_ind`（8×8、256×256、5×9 全部为 `arange`），
所以今天没炸。但**非方阵时立刻错**：

```
cost(9, 5): row_ind=[0,1,2,3,5]   ← 严格子集，不是 arange
```

一旦有人加了 `drop_last=False` 的尾批、或改成按有效样本数配对，`noise[assign]` 就会静默错位。
现在显式 scatter，与 scipy 的返回顺序无关，且顺便显式拒绝非方阵。

### 4.2 batch 里一个 NaN 会拖垮整个训练步

scipy 抛 `ValueError: matrix contains invalid numeric entries`。
一个坏样本 → 整批 loss 崩 → 训练中断，而不是只有它自己的 loss 受影响。
现在抛带上下文的 `ValueError`，早失败、可定位。

### 4.3 代价矩阵带着梯度图

`trajectory` 来自 `normalizer['action'].normalize(batch['action'])`，目前不带梯度，所以没炸。
但一旦有人让动作可微（比如回传进 world model、或对 normalizer 做 meta-learning），
scipy 会抛 `RuntimeError: Can't call numpy() on Tensor that requires grad`。
现在在代价计算前 `detach()`。

## 5. 修复内容

`source/sugar_il/sugar_il/policy/generator.py`：

| 改动 | 内容 |
|---|---|
| **默认关闭** | `Generator.__init__` 新增 `noise_assignment_enabled=False`；`compute_loss` 里整个匹配块包进 `if self.noise_assignment_enabled:` |
| **显式 scatter** | `assign[row_ind] = col_ind`，不再依赖 `row_ind` 恰好是 `arange` |
| **detach** | 代价计算前 `data.detach(), noise.detach()` |
| **方阵校验** | 非方阵直接报错，给出形状 |
| **NaN 校验** | 非有限代价 → 带上下文的 `ValueError` |
| **可选尺度归一** | `noise_assignment_normalize_cost=True` 时用单位球余弦代价，消除 3.74× 的模长主导 |

`source/sugar_il/sugar_il/config/train_generator_workspace.yaml`：

```yaml
  noise_assignment_enabled: False        # 默认行为 = 独立噪声，正确
  noise_assignment_normalize_cost: True  # 仅在 enabled 时有意义
```

**注意：`normalize_cost` 不是缓解手段。** 实测它在 batch 256 下把 p 从 0.5661 变成 0.5657 ——
几乎不变。任何双射匹配都会让 ε 与 x₀ 相关，换代价尺度消不掉。这个开关只是让消融实验的
"代价"有意义，不是让功能变可用。

### 为什么不选择"修好它"而是"关掉它"

- ε-prediction 下，要让配对无害就必须让采样时也用相关噪声，而采样时没有 x₀ 可参照
  （那正是要生成的东西），做不到。
- 换成 flow matching 才有意义，但那是另一个模型、另一套训练目标，不是 bug fix。
- 收益侧只有 3.9%/8.1%，不值得为它承担分布性风险。

## 6. 验证

```
$ PYTHONPATH=source/sugar_il python scripts/sugar_il/test_noise_assignment.py
```

覆盖 6 组检查，全部 PASS：

1. 输出恒为合法置换（batch 1 / 2 / 17 / 256，horizon 1 / 8）
2. 配对跟随 `row_ind`，与 6! 暴力枚举的最优值一致（`9.562405 == 9.562405`）
3. 退化输入：batch=1、全相同行（任意置换但必须合法）、NaN（报错而非静默）、
   带梯度输入（修复前 `RuntimeError`，修复后正常）
4. 归一化代价确实不再被噪声模长主导（敏感度比 1.02× → 0.28×）
5. `Generator()` 的默认值是 `False`，且 `noise_assignment(` 确实在 `if` 分支**内部**（按缩进断言）
6. YAML 配置与代码默认一致

另有两项兼容性验证：

- **旧 checkpoint 可直接加载**：新增属性不进 `state_dict`，
  `load_state_dict(..., strict=False)` 下 `missing=[] unexpected=[]`，
  `logs/.../generator.ckpt` 构造 + 加载通过。推理路径（`sugar_il_wrapper.py` 不传新参数）行为不变。
- **代价下降**：修复后 2.1 ms/step（原来是 `cdist` + 完整距离，8.3 ms）—— 但这个数字只对
  重新打开开关的人有意义，默认路径根本不进这段代码。

诊断脚本（可复现本文所有数字）：

```
$ PYTHONPATH=source/sugar_il python scripts/sugar_il/diag_noise_assignment.py
$ PYTHONPATH=source/sugar_il python scripts/sugar_il/diag_noise_matching_bias.py \
      --ckpt logs/CarryBox_colab_run_1107_2/ckpts/generator.ckpt --samples 256
```

## 7. 这个分析证明了什么、没证明什么

**已证明**（可复现、与训练无关）：

- 修复前的训练目标违反 `E[ε|x₀] = 0`，p = 0.566（batch 256）。
- 采样路径与训练路径的噪声条件分布不一致（训练配对、推理独立）。
- 配对在 288 维下的传输收益只有 3.9%–8.1%，而偏置是全额付出的。
- 三个工程缺陷（`row_ind`、NaN、梯度）真实存在，且都有可触发场景。

**未证明**（需要真实训练，本次未做）：

- **端到端精度损失有多大。** 我试过用玩具网络做受控 A/B（同初始化、同噪声序列、只差配对开关），
  **结果不可用**：288 维那组两个 arm 的采样 std 都是数据的 3.8 倍，网络根本没学到东西，信号无效。
  该脚本已删除，没有留在仓库里冒充证据。
- 收缩效应的定量预测。`docs` 里那张"残差保留率"表是基于线性响应的估算，
  在 k≥1 的区段已经失效；而且网络看到 x_t 后能反推 x₀，会吸收掉一部分虚假相关。
  真实影响取决于网络容量和训练步数。

所以这次修复的依据是**分布假设被违反**这一确定性事实 + **收益侧可忽略**这一测量结果，
而不是"我观测到精度涨了 X%"。要坐实后者，需要在 Isaac Lab 里用同一份数据、同一种子、
只切这个开关重训一次 generator，再比下游 tracker 的 `trajectory_complete`。

**对已有 checkpoint 的影响**：`CarryBox_colab_run_1107_2` 的 generator 是**带着这个 bug 训练出来的**。
本次修复只保证**今后**的训练是对的，不追溯修复既有权重。既有产物的质量上限受此影响，
但它仍可用 —— 上面的分析说明这是一个"条件分布有偏"的问题，不是"完全训崩"。
