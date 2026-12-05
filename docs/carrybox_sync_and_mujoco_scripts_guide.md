# CarryBoxUnified 私有 GitHub 同步、Colab G4 训练与 Windows MuJoCo 离线验证指南

本指南对应 `docs/dynamimic_g1_carrybox_optimization_design.md` 与 `docs/dynamimic_g1_carrybox_colab_mujoco_full_plan.md` 的落地实现，覆盖从本地代码同步到云端训练、再到本地无 IsaacLab 离线 MuJoCo 验证的完整闭环。

---

## 1. 私有 GitHub 仓库安全同步

脚本位于 [git_sync.ps1](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/git_sync.ps1)（Windows 主入口）与 [git_sync.sh](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/git_sync.sh)（Linux/macOS/Colab 等价版）。

### 1.1 首次初始化私有仓
前提：已安装并登录 GitHub CLI（`gh auth login`）。

```powershell
# 预览将提交的文件（不实际 commit/push）
.\scripts\git_sync.ps1 -InitPrivateRepo -RepoName "SUGAR-CarryBox-Private" -DryRun

# 正式创建 PRIVATE 仓库并首次同步
.\scripts\git_sync.ps1 -InitPrivateRepo -RepoName "SUGAR-CarryBox-Private" -RunTests -Message "init: CarryBoxUnified DynaMimic"
```

### 1.2 日常安全同步
```powershell
.\scripts\git_sync.ps1 -RunTests -Message "feat: update dynamimic world model"
```

内置安全防线：
- **强私有仓校验**：每次推送前执行 `gh repo view --json visibility`，非 `PRIVATE` 一律拒绝推送。
- **自动清空 Notebook 输出**：提交前自动清空 `notebooks/*.ipynb` 的 `outputs` 与 `execution_count`。
- **敏感信息 & 大文件拦截**：扫描常见 Token/私钥正则；拦截 `.pt/.ckpt/.usd*/.mp4` 及 `> 100 MiB` 大文件（`> 50 MiB` 告警）。
- **零丢改动防分叉**：如远端领先本地，中止并提示手动 `git pull --rebase`，绝不执行 `--force`；工作区干净但存在未推送 commit 时仍会自动推送并校验远端 SHA。

---

## 2. Colab G4（RTX PRO 6000 Blackwell）训练与离线包导出

使用 [colab_g4_sugar_carrybox_train.ipynb](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/notebooks/colab_g4_sugar_carrybox_train.ipynb)：

1. 在 Colab 左侧 **Secrets** 中新增 `GITHUB_PAT`（仅授予该私有仓 `Contents: Read` 权限的 Fine-Grained PAT）。
2. 按顺序运行 **Cell 1 ~ Cell 4**：挂载 Drive、拉取私有代码（拉取后自动擦除 `.git/config` 中的 PAT）、安装 Python 3.11 + Blackwell PyTorch cu128 + Isaac Sim 5.1.0 + Isaac Lab v2.3.0、运行物理/观测/奖励一致性冒烟测试并启动 TensorBoard。
3. 在 **Cell 5** 表单选择参数（默认 `NUM_ENVS=8`, `BUDGET=1000`, `INTERVAL=100`, `EPOCHS=1000`, `GENERATOR_INTERVAL=100`）。
4. 运行 **Cell 6** 启动带单实例文件锁的后台训练，并周期性原子同步快照到 Google Drive。
5. 训练完成后在 **Cell 7** 浏览器预览各阶段 MP4，并在 **Cell 8** 打包带完整 `bundle_manifest.json`（含 SHA-256 校验）的离线验证压缩包至 Google Drive。
6. 如遇会话中断，可在重启后直接开启 `RESUME=True` 重跑 Cell 6，或在 **Cell 9** 查看 `stage_state.json` 及通过 `training.jsonl` 重建 TensorBoard。

---

## 3. 本地 Windows 离线 MuJoCo 单路径验证

本地 MuJoCo 验证包（`sugar_rl.mujoco_verify`）与入口脚本 [verify_model.py](file:///d:/ai_coding/robot/sugar4/SUGAR-main/SUGAR-main/scripts/mujoco/verify_model.py) **零 `isaaclab` / `omni` 依赖**。

### 3.1 创建独立 Python 3.11 虚拟环境
```powershell
py -3.11 -m venv .venv-mujoco
.\.venv-mujoco\Scripts\Activate.ps1
pip install -r locks\windows_mujoco_python311.txt
```

### 3.2 单路径一键验证
将 Colab Cell 8 导出的离线验证包解压到 `verify_bundles/<run_id>`，**仅需修改 `scripts/mujoco/verify_model.py` 顶部唯一的 `MODEL_PATH` 常量**：

```python
MODEL_PATH = r"verify_bundles\carrybox_v4_dynamimic_run01"
```

运行验证：
```powershell
# 交互式窗口查看（自动识别 bundle / 参考轨迹 / Refiner / Tracker / Generator）
python scripts\mujoco\verify_model.py

# 无头运行全部阶段、录屏 MP4、输出 5 阶段物理合格报告与跨引擎 1e-4 parity 校验
python scripts\mujoco\verify_model.py --stage all --headless --record outputs\verify.mp4 --report outputs\verify_report.json --parity-check

# 仅验证单个参考轨迹目录（支持 pd_track / kinematic 两种模式）
python scripts\mujoco\verify_model.py --model-path data\CarryBoxUnified\v4\val --stage reference --ref-mode pd_track

# 实时交互式 3D 参考轨迹浏览器（支持暂停/单帧步进/倍速/循环/切换轨迹/切换 kinematic 与 pd_track）
python scripts\mujoco\view_reference.py --demo
python scripts\mujoco\view_reference.py --path data\CarryBoxUnified\v4\val --mode kinematic
```

### 3.3 严格版本一致性保护
- 校验 `bundle_manifest.json` 内所有文件的 SHA-256 及 `box_spec.json` 语义哈希，任一不匹配直接报错拒绝运行。
- 验证 **Generator** 检查点时，必须提供严格配对且 SHA-256 一致的 **Tracker** 检查点（绝不静默回退到旧版 Tracker）。
