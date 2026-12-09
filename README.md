# 刚体扭矩器手部接触旋转驱动导丝仿真（Isaac Sim / PhysX + Newton）

这是一个精简、独立可运行的仿真仓库，用于验证**机械手通过真实指尖接触旋转刚体扭矩器，进而带动全长 384 段柔性动态导丝同步扭转**的完整物理过程。

与此前包含帽盖螺纹/拧松分离的复杂版本相比，本项目将扭矩器（本体 + 帽盖）简化为**单一刚体**并保持夹爪处于拧紧夹持状态，去除了本体与帽盖之间的相对运动，同时完整保留核心物理链路：

- **真实指尖-扭矩器 PhysX 接触**：由右手（WuJi Hand）拇指与食指直接接触搓动扭矩器，扭矩器自身不加旋转驱动电机；
- **真实有限静摩擦夹持**：通过 Newton 夹爪静摩擦（`jaw_static_friction: true`）带动全长 384 段柔性导丝转动（无理想绑定约束）；
- **单次转动（`10°`）与多轮换抓大角度转动（`60°`）**：支持闭环角度跟踪、多轮「握持 → 旋转 → 松开复位 → 换抓」以及逐帧分指接触力记录；
- **双视角 Isaac RTX 视频回放**：左视角展示手对扭矩器的操作与实时总力/拇指/食指接触力曲线，右视角展示透明血管中导丝尖端的实时扭转运动与转角曲线。

## 运行环境

已在 Linux `x86_64` + NVIDIA RTX 4090 环境下通过验证（详见 `environment.json`）：

- Python 3.12
- Isaac Sim 6.2.0 / Isaac Lab 28.0.1 / PhysX 8.0.2
- Newton 1.6.1 / Warp 1.17.0

激活对应的 Isaac Sim / Isaac Lab Python 环境后，安装其余 Python 依赖并检查环境：

```bash
python -m pip install -r requirements.txt
python tools/check_environment.py
```

## 快速开始

### 1. 单元测试与配置检查（Dry-Run）

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python run_lab.py --scenario hand_rotation --dry-run
python run_lab.py --scenario hand_rotation_60 --dry-run
```

### 2. 运行 10° 单次旋转基线

```bash
python run_lab.py --scenario hand_rotation --no-render
```

### 3. 运行 60° 多轮换抓旋转

```bash
python run_lab.py --scenario hand_rotation_60 --no-render
```

### 4. 渲染双视角演示视频（手部接触力 + 导丝尖端运动）

仿真完成后会在 `runs/<run_dir>` 下保存权威轨迹（`states.npz`、`robot_states.npz`、`trace.json`）。运行以下命令即可在不重新求解物理的前提下渲染左右双视角并合成带实时曲线的视频：

```bash
# 若在无头容器环境中渲染，请将 Vulkan 指向无头 NVIDIA EGL ICD，例如：
# export VK_ICD_FILENAMES=/path/to/nvidia_icd.json
PYTHONPATH=src python replay.py runs/<run_dir> --view hand
PYTHONPATH=src python replay.py runs/<run_dir> --view vessel
python tools/compose_force_and_tip_video.py runs/<run_dir>
```

合成后的视频路径为：`runs/<run_dir>/hand_force_and_tip_60deg.mp4`。

## 已验证实测结果

| 场景配置 | 换抓轮数 | 扭矩器转角 | 夹持处导丝转角 | 导丝远端尖端转角 | 手对扭矩器接触力 |
| --- | :---: | ---: | ---: | ---: | ---: |
| `hand_rotation` | 1 | `+10.01°` | `+10.00°` | `+8.12°` | 约 `0.51 N` |
| `hand_rotation_60` | 3 | `+61.5°` | `+60.0°` | `+55.3°` | 约 `1.0 ~ 1.5 N` |

## 目录结构

- `run_lab.py`：主仿真入口
- `replay.py`：基于已录制轨迹的 Isaac RTX 视角回放渲染脚本
- `configs/`：场景配置文件（`hand_rotation.json`、`hand_rotation_60.json`、`hand_rotation_free_wire.json`）及预计算抓握规划（`hand_cap_contact_plans/`）
- `src/guidewire_lab/`：核心仿真模块（机械手控制、刚体扭矩器、Newton 384 段柔性导丝、静态夹爪摩擦求解）
- `assets/`：工作台 USD 场景与导丝/扭矩器参数资产
- `tools/`：环境检查与双视角视频合成工具（`compose_force_and_tip_video.py`）
- `tests/`：单元测试套件
