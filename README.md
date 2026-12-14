# 刚体扭矩器手部接触旋转驱动导丝仿真平台

## 1. 这是一个什么场景

本项目是一个面向**血管介入手术导丝操控**的高保真物理仿真环境。场景模拟了如下实际实验台操作流程：

- 一台**双臂协作机器人 + 灵巧手**（Marvin 双臂 + WuJi 灵巧手）部署在实验台前；
- 实验台上放置着**透明分叉血管体模（Vessel Phantom）**，一根**全长 1.8 m、外径 0.89 mm、远端带 3 cm 45° 弯头**的柔性介入导丝穿入血管内；
- 导丝近端穿过并被夹持在一个**扭矩器（Torquer）**内；
- **核心任务**：右手灵巧手仅通过**真实指尖接触**握持并旋转扭矩器整体（支持单次小角度旋转或多次换抓大角度旋转，如 `60°`），扭矩器通过内部夹爪的**真实有限静摩擦**带动整根柔性导丝同步扭转，并将扭转从近端传递至血管内的远端导丝尖端。

相比包含“拧松/拧紧帽盖与螺纹分离”的复杂机械结构，本仓库面向“**只要扭矩器整体能可靠带动导丝转动**”的实际实验需求，对扭矩器做了工程化简（将本体与帽盖视为单一刚体、夹爪保持拧紧夹持态），同时保留了机械手接触动力学与柔性导丝扭转传递的全部真实物理。

---

## 2. 整个环境包含哪些资产

所有场景与物理参数资产均已随仓库完整打包在 `assets/` 与 `configs/` 目录中（总计约 17 MB，无外部依赖）：

| 资产路径 | 说明 |
| --- | --- |
| `assets/scene/workbench.usdc` | 主工作台 USD 场景：包含实验台桌面（`/Table/Top`）、13 分支透明正常血管体模（`/LongBench/Vessel/Colliders/{Base,Cover,Mask,Inlet}`，共 16,524 三角面）、Marvin 双臂 + 左右 WuJi 灵巧手（已隐藏凸包碰撞壳渲染，保留 54 自由度与完整碰撞）以及扭矩器 CAD 外形网格。 |
| `assets/scene/BloodVessel.usd` | 13 分支正常血管体模独立源 USD 资产（4 mm × 4 mm 流道，无狭窄）。 |
| `assets/current/vessel_centerlines.csv` | 新血管体模 13 条中心线采样数据（4,579 点，间距约 0.25 mm）。 |
| `assets/scene/textures/de652bb54b803f3e.png` | 工作台与机器人渲染贴图。 |
| `assets/current/material_config.json` | 导丝本构与离散参数：对标 Terumo 0.035 inch（RF*GA35183M 同级别）文献先验，全长 `1.8 m`、外径 `0.89 mm`、镍钛合金芯（`E=40 GPa`）+ 聚氨酯外覆层、近端步长 `5 mm` / 远端尖端步长 `1 mm`（共 **384 段**）、远端 `3 cm` 柔性 `45°` 预弯尖端。 |
| `assets/current/long_bench_route.npz` | 导丝在长工作台及血管体模内的初始穿行路径几何。 |
| `assets/current/preloaded_wire_state.npz` / `.json` | 预加载的导丝初始平衡态位姿，保证仿真启动时导丝处于合理的自然置入状态。 |
| `assets/current/torquer_parameters.json` | 扭矩器几何、质量/惯量及四瓣夹爪内径与夹紧行程参数。 |
| `assets/current/tactile_arrays.json` / `tactile_surfaces.npz` | 指尖 `10 × 60 × 60` 触觉传感器阵列几何与表面定义（旋转场景中按需开关）。 |
| `configs/hand_cap_contact_plans/body.json` & `body_regrasp.json` | 预先求解并经过防碰撞验证的右手双指（拇指 + 食指）抓握与 `25°` 腕部圆弧旋转轨迹规划，用于多轮换抓。 |

---

## 3. 用了什么物理引擎驱动，为什么这样设计

本平台采用 **Isaac Sim / PhysX + Newton / Warp 双引擎双向耦合架构**：

1. **Isaac Sim 6.2 / Isaac Lab 28.0 / PhysX 8.0.2（刚体与多体机器人引擎）**
   - **负责对象**：54 自由度 Marvin 双臂 + WuJi 灵巧手关节驱动、指尖与扭矩器 CAD 网格的接触碰撞、扭矩器刚体在轴向轴承上的旋转动力学。
   - **选择原因**：PhysX 的多体关节树（Articulation）和凸包/网格接触求解非常适合高精度控制灵巧手手指轨迹并准确统计指尖接触冲量（接触力）。
2. **Newton 1.6.1 + Warp 1.17.0 GPU 求解器（细长柔性体引擎）**
   - **负责对象**：全长 `1.8 m`、外径仅 `0.89 mm`（长径比超过 `2000:1`）的 384 段柔性导丝、导丝的弯曲与扭转波传播、导丝与血管壁/桌面的接触、以及导丝与扭矩器四瓣夹爪的微米级静态摩擦夹持。
   - **选择原因**：通用刚体引擎（如 PhysX）无法稳定求解如此大长径比细丝的弯曲/扭转刚度与亚毫米级夹持摩擦，极易发散或穿透；本项目在 Newton 中采用 **Kirchhoff 杆模型 + 64 位精度链式求解器（`chain` + `tiled` GPU kernel，运行在 `600 Hz` × `64` 次迭代）**，并以毫米为内部长度单位，彻底解决了数值病态问题，使扭转能够高保真地从近端传递到 `1.8 m` 外的导丝尖端。

---

## 4. 有哪些特殊设计

1. **扭矩器整体刚化（去帽盖相对运动）**
   - 彻底移除 `CapSpin` / `CapSlide` 螺纹自由度与拧帽分离阶段，将扭矩器作为单一刚体并固定保持夹爪拧紧态，消除螺纹位置投影漂移等与当前实验无关的干扰，把焦点集中在“手 → 扭矩器 → 导丝”的力与运动传递。
2. **无作弊驱动（零扭矩器电机 + 零导丝硬绑定）**
   - 扭矩器轴承（`Fixture rotX`）的刚度与目标速度严格为 `0`，**没有任何内置电机驱动扭矩器旋转**，转动完全来自右手拇指/食指的真实 PhysX 摩擦接触；
   - 导丝与扭矩器之间**没有理想附着/焊接约束（`wire_attachment: false`）**，完全依靠四块解析盒体夹爪（4 analytic box jaw pads）施加法向夹紧力（约 `0.415 N`）并通过有限静摩擦带动导丝。
3. **静态夹爪摩擦与角动量守恒修正（`static_jaw_friction.py`）**
   - 针对传统库仑摩擦正则化在低速下容易产生“夹爪蠕滑”的问题，实现了共享接触点与静摩擦历史累积机制（`friction_epsilon = 5e-8 m/s`），保证夹持处导丝与扭矩器紧密共转、保持阶段零蠕滑。
4. **胶囊并集隐藏端盖过滤（`wire_union_contact.py`）**
   - 384 段导丝由相邻胶囊首尾相接构成，普通碰撞检测会在相邻段内部端盖处产生虚假卡滞；本项目用自定义 Warp CUDA kernel 自动剔除内部重叠端盖接触，只保留真实外表面与导丝两端点的接触。
5. **每子步双向力/力矩交换（PhysX ↔ Newton）**
   - 每个物理子步将扭矩器位姿同步给 Newton 夹爪，同时把导丝作用在夹爪上的反作用力与反作用力矩实时回传给 PhysX 扭矩器，并记录整根导丝的动量守恒残差用于诊断。
6. **多轮换抓闭环控制 + 被动轴承阻尼防回弹**
   - 针对 `60°` 等超过手腕单次行程的大角度旋转，在 `HandRotation` 中实现了基于实测扭矩器转角的闭环多轮状态机：`CLOSE → TURN → OPEN → RESET → CLOSE`；
   - 第 1 轮使用 `body.json`，第 2 轮及后续换抓自动切换为 `body_regrasp.json` 避免扭矩器侧棱顶手与小指误碰；
   - 在 `Fixture rotX` 上施加微小的纯被动阻尼（`stiffness=0, targetVelocity=0, maxForce=0.002 N·m`），在松手复位瞬间抵消导丝弹性回弹力矩（实现零回弹），同时手指搓动时可轻松克服。
7. **权威离线双视角视频回放（`replay.py` + `compose_force_and_tip_video.py`）**
   - 仿真时完整保存每一帧的机器人、扭矩器与 384 段导丝权威状态（`states.npz`、`robot_states.npz`、`trace.json`）；
   - 回放渲染严格关闭物理推进（`physics_advanced: false`），并校验数据 SHA-256 哈希，确保视频画面与仿真数据逐帧一致；左右双视角同步叠加**总力/拇指力/食指力实时曲线**与**扭矩器/夹持处/导丝尖端转角曲线**。

---

## 5. 已经验证了哪些任务可行

以下任务均已在 NVIDIA RTX 4090 上通过实机仿真或测试验证：

| 任务 / 配置 | 验证内容 | 实测结果 | 状态 |
| --- | --- | --- | :---: |
| **`hand_rotation`**（新血管 `10°` 单次旋转基线） | 右手双指真实接触单次转动扭矩器 `10°` 并保持，验证新 13 分支血管（16,524 三角面）中夹爪静摩擦带动 384 段柔性导丝同步转动。 | 扭矩器 `+10.0005°`，夹持处导丝 `+9.9962°`（相对滑移仅 `0.0043°`），导丝尖端 `+7.473°`，双指接触率 `100%`，保持接触力约 `0.84 N`。 | **14/14 全部通过** |
| **`hand_rotation_free_wire`**（零摩擦对照组） | 将 `jaw_wire_mu` 设为 `0.0`，验证在无夹爪摩擦时扭矩器空转、导丝不跟着转动，排除“隐式绑定作弊”。 | 导丝旋转 `< 0.5°`，证实导丝扭转 100% 来自真实夹爪摩擦。 | **通过** |
| **`hand_rotation_60`**（`60°` 多轮换抓旋转） | 右手通过 3 轮「握持 → 旋转 → 松开复位 → 换抓」累计将刚体扭矩器转至 `60°` 并保持（`jaw_wire_mu = 0.4`），同步录制双视角接触力与尖端运动视频。 | 第 1 轮 `+19.3°` → 第 2 轮 `+42.3°` → 第 3 轮 **`+61.3°`**（松手复位零回弹）；夹持处导丝 **`+61.3°`**（相对打滑仅 `0.01°`），远端尖端 **`+56.7°`**；仅拇指 + 食指干净接触，三指自然避让无穿模，总接触力 `1.0 ~ 1.5 N`。 | **14/14 全部通过** |
| **独立仓库提取自检** | 在脱离原开发目录的独立目录中运行单元测试、环境检查、dry-run 与实机 Isaac Sim + Newton 步进。 | 25 项单元测试 `0.683s` 全通过，独立加载资产并稳定步进无外部依赖。 | **通过** |

---

## 6. 快速开始

### 环境准备

在已安装的 Isaac Sim 6.2 / Isaac Lab 28.0.1 Python 3.12 环境中运行：

```bash
python -m pip install -r requirements.txt
python tools/check_environment.py
```

### 运行测试与配置检查

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python run_lab.py --scenario hand_rotation --dry-run
python run_lab.py --scenario hand_rotation_60 --dry-run
```

### 运行仿真

```bash
# 10° 单次旋转基线（约 4.5 分钟）
python run_lab.py --scenario hand_rotation --no-render

# 60° 三轮换抓旋转（约 10 分钟）
python run_lab.py --scenario hand_rotation_60 --no-render
```

### 渲染双视角视频（手部接触力 + 导丝尖端运动）

```bash
# 若在无头容器环境中渲染，需指定无头 NVIDIA EGL Vulkan ICD：
# export VK_ICD_FILENAMES=/path/to/nvidia_icd.json
PYTHONPATH=src python replay.py runs/<run_dir> --view hand
PYTHONPATH=src python replay.py runs/<run_dir> --view vessel
python tools/compose_force_and_tip_video.py runs/<run_dir>
```

生成的双视角视频位于 `runs/<run_dir>/hand_force_and_tip_60deg.mp4`。

---

## 7. 目录结构

- `run_lab.py`：主仿真入口
- `replay.py`：基于权威录制轨迹的 Isaac RTX 视角回放脚本
- `configs/`：场景配置（`hand_rotation.json`、`hand_rotation_60.json`、`hand_rotation_free_wire.json`）及预计算抓握规划（`hand_cap_contact_plans/`）
- `src/guidewire_lab/`：核心仿真代码（机械手闭环换抓控制、刚体扭矩器、Newton 384 段柔性导丝、静态夹爪摩擦与胶囊并集接触过滤）
- `assets/`：工作台 USD 场景、血管体模、导丝材料/路径与扭矩器参数资产
- `tools/`：环境检查脚本与双视角视频合成工具（`compose_force_and_tip_video.py`）
- `tests/`：核心物理与测量单元测试
- `media/`：已验证的双视角演示视频与预览截图

---

## 8. 场景实机渲染与双视角演示

### 8.1 替换 13 分支正常血管后的工作台实机 RTX 渲染

全局工作台视角（已隐藏机械臂凸包碰撞壳，仅展示真实视觉网格）：

![全局工作台视角](media/isaac_global.png)

新血管体模与导丝尖端特写（导丝从入口居中穿入，远端尖端零穿透停在第一三分叉交汇口中央）：

![新血管体模与导丝尖端特写](media/isaac_vessel_closeup.png)

### 8.2 `hand_rotation`（10° 基线）新血管双视角仿真结果

左视角展示右手拇指/食指接触旋转刚体扭矩器及实时接触力曲线（总力 `0.84 N`、拇指 `0.32 N`、食指 `0.52 N`）；右视角展示新血管中导丝尖端的扭转运动及转角传递曲线（扭矩器 `+10.00°`、夹持处 `+10.00°`、导丝尖端 `+7.48°`）：

![新血管10度旋转双视角演示预览](media/hand_rotation_new_vessel_final.png)

- **新血管 10° 旋转双视角演示视频（MP4）**：[media/hand_rotation_new_vessel.mp4](media/hand_rotation_new_vessel.mp4)
- **原版 60° 多轮换抓双视角演示视频（MP4）**：[media/hand_force_and_tip_60deg.mp4](media/hand_force_and_tip_60deg.mp4)
