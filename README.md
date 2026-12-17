# 刚体扭矩器灵巧手接触驱动导丝仿真平台

## 1. 项目简介

本项目是一个面向**血管介入手术导丝操控**的高保真双引擎物理仿真平台，基于 **Isaac Sim 6.2 / PhysX + Newton 1.6.1 / Warp** 构建：

- **机器人系统**：54 自由度 Marvin 双臂 + 左右 WuJi 灵巧手部署在操作台前；
- **血管与导丝**：实验台上放置 **13 分支透明正常血管体模**（16,524 三角面），一根全长 `1.8 m`、外径 `0.89 mm`、远端带 `3 cm 45°` 预弯头的 **384 段动态柔性导丝**穿入血管；
- **核心操控任务**：
  1. **任务 1A / 1B — 灵巧手接触递送（`10 cm`）**：右手双指仅通过真实指尖接触推着扭矩器沿轴向递送导丝进入血管分叉，支持被动无摩擦导轨（1A）与**完全无夹具 6-DoF 自由扭矩器（1B）**两种模式；
  2. **任务 2B — 零阻尼双手接力搓捻（`60°`）**：在**完全撤除被动轴承与阻尼（6-DoF 自由扭矩器、`bearing_damping = 0`）**并开启**左右手真实碰撞**的条件下，右手搓捻 + 左手空中接力防回弹 + 右手复位重抓，将扭转稳定传递至血管远端导丝尖端；
  3. **基准任务**：`10°` 单次旋转基线、`60°` 单手多轮换抓、`0` 摩擦对照组。

本仓库在工程上保留“扭矩器整体刚化、夹爪预紧后靠有限静摩擦带动导丝”的设定，同时**彻底移除夹具驱动电机、轴承阻尼与导丝硬绑定**，所有运动均来自灵巧手指尖的真实接触力学。

---

## 2. 物理引擎与核心机制

本平台采用 **Isaac Sim (PhysX) + Newton (Warp GPU) 每子步双向耦合架构**：

1. **Isaac Sim 6.2 / Isaac Lab 28.0.1 / PhysX 8.0.2（刚体与多体机器人）**
   - 负责 54-DoF Marvin 双臂与左右 WuJi 灵巧手驱动（`400 Hz`）、指尖 ↔ 扭矩器 CAD 网格（主体 `CAD_0` + 灰帽 `CAD_2`）接触摩擦、桌面/地面刚体碰撞，以及左右手之间的真实互碰检测。
2. **Newton 1.6.1 + Warp 1.17.0（细长柔性导丝）**
   - 负责 `1.8 m / 0.89 mm`（长径比 `> 2000:1`）的 384 段 Kirchhoff 柔性导丝求解（`600 Hz` × `48` 次迭代，64 位 `chain + tiled` GPU 求解器）、导丝 ↔ 13 分支血管内壁/桌面/84 个机器人连杆碰撞，以及四块解析夹爪的静摩擦夹持。

### 关键工程设计
- **3.2 mm 厚壁扭矩器内孔碰撞体（`torquer_mechanism.py`）**：将 Newton 中的 12 面内孔管壁增厚至 `3.2 mm`（内径 `2.3 mm` 透空、外径 `8.7 mm`、全长 `44 mm`，刚度 `3000 N/m`），彻底消除 6-DoF 自由扭矩器偏斜时的导丝穿模问题（实测 `1000/1000` 帧零穿模）。
- **无夹具 6-DoF 自由扭矩器与稳定初始化（`isaac_jaw_bench.py`）**：禁用 `/IdealBench/Fixture` 关节，在引擎启动后重置初态并设置 `max_depenetration_velocity_m_s = 0.03` 消除初始帧微嵌入弹飞，全程零外部位姿约束。
- **左右手真实碰撞分组（`robot.py`）**：拆分原 `/RobotInternalFilter`，仅过滤单手内部 URDF 关节重叠与躯干挂载面（`/TorsoFilter`），保留**左右手与双臂之间 100% 真实物理碰撞**。
- **零阻尼双手接力策略（`hand_bimanual_rolling.py` + `left_relay_hold.json`）**：右手捏持主体搓捻，左手从上方避开桌面与右臂后对称捏持远端灰帽，在右手松开换手期间空中托住扭矩器并抵消导丝弹性回弹。
- **静态夹爪摩擦 & 胶囊并集端盖过滤**：保留低速防蠕滑静摩擦（`jaw_static_friction`、`wire_friction_epsilon = 5e-8 m/s`）与自定义 Warp 胶囊内部端盖剔除内核。
- **极简独立配置（`configs/hand_bimanual_rolling_60_clean.json`）**：去除 `extends` 继承与所有无用的 `false` 开关/旧版字段，仅保留 42 个生效参数。

---

## 3. 已验证任务与实测数据（NVIDIA RTX 4090）

| 任务 / 场景名 | 物理约束模式 | 核心实测结果 | 防穿模 / 验收 |
| :--- | :--- | :--- | :---: |
| **`hand_delivery_free`**（任务 1B：自由手推递送 `10 cm`） | **6-DoF 完全自由扭矩器**（无导轨）、真实重力、3.2 mm 厚壁、自碰撞、100 Hz 触觉 | 扭矩器 **`+100.01 mm`**，夹持段导丝 **`+100.00 mm`**，远端尖端 3D 位移 **`+79.53 mm`**（轴向 `+67.09 mm`），径向漂移 `0.065 mm`，倾角 `0.043°`，双指均力 `0.46 N / 0.46 N` | **11/11 全绿**（`1000/1000` 帧零穿模） |
| **`hand_delivery_rail`**（任务 1A：无摩擦导轨手推递送 `10 cm`） | 被动无摩擦导轨（轴向/旋转驱动严格为 `0`）、零导丝绑定 | 扭矩器 **`+99.92 mm`**，夹持段导丝 **`+99.85 mm`**，远端尖端 3D 位移 **`+84.46 mm`**，接触率 `100%`，平均推力 `0.90 N` | **11/11 全绿** |
| **`hand_bimanual_rolling_60`** / **`hand_bimanual_rolling_60_clean`**（任务 2B：无轴承零阻尼双手搓捻 `60°`） | **6-DoF 完全自由扭矩器**（无轴承）、**零阻尼**、左右手真实碰撞、3.2 mm 厚壁、100 Hz 触觉 | 扭矩器 **`+61.02°`**（clean 版 `+66.26°`），夹持段导丝 **`+64.78°`**，血管末端 **`+64.72°`**，保持漂移 **`0.048°`**（clean 版 `0.0047°`），左右手接触率均 **`100%`** | **`1000/1000` 帧零穿模**（最大壁余量 `-0.108 mm`，10/11 达标） |
| **`hand_rotation`**（新血管 `10°` 旋转基线） | 被动轴承单次旋转 | 扭矩器 `+10.0005°`，夹持段 `+9.9962°`，远端尖端 `+7.473°`，双指接触率 `100%` | **14/14 全绿** |
| **`hand_rotation_60`**（单手多轮换抓 `60°`） | 被动微阻尼轴承 + 3 轮换抓 | 扭矩器 `+61.3°`，夹持段 `+61.3°`，远端尖端 `+56.7°` | **14/14 全绿** |
| **`hand_rotation_free_wire`**（零摩擦对照） | `jaw_wire_mu = 0.0` | 导丝转角 `< 0.5°`，排除隐式绑定作弊 | **通过** |

---

## 4. 快速开始

### 环境准备（Linux x86_64 + NVIDIA GPU + Isaac Sim 6.2）

```bash
python -m pip install -r requirements.txt
python tools/check_environment.py
```

### 单元测试与配置预检

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python run_lab.py --scenario hand_bimanual_rolling_60_clean --dry-run
python run_lab.py --scenario hand_delivery_free --dry-run
```

### 运行仿真

```bash
# 任务 2B：无轴承零阻尼双手接力搓捻 60°（极简独立配置，默认离线纯物理）
python run_lab.py --scenario hand_bimanual_rolling_60_clean

# 任务 1B：完全无导轨 6-DoF 自由手推递送 10 cm
python run_lab.py --scenario hand_delivery_free --no-render

# 任务 1A：无摩擦被动导轨手推递送 10 cm
python run_lab.py --scenario hand_delivery_rail --no-render

# 基准：新血管 10° 旋转基线
python run_lab.py --scenario hand_rotation --no-render
```

### 离线渲染视频（RTX 真实光照回放）

```bash
# 无头容器环境需指定 NVIDIA EGL Vulkan ICD：
# export __EGL_VENDOR_LIBRARY_FILENAMES=/path/to/nvidia_icd.json
PYTHONPATH=src python replay.py runs/<run_dir> --view hand
PYTHONPATH=src python replay.py runs/<run_dir> --view close
```

---

## 5. 目录结构

```text
.
├── run_lab.py                          # 统一仿真入口
├── replay.py                           # 权威录制轨迹离线 RTX 回放渲染
├── configs/
│   ├── hand_bimanual_rolling_60_clean.json  # 推荐：任务 2B 极简独立配置（零冗余字段）
│   ├── hand_bimanual_rolling_60.json        # 任务 2B 自由双手接力搓捻配置
│   ├── hand_delivery_free.json              # 任务 1B 6-DoF 自由手推递送配置
│   ├── hand_delivery_rail.json              # 任务 1A 无摩擦导轨手推递送配置
│   ├── hand_rotation*.json                  # 基准单手旋转/对照配置
│   └── hand_cap_contact_plans/              # 右手搓捻 (rolling_pinch.json) 与左手接力 (left_relay_hold.json) 关键帧
├── src/guidewire_lab/
│   ├── isaac_jaw_bench.py              # PhysX ↔ Newton 双向耦合物理主循环
│   ├── hand_delivery.py                # 1A / 1B 手推递送控制器
│   ├── hand_bimanual_rolling.py        # 2B 零阻尼双手接力搓捻控制器
│   ├── hand_rotation.py                # 单手旋转控制器
│   ├── torquer_mechanism.py            # 3.2 mm 厚壁内孔代理 + 四瓣夹爪模型
│   ├── robot.py                        # 54-DoF 机械臂驱动与左右手自碰撞分组
│   ├── isaac_jaw_view.py               # 多视角渲染与同步
│   ├── wire/                           # Newton 384 段柔性导丝、静摩擦与接触交换
│   └── validation.py / cli.py          # 配置校验与命令行入口
├── assets/                             # 工作台 USD (13 分支血管)、导丝初态与物理参数
├── tools/                              # 环境校验与双视角视频合成工具
├── tests/                              # 物理与机制单元测试
└── media/                              # 实机渲染预览图、力学曲线与演示视频
```

---

## 6. 实机渲染与演示结果

### 6.1 13 分支血管工作台场景（已隐藏机械臂凸包碰撞壳）

![全局工作台视角](media/isaac_global.png)

![新血管体模与导丝尖端特写](media/isaac_vessel_closeup.png)

### 6.2 任务 1B：完全无导轨 6-DoF 自由手推递送（`10 cm`，11/11 全绿）

![任务 1B 递送位移与接触力曲线](media/1b_free_signals.png)

- **手部特写视频**：[media/1b_free_hand_motion.mp4](media/1b_free_hand_motion.mp4)
- **扭矩器 + 血管双视角视频**：[media/1b_free_torquer_and_vessel.mp4](media/1b_free_torquer_and_vessel.mp4)

### 6.3 任务 2B：无轴承零阻尼双手接力搓捻（`60°`，`1000/1000` 帧零穿模）

左手空中接力瞬间（`t = 4.41 s`，右手张开换手、左手稳捏灰帽托住扭矩器）：

![任务 2B 左手空中接力瞬间](media/2b_free_preview_relay.png)

终态保持双视角（`t = 9.81 s`，扭矩器 `+61.02°`、夹持段 `+64.78°`、血管末端 `+64.72°`）：

![任务 2B 末帧悬空保持双视角](media/2b_free_preview_final.png)

![任务 2B 转角与双手指尖接触力曲线](media/2b_free_signals.png)

- **手部特写视频**：[media/2b_free_hand_motion.mp4](media/2b_free_hand_motion.mp4)
- **扭矩器 + 血管双视角视频**：[media/2b_free_torquer_and_vessel.mp4](media/2b_free_torquer_and_vessel.mp4)

### 6.4 基准任务演示视频

- **新血管 `10°` 旋转双视角**：[media/hand_rotation_new_vessel.mp4](media/hand_rotation_new_vessel.mp4)
- **单手多轮换抓 `60°` 双视角**：[media/hand_force_and_tip_60deg.mp4](media/hand_force_and_tip_60deg.mp4)
