<p align="center">
  <a href="README.md"><kbd>🇬🇧 English</kbd></a>
  <a href="README.zh-CN.md"><kbd>🇨🇳 中文</kbd></a>
</p>

# RUA · Robot-Use Agent

**面向 SO-ARM101 的智能体交互与机械臂控制平台**

[控制台使用指南](docs/USER_GUIDE.md) · [Agent 接口文档](docs/AI_API.md) · [ChArUco 手眼标定](docs/HANDEYE.md) · [舵机 ID 对照](#硬件适配舵机-id-映射) · [启动与测试](#启动与测试)

[红块自动横向悬停](docs/HANDEYE.md#红块自动横向悬停)使用双相机定位、腕部视觉反馈和 SO-101 局部逆运动学。机械臂可从满足条件的支撑位自动抬升并分步对齐。实机模式依赖本机的标定、夹指模型和六轴限位。

[红块试抓与入盒](docs/HANDEYE.md#红块试抓与入盒)支持原位张爪、下探、负载检测和短距离试抬。固定相机确认红块升高后，可将它放回板面或搬到本机工作台的白色内衬纸盒中。

## 实机项目展示：红块视觉闭环抓取入盒

![RUA SO-ARM101 visual pick and place](docs/images/rua-pick-and-place.webp)

2027-01-01，RUA 完成 SO-ARM101 的实机视觉闭环抓取入盒：自动张爪、调直、下探、闭爪、D455 试抬确认、搬运、松爪和落点复核。搬运过程中固定相机多次被机械臂遮挡，控制器仍通过腕部视角、盒沿和关节回读完成放置。

**技术资料：** [中文实机复核与工程经验](docs/experiments/2027-01-01/README.md) · [English technical summary](docs/experiments/2027-01-01/README.en.md) · [GitHub Release v1.1.0](https://github.com/xiaoStarlight/RUA/releases/tag/v1.1.0)

RUA 通过本机 HTTP API 将 SO-ARM101 的双相机画面、关节遥测和运动控制开放给外部智能体（Agent）。Agent 可根据视觉反馈分步调整机械臂，操作者可在同一控制台上监看执行过程、接管控制或触发软件急停。

![RUA 实机工作台：左侧为 SO-ARM101 机械臂和标定板上的红色方块，右侧显示器呈现关节控制面板和相机画面](docs/images/arm_and_computer.jpg)

## 控制台：从手动示教到 Agent 执行

操作者可在控制台设置各关节限位，保存六关节基准位姿，并录制单关节试动。Agent 调用示教动作后，可对比动作前后的相机画面，观察每个关节对夹爪位置和朝向的影响。每次试动结束后，机械臂需恢复基准位姿并停稳，再进行下一次试动。

![RUA 桌面控制台：左侧为六舵机调试、位姿管理与单关节示教，右侧为腕部与侧置相机预览](docs/images/view.jpg)

*左侧并列显示各关节的实测位置与控制目标，右侧分别显示腕部相机（front）和侧置相机（side）的画面。*

## 实机演示：双视角引导的夹爪对齐

在红块对齐实验中，Agent 先通过单关节示教确认夹爪开合方向，再分步调整肩部旋转和腕部俯仰。每次调整后，Agent 重新获取双视角画面和关节遥测，复核夹爪与目标的相对位置。

![红块对齐实验：左为腕部 RGB，右为侧置 D455 彩色画面，彩色轮廓标出两侧夹指](docs/images/gripper-alignment.jpg)

*腕部视角（左）显示红块位于两指之间，侧置 RealSense D455 视角（右）显示夹爪仍悬停在红块上方。绿色和青色轮廓为实验复核标注。*

## 系统架构

外部 Agent 负责场景理解与动作决策，RUA 负责硬件通信、数据采集和指令执行。桌面界面与 API 共用串口工作线程和相机采集结果。更换 Agent 或视觉模型时，硬件驱动和操作界面可以继续使用。

| 模块 | 核心功能 |
| --- | --- |
| [Agent 接口](rua/api.py) | 通过本机 HTTP API 提供状态查询、图像获取、关节控制及位姿调用。每次启用接口时生成临时访问密钥。 |
| [运动控制](rua/hardware.py) | 基于 Seeed `scservo_sdk` 实现单关节调试和六舵机同步控制，采集位置、转速、负载、电压、温度与电流。 |
| [视觉与测距](rua/depth.py) | 使用 OpenCV 和 RealSense SDK 处理图像与深度数据。支持按 D455 彩色帧编号获取对齐深度图及相机坐标系下的三维点。 |
| [位姿管理](rua/poses.py)与[关节示教](rua/joint_tests.py) | 保存六关节位姿和运动参数。单关节示教支持从基准位姿出发、试动指定关节并恢复基准，便于对比动作前后的画面。 |
| [桌面控制台](rua/viewer.py) | 基于 PySide6 展示双相机画面、关节目标和实测状态，提供手动调姿、[独立限位设置](rua/limits.py)及全臂软件急停。 |

## 关键设计与验证

- **彩色与深度帧匹配。** Agent 可使用彩色图响应头中的 `X-Frame-Id` 查询同一帧的深度数据。指定帧过期时，接口返回 `HTTP 409`，避免将旧图像中的目标与新一帧的测距结果配对。
- **界面刷新与串口通信解耦。** 控制台根据目标位置、速度和经过时间估算滑块进度，独立显示舵机实测位置。动画刷新不触发额外的串口读写。
- **人工接管与会话隔离。** 触发软件急停后，RUA 锁定运动、撤销 Agent 会话、取消排队动作，并向六个舵机发送失能命令，逐个核对结果。解除急停后需重新授权，旧指令不会自动重放。

**离线回归测试。** [控制台与舵机测试](tests/test_servo_viewer.py)使用模拟串口和离屏 GUI，逐帧比较开关动画时的串口通信，并验证人工接管、急停及异常处理。[相机与深度测试](tests/test_camera_depth.py)使用合成 RGB-D 帧验证深度配对、无效像素处理和帧过期行为。[手眼标定测试](tests/test_handeye.py)验证只读采集、反向编号、标定板移动检查和合成外参恢复。

## 硬件适配：舵机 ID 映射

> [!IMPORTANT]
> **本项目实机的舵机 ID 顺序与 LeRobot 官方 SO-101 默认配置相反。** 本项目从夹爪向底座编号，官方默认从底座向夹爪编号。该差异仅指设备 ID，与关节旋转方向无关。

| 关节 | 本项目实机 ID | [LeRobot 默认 ID](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py) |
| --- | :---: | :---: |
| 夹爪 `gripper` | 1 | 6 |
| 腕部旋转 `wrist_roll` | 2 | 5 |
| 腕部俯仰 `wrist_flex` | 3 | 4 |
| 肘部 `elbow_flex` | 4 | 3 |
| 肩部俯仰 `shoulder_lift` | 5 | 2 |
| 肩部旋转 `shoulder_pan` | 6 | 1 |

当前版本允许 ID 1（夹爪）在未配置限位时单独调试。在官方编号下，ID 1 对应肩部旋转关节。因此，适配时需要同步修改界面、API 和底层限位逻辑，并按实际设备重新配置限位与示教位姿。

<details>
<summary>使用 AI 编程助手适配 LeRobot 默认编号（展开复制）</summary>

请将 RUA 适配到 LeRobot 官方 SO-101 默认配置：ID 1–6 依次为肩部旋转、肩部俯仰、肘部、腕部俯仰、腕部旋转、夹爪。

1. 集中管理关节映射，同步调整 `rua/viewer.py`、`rua/api.py` 和 `rua/hardware.py` 中的关节名称、状态输出、限位校验和界面提示。
2. 移除 ID 1 的未配置限位例外，所有关节均须配置限位后才能接收位置目标。禁止自动复用旧编号下的限位、位姿或示教数据。
3. 更新文档并补充两套编号的离线测试，验证 GUI、API 和底层命令指向同一物理关节。适配期间不连接或驱动实机。

</details>

## 启动与测试

当前 [启动脚本](start_servo_viewer.sh) 面向 Linux，默认使用 `~/miniforge3` 下的 `lerobot` Conda 环境和 `~/Seeed_RoboController/scservo_sdk`。安装位置不同时需调整脚本路径。D455 深度功能依赖 `pyrealsense2`。

```bash
bash start_servo_viewer.sh
```

按照[控制台使用指南](docs/USER_GUIDE.md)核对串口、关节映射和限位，分别启动两路相机。启用本机接口后，Agent 可通过 `http://127.0.0.1:8765/api/v1` 访问设备。鉴权方式、接口参数及 Python 示例见 [Agent 接口文档](docs/AI_API.md)。

**软件急停会释放力矩，机械臂可能下坠，夹爪可能松开。** 软件急停依赖串口通信，不能替代硬件急停。正常断开前请先托稳机械臂。

### 离线测试

在仓库根目录执行以下命令。测试使用模拟串口与合成图像，无需连接机械臂和相机。

```bash
conda activate lerobot
PYTHONPATH="$HOME/Seeed_RoboController${PYTHONPATH:+:$PYTHONPATH}" \
  QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
```
