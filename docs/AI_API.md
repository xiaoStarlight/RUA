# 本机 AI 控制接口

[项目首页](../README.zh-CN.md) · [控制台使用指南](USER_GUIDE.md) · [舵机 ID 映射](../README.zh-CN.md#硬件适配舵机-id-映射)

接口通过 GUI 中的“本机 AI 工具接口”手动启用，默认端口为 `8765`，仅监听 `127.0.0.1`。每次启用都会生成新的临时密钥；请求需包含：

```http
Authorization: Bearer <界面显示的密钥>
```

所有接口前缀为 `http://127.0.0.1:8765/api/v1`。

## 界面显示与急停

AI 指令和手动命令共用 GUI 的串口工作线程。指令发出后，GUI 根据目标、速度和经过时间在本地绘制滑块动画。动画不会轮询舵机，也不会下发中间目标。`GET /status` 读取最近一次常规遥测缓存，`position_raw` 不包含动画估算值。判断实际到位请检查有效的实测位置和运动状态。

操作员按主窗口顶部的“急停 · 全臂失能”或 `Esc` 后，程序锁住运动和使能，向 ID 1–6 发送力矩关闭并逐个核对，关闭本机 API、撤销当前会话和密钥。等待中的调用可能返回失败或断开连接，客户端应停止动作序列，避免自动重放。失能可能导致机械臂下坠或夹爪松开，请查看 GUI 的失能确认结果。

只有操作员能在 GUI 解除急停。解除本身不使能舵机，也不恢复 API。重新启用接口后需使用新密钥。普通“关闭接口”不会释放力矩。

## 获取状态

`GET /status` 返回串口连接状态、舵机 ID 与关节名称映射、ID 1–6 的最近一次遥测值、每个舵机的 `servo_limits`、全臂 `torque_hold` 状态、已保存位姿、`joint_tests` 和相机状态。当前机械臂 ID 顺序为：1 夹爪、2 腕部旋转、3 腕部俯仰、4 肘部、5 肩部俯仰、6 肩部旋转。每个舵机对象包含 `position_raw`、`speed_raw`、`load_raw`、`voltage_v`、`temperature_c`、`current_ma`、`moving` 和 `error`。舵机串口和相机仍需先在 GUI 中连接/启动。

```bash
curl -H "Authorization: Bearer $SOARM_API_TOKEN" \
  http://127.0.0.1:8765/api/v1/status
```

### 判断下达与停稳

每条动作只提交一次。工具逐 ID 核对目标寄存器和力矩，明确不符时只给该 ID 补发一次（共最多两次）。回包丢失只重读；不要在客户端重复 POST，尤其是急停、请求超时或位置停滞后。

`GET /status` 中 `servos["4"].drive` 等字段记录最近一次写入校验。没有命令记录或急停清除后为 `null`。例如：

```json
{"target_raw": 3070, "write_count": 1, "confirmed": true, "error_raw": 28, "settled": false}
```

- `target_raw` 是本次请求目标，`write_count` 为核对结束时的发送次数（0 表示尚无完成的写入记录）。`confirmed` 表示当次核对读到目标完全一致且力矩开启，不是实时力矩开关。`error_raw` = 实测位置 − 目标；无新回读为 `null`。
- `settled` 只判断普通位姿是否在目标附近停稳。需写入已确认、目标和实测均在限位内、连续两轮新回读无错误、速度和运动标志为零、两次位置差不超过 2 计数，且两次目标偏差均不超过 `pose_tolerance_raw`（30）。`servo_sample_fresh` 和 `settled` 在遥测超过 1.5 秒时为 `false`。反复读取缓存不会累积停稳次数。
- 回示教基准时核对六个 `target_raw` 与基准一致且均 `settled`，再进入下一个 ID。微动时检查实际位移；下探、闭爪和搬运还需核对双相机、深度、负载和温度。停稳本身不能证明已夹住、已离桌或无阻挡。

## 获取相机画面

- `GET /cameras/front/frame.jpg`
- `GET /cameras/side/frame.jpg`

返回最近帧的 JPEG 图像；图像约每 200 ms 更新一次。未启动或尚无图像时返回 HTTP 503。

```bash
curl -H "Authorization: Bearer $SOARM_API_TOKEN" \
  http://127.0.0.1:8765/api/v1/cameras/front/frame.jpg -o front.jpg
```

## 同帧深度和三维坐标

启动 RealSense 后，`GET /status` 中的 `cameras.side.depth` 或 `cameras.front.depth` 包含设备型号、`frame_id`、接收时间 `captured_at`、图像宽高、单位换算 `scale_mm` 和彩色相机内参 `intrinsics`。没有新鲜深度帧时为 `null`。界面是否勾选“显示深度”不影响读取。以下路径以 `side` 为例，仍需相同的 Bearer 鉴权。

- `GET /cameras/side/frame.jpg`：对齐参考彩色图。取响应头 `X-Frame-Id`，作为后续查询的 `frame_id`。`X-Frame-Timestamp` 是主机接收时间（Unix 秒）。普通彩色相机没有深度帧号。
- `GET /cameras/side/depth.png?frame_id=...`：与彩色图对齐的单通道、无损 16 位深度 PNG。按原位深解码；`0` 和 `65535` 无效，其余像素值乘响应头 `X-Depth-Scale-Mm` 得到光轴深度（mm）。不要把界面的伪彩色当测量值。
- `GET /cameras/side/point?x=320&y=240&frame_id=...`：`x,y` 为原始彩色图左上角起算的整数像素（从 0 开始）。返回 `valid`、`depth_mm`（光轴 Z）、`distance_mm`（到光心的直线距离）、`xyz_mm`（彩色相机光学坐标，右、下、前为正）。无效像素返回 `valid: false` 且三个测量字段为 `null`，不会用邻近值填补。转换成离桌高度或机械臂基座坐标需要相应的平面或外参标定。

不传 `frame_id` 时查询最新帧。深度帧自接收起有效 1 秒；指定的帧已过期或不存在时返回 HTTP 409，需重新取图。无可用深度时无帧号查询返回 503，坐标越界或参数格式错误返回 400。耗时的视觉识别建议先将彩色图和匹配的深度图一起取回，再在本地处理。

```python
import os
import cv2
import numpy as np
import requests

camera = 'http://127.0.0.1:8765/api/v1/cameras/side'
headers = {'Authorization': 'Bearer ' + os.environ['SOARM_API_TOKEN']}

def fetch(resource, **params):
    response = requests.get(f'{camera}/{resource}', headers=headers, params=params, timeout=2)
    response.raise_for_status()
    return response

color = fetch('frame.jpg')
frame_id = color.headers.get('X-Frame-Id')
if not frame_id:
    raise RuntimeError('当前彩色帧没有配对深度')
depth = fetch('depth.png', frame_id=frame_id)
point = fetch('point', x=320, y=240, frame_id=frame_id).json()
raw = cv2.imdecode(np.frombuffer(depth.content, np.uint8), cv2.IMREAD_UNCHANGED)
z_mm = raw.astype(np.float32) * float(depth.headers['X-Depth-Scale-Mm'])
z_mm[(raw == 0) | (raw == 65535)] = np.nan
print(point['xyz_mm'] if point['valid'] else '该像素无有效深度')
```

## 控制单个舵机

`POST /servo/{id}/move` 发送一个位置目标，只允许舵机 ID 1–6；位置范围 0–4095，速度参数范围 1–1000，加速度参数范围 1–100，省略时分别默认为 200 和 20。位置命令使用舵机内部速度/加速度插补。ID2–6 必须先在 GUI 设置并应用限位；ID1 夹爪未设置限位时允许 0–4095 的单独调试。当前位置回读不是单舵机命令的前提；没有回读时接口会提示动作无法确认。

限位校验针对下发目标。即使失能后实测位置落在限位外，仍可发送限位内单关节目标、六关节目标或切换到合法位姿。六个位置反馈齐全时，单舵机命令会尽可能保持其他关节，跳过越界的保持目标，不覆盖已下发的运动目标。`POST /hold` 使用实测位置作为目标，因此要求六个读数有效且符合已应用限位。

发送后会逐个核对所写关节的目标和力矩，发现不符时最多补发一次。手动运动接口的 `ok: true` 表示命令已发送，不代表实际到位；若缺少回包，`message` 会列出未确认的 ID。请通过 `GET /status` 查看实测位置。

```bash
curl -X POST -H "Authorization: Bearer $SOARM_API_TOKEN" \
  http://127.0.0.1:8765/api/v1/hold
```

六舵机快速调试目标也可通过 `POST /pose/move` 同步发送；必须包含六个 ID 的目标，且每个目标都处在 GUI 已应用的限位内。

```bash
curl -X POST \
  -H "Authorization: Bearer $SOARM_API_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"positions":{"1":1800,"2":1800,"3":1800,"4":1800,"5":1800,"6":1800},"speed":200,"acceleration":20}' \
  http://127.0.0.1:8765/api/v1/pose/move
```

```bash
curl -X POST \
  -H "Authorization: Bearer $SOARM_API_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"position": 2048, "speed": 200, "acceleration": 20}' \
  http://127.0.0.1:8765/api/v1/servo/1/move
```

## 保存位姿和一键切换

位姿在 GUI 里保存；保存时需要 ID 1–6 都有有效当前位置，且目标位姿必须在所有已应用限位内。保存的名称、六个位置和速度/加速度参数会出现在 `GET /status` 的 `saved_poses` 数组中，也可以单独调用 `GET /poses`。`POST /poses/{名称}/recall` 会通过同步写向六个舵机下发保存的位置，不要求当前位置回读。名称放入 URL 时需要 URL 编码；速度参数可在请求体中覆盖保存值。

```bash
curl -H "Authorization: Bearer $SOARM_API_TOKEN" \
  http://127.0.0.1:8765/api/v1/poses

curl -X POST \
  -H "Authorization: Bearer $SOARM_API_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{}' \
  'http://127.0.0.1:8765/api/v1/poses/%E5%AE%89%E5%85%A8%E5%88%9D%E5%A7%8B%E4%BD%8D%E5%A7%BF/recall'
```

## 单舵机功能识别

在 GUI 中对选定舵机记录六舵机基准位姿、设置限位内的试动位置并保存后，AI 可调用：

- `GET /joint-tests`：查看各 ID 的基准位置、试动目标、备注和当前测试阶段。
- `POST /joint-tests/{id}/run`：只将该舵机移到已保存的试动位置。要求六个舵机都在线且停止、当前位置与基准接近，并且基准和试动目标都在 GUI 设置的限位内。
- `POST /joint-tests/{id}/restore`：同步恢复这次试动前记录的六舵机基准位姿；有连接和有效限位即可下发，不要求当前位置回读。

AI 可在试动期间读取两路相机画面并观察 `GET /status` 中的当前位置、运动状态和测试阶段；观察完后调用 `restore`，或由用户在 GUI 点击“确认并恢复基准位姿”。试动配置和功能备注由 GUI 保存。

```bash
curl -H "Authorization: Bearer $SOARM_API_TOKEN" \
  http://127.0.0.1:8765/api/v1/joint-tests

curl -X POST -H "Authorization: Bearer $SOARM_API_TOKEN" \
  http://127.0.0.1:8765/api/v1/joint-tests/3/run

curl -X POST -H "Authorization: Bearer $SOARM_API_TOKEN" \
  http://127.0.0.1:8765/api/v1/joint-tests/3/restore
```

## Python 示例

```python
import os
import requests

base = "http://127.0.0.1:8765/api/v1"
headers = {"Authorization": f"Bearer {os.environ['SOARM_API_TOKEN']}"}

status = requests.get(f"{base}/status", headers=headers, timeout=2).json()
frame = requests.get(f"{base}/cameras/front/frame.jpg", headers=headers, timeout=2).content
result = requests.post(
    f"{base}/servo/1/move",
    headers=headers,
    json={"position": 2048, "speed": 200, "acceleration": 20},
    timeout=10,
).json()
poses = requests.get(f"{base}/poses", headers=headers, timeout=2).json()
```

命令会沿用 GUI 管理的串口连接，不会另开串口。该基础 API 暴露的是“获取观测”和“发送单关节目标”原语；视觉识别、夹取规划与动作序列由后续 AI 工具实现。
