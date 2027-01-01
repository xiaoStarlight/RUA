<p align="center">
  <a href="README.md"><kbd>🇬🇧 English</kbd></a>
  <a href="README.zh-CN.md"><kbd>🇨🇳 中文</kbd></a>
</p>

# RUA · Robot-Use Agent

**Agent interaction and robot-arm control platform for SO-ARM101**

[Console guide](docs/USER_GUIDE.md) · [Agent API](docs/AI_API.md) · [ChArUco hand-eye calibration](docs/HANDEYE.md) · [Servo ID mapping](#hardware-adaptation-servo-id-mapping) · [Start and test](#start-and-test)

[Red-block automatic horizontal hover](docs/HANDEYE.md#红块自动横向悬停) uses two-camera localization, wrist visual feedback and local SO-101 inverse kinematics. The arm can lift itself from a qualified supported pose and align in incremental steps. Real-world mode requires local calibration, a finger model and six-axis limits.

[Red-block trial pick and box placement](docs/HANDEYE.md#红块试抓与入盒) supports opening the gripper in place, visual descent, load detection and short lift verification. After the fixed camera confirms that the red block has risen, the controller can return it to the board or carry it to the white-lined box on the workbench.

## Real-world demonstration: visual closed-loop pick and place

![RUA SO-ARM101 visual pick and place](docs/images/rua-pick-and-place.webp)

On 2027-01-01, RUA completed a real-world visual closed-loop pick-and-place task on SO-ARM101: automatic gripper opening, posture alignment, descent, closure, D455 lift verification, transport, release and placement verification. Although the arm repeatedly occluded the fixed camera during transport, the controller completed placement using the wrist view, box edge and joint readback.

**Technical materials:** [Chinese experiment report](docs/experiments/2027-01-01/README.md) · [English technical summary](docs/experiments/2027-01-01/README.en.md) · [GitHub Release v1.1.0](https://github.com/xiaoStarlight/RUA/releases/tag/v1.1.0)

RUA exposes SO-ARM101's two camera streams, joint telemetry and motion control to an external agent through a local HTTP API. The agent can adjust the arm step by step from visual feedback while an operator monitors execution, takes over control or triggers the software stop.

![RUA workbench: SO-ARM101 and the calibration board with a red cube on the left, joint controls and camera views on the monitor at right](docs/images/arm_and_computer.jpg)

## Console: from manual teaching to agent execution

The console lets the operator configure joint limits, save a six-joint reference pose and record single-joint trials. After an agent requests a teaching action, it can compare camera frames before and after the motion and observe how each joint changes the gripper position and orientation. The arm must return to the reference pose and settle after every trial before the next one begins.

![RUA desktop console: six-servo debugging, pose management and single-joint teaching on the left; wrist and side camera previews on the right](docs/images/view.jpg)

*The left panel shows measured positions and command targets for each joint. The right panel shows the wrist (`front`) and side (`side`) camera views.*

## Real-world demonstration: dual-view gripper alignment

In the red-block alignment experiment, the agent first uses single-joint teaching to confirm the gripper opening direction, then adjusts shoulder rotation and wrist pitch incrementally. After each adjustment, it requests new two-view frames and joint telemetry to verify the relative position of the gripper and target.

![Red-block alignment experiment: wrist RGB on the left and fixed D455 color view on the right, with both fingers marked by colored contours](docs/images/gripper-alignment.jpg)

*The wrist view on the left shows the red block between the fingers. The fixed RealSense D455 view on the right shows the gripper hovering above the block. Green and cyan contours mark the measured geometry.*

## System architecture

The external agent handles scene understanding and action decisions; RUA handles hardware communication, data acquisition and command execution. The desktop UI and API share the serial worker and camera capture results, so the hardware driver and operator interface remain usable when the agent or vision model changes.

| Module | Core function |
| --- | --- |
| [Agent API](rua/api.py) | Local HTTP API for status queries, image retrieval, joint control and pose commands. Each enabled session receives a temporary access key. |
| [Motion control](rua/hardware.py) | Single-joint debugging and six-servo synchronized control through Seeed `scservo_sdk`, with position, velocity, load, voltage, temperature and current telemetry. |
| [Vision and depth](rua/depth.py) | OpenCV and RealSense SDK image/depth processing. A D455 depth image can be requested by the matching color-frame ID and converted to a 3D point in the camera frame. |
| [Pose management](rua/poses.py) and [joint teaching](rua/joint_tests.py) | Store six-joint poses and motion parameters. Single-joint teaching starts from a reference pose, moves one joint and restores the reference for before/after comparison. |
| [Desktop console](rua/viewer.py) | PySide6 interface for two camera views, joint targets and measured state, with manual posing, [independent limits](rua/limits.py) and a full-arm software stop. |

## Key design and validation

- **Match color and depth frames.** The agent can use the `X-Frame-Id` response header from a color image to request depth from the same D455 frame. If the requested frame has expired, the API returns `HTTP 409` instead of pairing a stale image with a new depth measurement.
- **Decouple UI refresh from serial communication.** The console estimates slider progress from target position, velocity and elapsed time while displaying measured servo position independently. Animation refresh does not trigger extra serial reads or writes.
- **Support operator takeover and session isolation.** After a software stop, RUA locks motion, revokes the agent session, cancels queued actions and sends torque-disable commands to all six servos, checking each response. Releasing the stop requires new authorization; old commands are never replayed automatically.

**Offline regression tests.** [Console and servo tests](tests/test_servo_viewer.py) use a simulated serial bus and offscreen GUI to compare serial communication frame by frame and verify operator takeover, software stop and error handling. [Camera and depth tests](tests/test_camera_depth.py) use synthetic RGB-D frames to verify depth pairing, invalid-pixel handling and frame expiry. [Hand-eye calibration tests](tests/test_handeye.py) verify read-only acquisition, reversed numbering, board-motion checks and synthetic extrinsic recovery.

## Hardware adaptation: servo ID mapping

> [!IMPORTANT]
> **The servo ID order on the hardware used by this project is the reverse of LeRobot's default SO-101 configuration.** This project numbers from the gripper toward the base; the official default numbers from the base toward the gripper. The difference concerns device IDs only, not joint rotation direction.

| Joint | Project hardware ID | [LeRobot default ID](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py) |
| --- | :---: | :---: |
| Gripper `gripper` | 1 | 6 |
| Wrist rotation `wrist_roll` | 2 | 5 |
| Wrist pitch `wrist_flex` | 3 | 4 |
| Elbow `elbow_flex` | 4 | 3 |
| Shoulder pitch `shoulder_lift` | 5 | 2 |
| Shoulder rotation `shoulder_pan` | 6 | 1 |

The current version allows ID 1 (the gripper) to be debugged separately before limits are configured. Under the official numbering, ID 1 is the shoulder rotation joint. Adapting the project therefore requires updating the UI, API and low-level limit logic together, then configuring limits and teaching poses for the actual hardware.

<details>
<summary>Prompt for adapting LeRobot's default servo numbering</summary>

Adapt RUA to LeRobot's official SO-101 configuration: IDs 1–6 correspond to shoulder rotation, shoulder pitch, elbow, wrist pitch, wrist rotation and gripper.

1. Centralize the joint mapping and update joint names, state output, limit checks and UI text in `rua/viewer.py`, `rua/api.py` and `rua/hardware.py`.
2. Remove the unconfigured-limit exception for ID 1. Every joint must have configured limits before receiving a position target. Do not automatically reuse limits, poses or teaching data from the old numbering.
3. Update the documentation and add offline tests for both mappings, verifying that the GUI, API and low-level commands address the same physical joint. Do not connect to or drive the robot during the adaptation.

</details>

## Start and test

The [startup script](start_servo_viewer.sh) targets Linux and by default uses the `lerobot` Conda environment under `~/miniforge3` and `scservo_sdk` under `~/Seeed_RoboController`. Adjust the script when these locations differ. D455 depth features require `pyrealsense2`.

```bash
bash start_servo_viewer.sh
```

Follow the [console guide](docs/USER_GUIDE.md) to verify the serial port, joint mapping and limits, then start both cameras. Once the local API is enabled, the agent can access the device at `http://127.0.0.1:8765/api/v1`. Authentication, request parameters and Python examples are documented in the [Agent API reference](docs/AI_API.md).

**The software stop releases torque, so the arm may drop and the gripper may open.** The software stop depends on serial communication and is not a substitute for a hardware emergency stop. Support the arm before disconnecting normally.

### Offline tests

Run from the repository root. The tests use a simulated serial bus and synthetic images; no robot or camera is required.

```bash
conda activate lerobot
PYTHONPATH="$HOME/Seeed_RoboController${PYTHONPATH:+:$PYTHONPATH}" \
  QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
```
