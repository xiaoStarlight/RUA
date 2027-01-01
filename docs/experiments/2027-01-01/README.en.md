# RUA · SO-ARM101 Visual Closed-Loop Pick and Place

**Date:** 2027-01-01 · **Platform:** SO-ARM101 · **Project:** [RUA · Robot-Use Agent](https://github.com/xiaoStarlight/RUA)

![Three-view real-world pick and place demo](../../images/rua-pick-and-place.webp)

## Technical summary

I built RUA as an agent-facing control and observation layer for SO-ARM101 and completed the first full real-world visual closed-loop task today. The arm started from a supported pose, localized a red cube, approached it, closed the gripper, verified the lift with an RGB-D camera, carried the cube to a lined box, released it, and verified the final placement.

The key point is **feedback control rather than replaying a prerecorded joint trajectory**. After each stopped motion step, RUA reads the wrist RGB camera, fixed RealSense D455, servo positions, goals, load and current, then computes the next action from the newest observation.

## Results

- Two-round ChArUco hand-eye calibration: 30 combined poses, 0.23 px wrist reprojection RMS.
- Three physical jaw-height checks: 0.33 mm mean absolute visual error.
- Gripper contact: ID 1 measured 1656 with load magnitude 76.
- Lift verification: D455 cube-top estimates 40.03, 40.47 and 39.71 mm.
- Transport: approximately 205 mm horizontal motion while holding the cube.
- Placement: cube released onto the white liner and confirmed by three post-release fixed-camera frames.
- Closed loop: 216 observations and 214 synchronized writes; maximum older-frame age at command time was about 236 ms.

## What I learned

The arm's backlash and load-dependent static error made actuator goals insufficient as a state estimate. I added measured readback, fresh-image gating, elbow-first loading, gripper-specific geometry, contact/load checks and lift verification.

The first placement attempt stopped because the arm occluded the ChArUco board from the fixed camera. Reviewing the saved frames led to a more robust transfer mode using the wrist view, box-edge appearance, local kinematics and real-time joint readback. The final run continued even when the wrist camera temporarily saw zero board corners.

The cube was successfully placed. The final empty-gripper retreat stopped early because shoulder static error exceeded the configured tracking tolerance. I kept that result explicit, replayed the run offline, and added a separate empty-gripper clearance and post-release visual check to the next version.

See the Chinese report for the full timeline, implementation details and data links. The public release contains a 59-second edited technical demonstration with 1×/2×/4× speed labels, both original videos, and a one-page technical project PDF.
