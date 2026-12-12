# Rig files for depth-to-model camera calibration

One file per physical setup: a camera, one or more arms, and a marker plate. A rig says
**where things are and how joint state arrives**. What each arm is comes from its robot
file in [configs/robots/](../../robots/README.md).

Used by `python -m vision_pipeline.apps.robot_model_calibration --rig <name> ...`, and loaded
and validated by `vision_pipeline.calibration.registration_rig`. Unknown keys are errors,
and the file name must equal `rig`. After editing, run `... rig --rig <name>`: it checks this
file and its robot files, loads the models, and prints the resolved setup.

## Keys

| Key | Required | Meaning |
|---|---|---|
| `rig` | yes | Name, equal to the file name without `.yaml`. |
| `description` | yes | One line for people. |
| `reference_frame` | yes | Frame the camera pose is reported in: the world of this rig. |
| `calibration_dir` | yes | Where results (`current.json`, `model_registration_*.json`) and capture sessions go. Relative to the repository root. |
| `camera.frame` | yes | Name of the calibrated frame, the colour optical frame. |
| `camera.serial` | yes | RealSense serial. Capture refuses any other camera. |
| `camera.stream_config` | yes | Object-selection YAML with the camera settings. Capture raises the resolution itself. |
| `plate.*` | yes | The marker grid lying flat on the table: `pattern: aruco_grid`, `markers_x` (columns), `markers_y` (rows), `marker_length_metres` (black square edge), `separation_metres` (gap), `dictionary`, and `ids` row by row. |
| `plate.height_mm` | no, null | Plate face above the reference z = 0. null means unknown. |
| `joint_state.transport` | yes | `udp` or `cpf_shm`; see below. |
| `joint_state.<option>` | per transport | See below. |
| `arms.<arm>.robot` | yes | A robot file name in `configs/robots/`. |
| `arms.<arm>.base_frame` | yes | Frame name of the arm's base, used in the printed ROS static transform. |
| `arms.<arm>.base_in_reference` | yes | `xyz` (metres) plus either `yaw_deg` or `rpy` (radians, URDF convention): the model origin in the reference frame. |
| `arms.<arm>.state.<key>` | per transport | See below. |

**What the plate is for.** It levels the scene, which fixes the camera's tilt and height,
so a search can find a first camera pose. ICP then fits robot geometry alone; the plate
enters ICP only with `--plate-in-icp`. If no view sees the plate, the table plane is
fitted to the depth instead. Its size only has to be roughly right.

## Joint-state transports

All transports only read joint state; none can command a robot. Their code is in
`vision_pipeline/calibration/joint_state_sources.py`.

| Transport | For | `joint_state` keys | `arms.<arm>.state` keys |
|---|---|---|---|
| `udp` | Robots on another PC through ROS 1 (franka_ros). Run `scripts/ros1_joint_state_bridge.py` there. | `udp_port` (default 50555) | `topic` (printed in the bridge command); `joints` (published names in model joint order; default: the robot file's `state_joints`) |
| `cpf_shm` | Robots on CPF's real-time driver on this PC (OpenArm) | `hw_dir` (openarm_hw checkout), `shm_name` | `shm_index` |

To add a transport, such as ROS 2 or libfranka, add a source class and a `TransportSpec`
to `TRANSPORTS` in that module.

## Files

| File | Setup |
|---|---|
| `franka_bimanual.yaml` | Right FR3 and left Panda on the Vention table, frame `rig`, ROS 1 read directly |
| `franka_right_arm_fr3.yaml` | The right FR3 alone, world = its `panda_link0`, ROS 1 read directly from its NUC |
| `openarm_v1_bimanual.yaml` | OpenArm v1.0 bimanual on CPF's driver, shared memory |
