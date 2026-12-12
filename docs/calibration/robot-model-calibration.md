# Camera-to-robot calibration by depth-to-model registration (any robot)

One tool calibrates a fixed RGB-D camera to any arm, or set of arms, that has a MuJoCo
model. Nothing in the code names a robot. Robots and setups are configuration files:

```
configs/robots/<robot>.yaml                   what an arm IS: model, joints, flange
configs/calibration/registration/<rig>.yaml   one setup: camera, which robots stand where,
                                              plate, how joint state arrives
```

```bash
.venv/bin/python -m vision_pipeline.apps.robot_model_calibration --rig <rig> rig       # validate and print
.venv/bin/python -m vision_pipeline.apps.robot_model_calibration --rig <rig> state     # joint stream + FK
.venv/bin/python -m vision_pipeline.apps.robot_model_calibration --rig <rig> capture   # views, then solve
.venv/bin/python -m vision_pipeline.apps.robot_model_calibration solve --session <dir> [--no-save]
.venv/bin/python -m vision_pipeline.apps.robot_model_calibration residuals --session <dir>
```

Shipped rigs: `franka_bimanual` (right FR3, left Panda) and `openarm_v1_bimanual`. The
schemas are documented next to the files:
[robot files](../../configs/robots/README.md) and
[rig files](../../configs/calibration/registration/README.md). Unknown keys are errors.
After any edit, `rig` checks the files and prints the resolved setup.

Nothing here commands motion. Every joint-state transport only reads.

## How it works

1. **Capture.** A view is taken when every arm has been still for 0.8 s and at least one
   flange has moved 8 cm or turned 15° since every earlier view. Each view stores
   median depth over 15 frames, the joint angles, and the plate corners averaged over
   those frames.
2. **Localize.** The marker plate lying on the table gives the table plane, which fixes the
   camera's roll, pitch and height. If no view sees the plate, the plane is fitted to the
   depth. An FFT correlation of voxelized depth against the posed model searches heading
   and position along the table. The peaks are re-scored against the depth image, and the
   best distinct ones go to ICP.
3. **Fit.** Robust point-to-plane ICP aligns the depth to the model's visual meshes, posed
   with the recorded joint angles, over all views at once. The candidate that fits the
   most depth points within 1 cm wins. The plate is not part of the fit unless you pass
   `--plate-in-icp`.
4. **Check.** The result reports leave-one-out stability (with 3 or more views),
   observability per direction, a solve per arm alone, and a depth-image consistency count.
   `residuals` draws every depth pixel coloured by its distance to the model.
5. **Output.** `<calibration_dir>/current.json` and `model_registration_<time>.json` give
   `world_from_camera` in the rig's reference frame, and the camera in each arm's own base
   frame with a ready-made ROS `static_transform_publisher` line. The fields `world_frame`,
   `camera_frame` and `camera_serial` keep the file loadable by `load_extrinsic_file`,
   which the OpenArm teleop and `cpf_box_handoff` use.

| Layer | Module | Robot-specific? |
|---|---|---|
| Config reading, strict | `calibration/config_reader.py` | no |
| Robot files | `calibration/robot_description.py` | no; data in `configs/robots/` |
| Rig files | `calibration/registration_rig.py` | no; data in `configs/calibration/registration/` |
| Joint-state transports (`udp`, `cpf_shm`) | `calibration/joint_state_sources.py` | no; one class per transport |
| Model surface from MJCF | `calibration/model_cloud.py` (`MultiArmSurfaceModel`) | no |
| Table plane and coarse search | `calibration/coarse_registration.py` | no |
| ICP solver | `calibration/cloud_registration.py` | no |
| App | `apps/robot_model_calibration.py` | no |
| ROS 1 bridge, runs on the robot PC | `scripts/ros1_joint_state_bridge.py` | no |

## Adding a robot or a setup

- **A new arm model:** add `configs/robots/<robot>.yaml`, following its README, then
  run `rig` on a rig that uses it.
- **A new setup:** copy the closest rig file, give it the same name as the file, and
  fill in the camera, plate, transport and arms. Put each arm's base pose in the reference
  frame.
- **A new joint-state transport (ROS 2, libfranka, ...):** add one source class and a
  `TransportSpec` in `joint_state_sources.py`. No other code changes.

## Franka (`franka_bimanual`)

The right arm is an FR3 (MuJoCo Menagerie `franka_fr3`) and the left a Panda (Menagerie
`franka_emika_panda/panda_nohand.xml`). The menagerie lives in
`~/Desktop/work/cpf/mujoco_menagerie`, but CPF's `rsync.sh` does not copy it. On a new PC:

```bash
cd ~/Desktop/work/cpf && git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie && git sparse-checkout set franka_emika_panda franka_fr3
```

1. Link this PC to the Franka PC (`ros_master` is 10.42.0.1 in `/etc/hosts`). On the Franka
   PC, run the bridge. `state` and `capture` print the exact command:
   `python3 ros1_joint_state_bridge.py --to <this-pc>:50555 right=/franka_right/franka_state_controller/joint_states left=/franka_left/franka_state_controller/joint_states`
2. Run `state`. If it reports other joint names, for example `panda_joint1..7` for the FR3
   because of how its controller's `arm_id` is set, put them in `arms.right.state.joints`.
3. Lay the plate flat on the table, as close to the camera as convenient. Detection at the
   robot bases, about 2 m away and seen nearly edge-on, is intermittent. Run `capture`,
   guide both arms through 6 to 10 clearly different poses, letting go each time, then
   press q.
4. Still to verify in the rig file: the tape-measured base poses, the FR3's frame and
   joint names against CPF's latest commit, and the 3 x 2 plate's tag size. Depth suggests
   about 56.4 mm, against the configured 60 mm, which matters only for localization.

## OpenArm (`openarm_v1_bimanual`)

The joint state comes from CPF's driver shared memory (`cpf_shm`), so start the drivers as
for the older `openarm_model_calibration` app. The robot files select the right arm with
the torso and the left arm from CPF's single bimanual scene. A test checks that this
describes the same posed surfaces as the OpenArm-only model.

**Checked on real data.** Session `20261120_194849_right_left`, which produced the
2026-11-20 calibration, re-solved with `--no-save`:

| Run | Camera position (m) | Heading / pitch / roll (deg) |
|---|---|---|
| Old app result | 0.900, 0.824, 0.756 | -112.9 / 18.3 / 11.0 |
| Generic, old settings (plate tilt in ICP, same start, 30 mm / 3° prior) | 0.898, 0.832, 0.736 | -112.8 / 17.4 / 10.8 |
| Generic default (no start, plate only localizes) | 0.886, 0.832, 0.789 | -112.1 / 18.1 / 13.7 |

The search finds the right basin with no starting pose. The remaining 3 cm in height and
2.7° in roll lie along the session's weakest direction: only 18% of the model was visible,
and the left arm alone is off by 16 cm. This session is thin, not wrong. More varied arm
poses would pin it from robot geometry alone; until then `--plate-in-icp` reproduces the
old app. Old sessions are read as-is: `solve --rig openarm_v1_bimanual --session <old dir>`.

## Reading a result

| Line | Healthy |
|---|---|
| point-to-plane RMS | 3 to 8 mm at 1 to 2.5 m (D435 depth noise grows with distance squared) |
| observability | the weakest direction above about 0.02; otherwise add views with more varied arm poses |
| leave-one-out (3 or more views) | a few mm, below about 0.3° |
| `<arm> alone` | a few mm from the joint solve; much more means that arm is barely seen, or its base pose in the rig file is off |
| `WARNING: a different pose ...` | must not appear; capture more distinct poses |

Accuracy: at 2 m the D435's depth noise is about 1.5 cm per pixel, and its scale error can
bias the result by a centimetre. A camera at 1 to 1.2 m, looking down 25 to 35°,
roughly quarters the noise.
