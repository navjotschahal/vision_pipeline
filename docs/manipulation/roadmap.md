# Vision-driven manipulation on the FR3: roadmap

Started 2026-12-11, after the first closed loop on hardware: click an object, the FR3 follows
it. This file is the plan from there to learned, vision-and-touch manipulation, in four
stages. Each stage is **built and measured in simulation first**; the hardware run only
validates what the sim already showed. Keep the progress log at the end current.

Ownership follows the machines:

| | Repo | Machine | Owns |
|---|---|---|---|
| Perception | `vision_pipeline` (this repo) | GPU PC, RealSense D435I `146322071247` | calibration, selection and tracking, object geometry, the sim camera |
| Control | CPF (`virtual_skin_poc`) | NUC next to the FR3 | passive-DS controller, skills (follow, touch, ...), safety, contact estimation |

Nothing that commands the robot lives in this repo. The two sides meet only at the topics in
section 0.

---

## 0. Where we are (verified on hardware, 2026-12-11)

```
GPU PC  RealSense ─► EfficientTAM mask (click-seeded, tracked) ─► filtered 3-D surface points
        ─► × world_from_camera (calibrations/franka_right_arm_fr3/current.json) ─► panda_link0
        ─► median of 5 frames ─► /vision_pipeline/target, /vision_pipeline/support ─┐
NUC     attractor_follow.py (200 Hz): goal = clip(target + 0.15 ẑ, box);           ◄┘
        x* ramps toward goal ≤ 5 cm/s; hold if no target 0.5 s; free if lag > 80 mm
        ─► /passive_ds_controller/desired_pose
        passive_ds_controller (1 kHz torque): ẋ_des = k (x* − x), F = −D (ẋ − ẋ_des)
```

**Calibration.** Depth-to-model ICP of the FR3's visual meshes against RealSense depth
(`apps/robot_model_calibration`, guide in `docs/calibration/robot-model-calibration.md`).
Current result: 4 poses, RMS 5.0 mm, leave-one-pose-out 9.9 mm / 0.38°. The capture session
stays local (`calibrations/franka_right_arm_fr3/registration_sessions/`, git-ignored).

**Controller law** (CPF `passive_ds_core.cpp`, Kronander & Billard passive DS). Linear
attractor `ẋ_des = k (x* − x)`, k = 12.24 /s, |ẋ_des| ≤ 0.65 m/s; damping D = 49 N·s/m along
and across the flow. Stiffness near the target λk ≈ 600 N/m, force ceiling λ·v_max ≈ 32 N,
tracking lag at 5 cm/s ≈ v/k ≈ 4 mm. Orientation: same form, gain 3.54, damping 14.14.

**Contracts** (all `geometry_msgs/PoseStamped`, frame `panda_link0`, +z up):

| Topic | Publisher | Meaning |
|---|---|---|
| `/vision_pipeline/target` | `apps/object_target_publisher` | object top-surface centre (`--point top`, default) or visible-surface centroid (`--point centroid`); not published while tracking is lost |
| `/vision_pipeline/support` | same | table point directly below the target; only while a level support plane is found |
| `/passive_ds_controller/desired_pose` | CPF skill | the attractor x*; first message leaves free mode. Controller must run with `use_attractor:=true` |
| `/passive_ds_controller/set_free` | CPF skill / operator | `true` hands the arm back |
| `/franka_state_controller/franka_states` | franka_control | robot state, `O_T_EE` = hand TCP |

**Known limits.** Position only (no orientation, no velocity); the published stamp is this
PC's wall clock and is not synchronised with the NUC; end-to-end latency is unmeasured; one
object at a time; the vision target is the visible surface, so occlusion by the hand
corrupts it near contact.

**Run it.** NUC: robot bringup, then
`roslaunch cpf_hardware passive_ds_controller.launch use_attractor:=true`, then
`rosrun cpf_hardware attractor_follow.py [--workspace X0 Y0 Z0 X1 Y1 Z1]`.
GPU PC: `.venv/bin/python -m vision_pipeline.apps.object_target_publisher --rig franka_right_arm_fr3`.
The PC's firewall must let `10.42.0.1` reach TCP 45100–45101.

---

## Working rule: sim first, hardware validates

Every stage starts from a **sim twin** that speaks the same contracts as the hardware, so a
skill or policy moves to the robot without code changes:

- **Scene.** MuJoCo FR3 (`configs/robots/franka_fr3.yaml` → menagerie `fr3.xml`), table at the
  measured height, objects of known size.
- **Camera.** A MuJoCo camera at `current.json`'s `world_from_camera`, with the same
  intrinsics (`camera_matrix` at 1280×720: `fovy = 2·atan(360 / fy)`). Render RGB and metric
  depth into the same aligned RGB-D frame contract the RealSense source produces, so the
  selection pipeline, geometry and publisher run unchanged. `apps/openarm_rgbd_sim.py` is the
  pattern for MuJoCo + calibration loading.
- **Robot.** The same passive-DS law (CPF's core, or its Python twin in CPF `src/controllers`)
  under MuJoCo torque control at 1 kHz, reading the same topics or the same in-process
  interface.
- **Parity check.** Render the twin at a real capture's joint state and compare depth with
  the real frame (the calibration residual images already do this). The depth residual is the
  sim-to-real gap; track it whenever the camera or the model changes.
- **Ground truth.** The sim knows the object pose exactly, so every vision error is measurable
  there. Hardware numbers are then judged against the sim's.

Deliverables in this repo for the twin: a sim RGB-D source that renders from a rig and its
calibration, and a launcher that runs `object_target_publisher` on it.

---

## Stage 1: touch (now)

Hover over the selected object, descend, make light contact on its top surface, retreat, and
report where contact happened against where vision said it would.

**Vision side (this repo), written 2026-12-11, not yet run on hardware.**
`/vision_pipeline/target` defaults to the **top-surface centre**: height = 95th percentile of
the object's points in the base frame, x/y = mean of the points within 1 cm of it. On a
synthetic 6×4×8 cm box this lands within 3 mm of the true top centre, where the old centroid
was 13 mm toward the camera and 17 mm low. `/vision_pipeline/support` gives the table below
it; the overlay draws both and prints the object's height above the table.

**Robot side (CPF), the touch skill.** Phases, each reusing what `attractor_follow.py` and
`box_pick.py` already do:

1. *Approach.* Hover at target + standoff (follow logic, workspace box, ≤ 5 cm/s ramp).
2. *Freeze.* Once settled, take the median target over ~0.5 s and stop listening: near
   contact the hand occludes the object and the mask can leak onto the gripper.
3. *Descend.* Ramp x* down at 1–2 cm/s toward top − 2 cm, never below support z + 1 cm.
4. *Contact.* "Pushing and not moving" (from `box_pick.py`): penetration
   pen = (x − x*)·ẑ above a threshold while travel over a short window stays below ε.
   Force ≈ λk·pen ≈ 600 N/m · pen, so 5 mm ≈ 3 N. Optionally confirm with
   `O_F_ext_hat_K` or CPF's contact estimate.
5. *Dwell, retreat* to the hover point, then hold or free.
6. *Report.* Contact z − vision top z, contact x/y − vision x/y.

Abort: no contact by top − 3 cm, lag above the limit, any robot error. Touch with the gripper
closed (or a probe) so the contact point is the TCP.

**Measure.** 10 touches spread over the workspace → x/y and z error per position. A smooth
spatial trend is calibration; scatter is segmentation. Do the same 10 in sim first (there the
calibration is exact, so sim error = the vision floor).

**Exit.** 10/10 on hardware within 1 cm in x/y and 5 mm in z, with no unintended aborts.

**1b, grasp (after touch).** Yaw from PCA of the top cap (vision adds orientation to the
target), `franka_gripper` move/grasp: pre-grasp above, descend, close, lift 5 cm.

---

## Stage 2: vision-feedback dynamical systems (learn, then build)

Stage 1 uses vision as a slow setpoint. Here vision closes the loop inside the DS: the
object's estimated state shapes the flow, with stability and passivity kept.

### 2a. Learn: one topic at a time, each with a sim exercise

| # | Topic | Read | Sim exercise |
|---|---|---|---|
| 1 | DS as motion generators: equilibria, Lyapunov stability, linear vs nonlinear DS | Billard, Mirrazavi, Figueroa, *Learning for Adaptive and Reactive Robot Control: A Dynamical Systems Approach*, MIT Press 2022 | Linear attractor with anisotropic A; plot V(t) = ½‖x − x*‖² |
| 2 | Passive interaction control: why F = −D(ẋ − f(x)) is passive for conservative f | Kronander & Billard, "Passive Interaction Control With Dynamical Systems", IEEE RA-L 2016 | Log the energy flow into the robot with a fixed vs a jumping x*; see passivity break on the jump |
| 3 | Energy tanks for time-varying / non-conservative DS | Ferraguti, Secchi, Fantuzzi, "A Tank-Based Approach to Impedance Control with Variable Stiffness", ICRA 2013 | Add a tank; target moving at 10 cm/s; plot the tank level |
| 4 | Moving targets and interception: feedforward ẋ_des = ṗ + k(p − x) | Salehian, Khoramshahi, Billard, "A Dynamical System Approach for Softly Catching a Flying Object", IEEE T-RO 2016 | Object on a sim conveyor; steady error with and without feedforward |
| 5 | State estimation and delay: constant-velocity Kalman filter, latency compensation, clock sync | any Kalman filter text; chrony for PC clock sync | Inject known camera delays; measure error vs delay with and without prediction |
| 6 | Obstacle avoidance by modulation | Khansari-Zadeh & Billard, "A Dynamical System Approach to Realtime Obstacle Avoidance", Autonomous Robots 2012; Huber, Billard, Slotine, "Avoidance of Convex and Concave Obstacles With Convergence Ensured Through Contraction", IEEE RA-L 2019 | Table and a second object, from vision, as obstacles |
| 7 | Learning DS from demonstration | Khansari-Zadeh & Billard, "Learning Stable Nonlinear Dynamical Systems With Gaussian Mixture Models" (SEDS), IEEE T-RO 2011; Figueroa & Billard, "A Physically-Consistent Bayesian Non-Parametric Mixture Model for Dynamical System Learning" (LPV-DS), CoRL 2018 | Demos in sim → LPV-DS → reach a vision target |
| 8 | Context: image-based vs position-based visual servoing | Chaumette & Hutchinson, "Visual Servo Control, Part I: Basic Approaches", IEEE RA Magazine 2006 | Compare with the position-based loop used here |

Write a short note per topic in the progress log: what it means for this rig, and the sim
numbers.

### 2b. Build

- **Vision (this repo).** An object state estimator: position, velocity, covariance and the
  capture timestamp (RealSense frame time, not publish time); a latency report from capture to
  publish; obstacles (table plane, other segmented objects) as simple shapes. Message choice:
  `PoseWithCovarianceStamped` + `TwistStamped`, or one custom message once the content
  settles.
- **Control (CPF).** The DS computed from the object state with feedforward, tank and
  modulation. A DS computed outside the controller feeds the controller's direct-velocity
  input (`use_attractor:=false`, `desired_twist`); attractor mode stays for setpoints.

**Exit.** Track an object moved by hand at up to 10 cm/s with under 2 cm steady error; tank
never empties; same numbers in sim and on hardware.

---

## Stage 3: selection and intent by reasoning

Replace the click with an instruction: "touch the red box", "push the cup to the left".

- **Vision (this repo).** A selection-source seam: click | text prompt (open-vocabulary
  detector; see the grounding models in `docs/learning/pattern-b-learning-plan.md`) | VLM
  pointing. Its output seeds EfficientTAM exactly as a click does; geometry and contracts
  stay the same.
- **Reasoning.** A VLM turns instruction + image into a structured intent:
  `{object, skill: touch | grasp | push | follow, parameters}`. A validator checks it against
  the skill library's schema before anything moves.
- **Control (CPF).** The skill library from stages 1–2 behind that schema.
- **Sim.** Multi-object scenes with scripted instructions; success = right object and right
  skill, measured automatically.

**Exit.** ≥ 90 % correct object and skill on a 20-instruction set in sim, then 10
instructions on hardware.

---

## Stage 4: learning with vision and touch

- **Data.** Log every run, sim and hardware alike: RGB-D or masks plus object state, robot
  state, commands, CPF contact estimates (location, force), all on one clock. One episode per
  directory, aligned on capture time.
- **Policy structure.** The passive DS stays as the safety layer; the policy outputs DS
  parameters, attractor offsets or damping (a residual on a known-stable controller), not raw
  torques.
- **Sim training.** The twin with domain randomisation: camera pose within the calibration
  uncertainty (±1 cm, ±0.4°), depth noise, latency, friction, object mass. Touch comes from
  CPF estimates computed on sim contact forces, so the observation is the same on hardware.
- **Hardware.** Validation runs only, with every safety layer of stage 0 still in place.

**Exit.** The learned policy beats the hand-designed stage 1/2 skill on a defined task, in
sim and then on hardware.

---

## Cross-cutting

- **Calibration upkeep.** Recalibrate whenever the camera moves. Aim for ≥ 6 distinct poses
  (leave-one-pose-out under 5 mm). Solve without `--no-current`, or the publisher keeps the
  old result.
- **Timing.** Measure capture → mask → publish → controller before stage 2; it bounds the
  speed a vision-feedback DS can follow.
- **Safety layers.** Vision: nothing published when tracking is lost. Skill: workspace box,
  ramped x*, hold on lost target, lag abort, preflight. Controller: speed cap, torque and
  torque-rate limits, joint-limit barrier. Robot: reflexes and the stop button.

---

## Progress log

- **2026-12-11.** Stage 0 on hardware: FR3 calibrated (4 poses, 5.0 mm RMS), click → track →
  follow works. Found and fixed on the way: the controller must run with
  `use_attractor:=true`; `attractor_move.py`'s orthonormality check was below Desk's 4-digit
  `F_T_NE` rounding. Stage 1 vision side written (top-surface target, support topic), not yet
  run on hardware.
