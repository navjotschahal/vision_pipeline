# Robot description files

One file per arm model. A robot file says **what an arm is**: the model that draws it, the
joints that move it, and its flange. It says nothing about where the arm stands or how its
joint angles arrive; that belongs in a rig file
([configs/calibration/registration/](../calibration/registration/README.md)). The same robot
file serves every rig that has that arm.

Loaded and validated by `vision_pipeline.calibration.robot_description`. Unknown keys are
errors, and the file name must equal `robot`.

| Key | Required | Meaning |
|---|---|---|
| `robot` | yes | Name, equal to the file name without `.yaml`. Rigs refer to it. |
| `description` | yes | One line for people. |
| `model.xml` | yes | MuJoCo MJCF file. `~` expands; relative paths are from the repository root. |
| `model.joints` | yes | Model joint names from base to flange. Joint angles are always given in this order. |
| `model.flange_body` | yes | Last body of the chain. The joints between the model origin and this body must be exactly `model.joints`. |
| `model.visual_geom_group` | no, 2 | Geom group of the visual meshes. MuJoCo Menagerie uses 2 for visual and 3 for collision. |
| `model.exclude_bodies` | no, [] | Glob patterns of bodies to leave out, for example a hand that is not mounted, or the other arm in a shared scene. |
| `state_joints` | no, `model.joints` | Joint names a controller usually publishes, in `model.joints` order. A rig can override it per arm. |

Which parts move: a body with no joint between it and the model origin (the mounting link)
is static. It is drawn even when no joint state is available. Every other selected body
moves with the joints.

## Files

| File | Arm | Model |
|---|---|---|
| `franka_fr3.yaml` | Franka Research 3, bare flange | Menagerie `franka_fr3/fr3.xml` |
| `franka_panda.yaml` | Franka Emika Panda, bare flange | Menagerie `franka_emika_panda/panda_nohand.xml` |
| `openarm_v1_right.yaml` | OpenArm v1.0 right arm and torso | CPF `scene_sim_openarm_bimanual.xml` |
| `openarm_v1_left.yaml` | OpenArm v1.0 left arm | the same scene, without the torso |

## Adding a robot

1. Find or write its MJCF. Check it by loading it in MuJoCo and listing its bodies, joints
   and geom groups.
2. Copy the closest file here, rename it, and fill in the keys.
3. Run `python -m vision_pipeline.apps.robot_model_calibration rig --rig <a rig using it>`.
   It loads the model, checks the joint chain, and prints the sampled surface per part.
