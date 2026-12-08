# G1 torso force points

[Torso-8 layout](../../cfg/force_layouts/observable8_torso.json) uses the chest, upper back, both hands, both outer upper arms, and both distal forearms. Chest and upper back share `torso_link`. The simulator applies their net force and the sum of their moments about the link origin. The policy and estimator retain separate force channels for the two points.

## Force sensitivity

![G1 force sensitivity heatmap with a torso surface comparison](force_sensitivity.png)

The bold rows show the earlier layout with the pelvis. Torso-8 replaces that point with the high chest point. Each value measures the direct torque on the 29 actuated joints for a 10 N force, in N·m. The [torso surface scores](torso_surface.csv) pool the mirrored sides. The [audit script](../../scripts/force_mapping_eval/evaluate_force_sensitivity.py) takes the SuperMimic deployment config, the original Ours force manifest, and the fixed-anchor spring result directory containing `traces.npz` and `result.json`.

## Train Torso-8

Run from the repository root in the existing Isaac Lab and SuperMimic environment. Set `PYTHON_BIN`, `SUPER_MIMIC_ROOT`, `ISAACLAB_ROOT`, and `MEMPATH` for the machine when needed. The launcher also reads the original motion-selection and calibration files and the synthesis checkpoint at the `artifacts/` paths defined in the script. Those research inputs and the motion datasets must be available locally.

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5 \
  FORCE_LAYOUT=cfg/force_layouts/observable8_torso.json \
  bash scripts/train_supermimic_jacobian_motion_observable8_student.sh
```

The launcher rebuilds and calibrates the force cache, then runs the same teacher, distillation, and student fine-tuning stages as Ours. Each GPU uses 16,384 environments by default. The stage budgets are 4B, 1B, and 4B transitions. W&B uses online mode by default.

## Resume the balanced force estimator on another GPU set

Use the last complete teacher checkpoint and the global `env_frames` value logged immediately after it was saved. The [balanced-estimator launcher](../../scripts/train_supermimic_jacobian_motion8_current_force_history_balanced_student_gpu23.sh) loads the policy and optimizers and keeps the curriculum indexed by global frame count.

```bash
CUDA_VISIBLE_DEVICES=6,7 RESUME_PHASE=teacher \
  RESUME_CHECKPOINT=/path/to/checkpoint_550.pt RESUME_FRAMES=1679818752 \
  OUTPUT_ROOT=/path/to/run \
  bash scripts/train_supermimic_jacobian_motion8_current_force_history_balanced_student_gpu23.sh
```
