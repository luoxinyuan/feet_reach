#!/usr/bin/env bash
# Train the selected-8 teacher with both estimators, then distill and fine-tune.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export SUPER_MIMIC_ROOT="${SUPER_MIMIC_ROOT:-/home/xl521/supermimic_force_transition}"
export PYTHONPATH="${ISAACLAB_ROOT:-/home/xl521/IsaacLab}/source/isaaclab:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MEMPATH="${MEMPATH:-$PWD/dataset}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1
export ACTIVE_ADAPTATION_DISABLE_TORCH_COMPILE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

python_bin="${PYTHON_BIN:-/home/xl521/software/miniconda3/envs/gentle/bin/python}"
teacher_root="$PWD/outputs/20261127_221134-supermimic-jacobian-motion-selected8-contact-spring-gpu23"
cache="$(realpath "${FORCE_CACHE:-$teacher_root/force_cache}")"
root="${OUTPUT_ROOT:-$PWD/outputs/$(date +%Y%m%d_%H%M%S)-supermimic-jacobian-motion-selected8-student-gpu${CUDA_VISIBLE_DEVICES//,/}}"
base="$SUPER_MIMIC_ROOT/pretrained/e11c_0220000"
task=G1/G1_supermimic_jacobian_motion_selected8_student
algo=supermimic_jacobian_motion8_student
project="${WANDB_PROJECT:-supermimic-jacobian-motion8-contact-spring}"
envs="${NUM_ENVS_PER_GPU:-16384}"
IFS=',' read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"

mkdir -p "$root"
root="$(realpath "$root")"
sha256sum "$cache/manifest.json" "$base/ckpt_e11c_0220000.pt" "$base/deploy_config.json" \
    "cfg/task/$task.yaml" "cfg/algo/$algo.yaml" \
    active_adaptation/learning/hierarchical/dense_force_ppo.py \
    active_adaptation/envs/mdp/commands/aligned_force_curriculum.py \
    active_adaptation/envs/mdp/supermimic_residual.py > "$root/input_sha256.txt"
printf '%s\n' "$cache" > "$root/force_cache_path.txt"
printf 'GPUs %s, %s environments per GPU, W&B project %s\n' "$CUDA_VISIBLE_DEVICES" "$envs" "$project"

checkpoint=null
for phase in teacher distill finetune; do
    case "$phase" in
        teacher) frames="${TEACHER_FRAMES:-4000000000}"; use_reference=true; vecnorm=train ;;
        distill) frames="${DISTILL_FRAMES:-1000000000}"; use_reference=false; vecnorm=eval ;;
        finetune) frames="${FINETUNE_FRAMES:-4000000000}"; use_reference=false; vecnorm=eval ;;
    esac
    if (( frames < envs * ${#gpus[@]} * 32 )); then
        echo "$phase must contain at least one full rollout batch" >&2
        exit 2
    fi
    output="$root/$phase"
    mkdir "$output"
    echo "Starting $phase ($frames transitions), checkpoint $checkpoint"
    "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="${#gpus[@]}" scripts/train.py \
        "task=$task" "algo=$algo" "algo.phase=$phase" \
        "task.command.force_cache=$cache" "task.num_envs=$envs" \
        "task.command.latent_curriculum_enabled=$use_reference" "task.action.seed_from_reference=$use_reference" \
        "total_frames=$frames" "checkpoint_path=$checkpoint" "vecnorm=$vecnorm" \
        save_interval=50 skip_final_eval=true "hydra.run.dir=$output" \
        "wandb.mode=${WANDB_MODE:-online}" "wandb.project=$project" \
        "wandb.run_name=$(basename "$root")-$phase" "$@" 2>&1 | tee "$output/train.log"
    mapfile -t checkpoints < <(find "$output" -type f -name checkpoint_final.pt)
    if (( ${#checkpoints[@]} != 1 )); then
        echo "Expected a single $phase final checkpoint in $output" >&2
        exit 1
    fi
    checkpoint="${checkpoints[0]}"
    printf '%s\n' "$checkpoint" > "$root/${phase}_checkpoint.txt"
done
printf '%s\n' "$checkpoint" > "$root/final_checkpoint.txt"
echo "Training finished: $root"
