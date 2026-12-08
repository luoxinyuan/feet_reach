#!/usr/bin/env bash
# Active-point-balanced force estimator loss; otherwise match the established
# selected-8 current-force-history student pipeline.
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
teacher_root="${FORCE_CACHE_SOURCE:-$PWD/outputs/20261127_221134-supermimic-jacobian-motion-selected8-contact-spring-gpu23}"
cache="$(realpath "${FORCE_CACHE:-$teacher_root/force_cache}")"
root="${OUTPUT_ROOT:-$PWD/outputs/$(date +%Y%m%d_%H%M%S)-supermimic-jacobian-motion-selected8-current-force-history-balanced-student-gpu${CUDA_VISIBLE_DEVICES//,/}}"
base="$SUPER_MIMIC_ROOT/pretrained/e11c_0220000"
task=G1/G1_supermimic_jacobian_motion_selected8_current_force_history_student
algo=supermimic_jacobian_motion8_current_force_history_balanced_student
project="${WANDB_PROJECT:-supermimic-jacobian-motion8-current-force-history-balanced-student}"
envs="${NUM_ENVS_PER_GPU:-16384}"
IFS=',' read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"

mkdir -p "$root"
root="$(realpath "$root")"
sha256sum "$cache/manifest.json" "$base/ckpt_e11c_0220000.pt" "$base/deploy_config.json" \
    "cfg/task/$task.yaml" "cfg/algo/$algo.yaml" \
    active_adaptation/learning/hierarchical/dense_force_ppo.py \
    active_adaptation/envs/mdp/commands/aligned_force_curriculum.py \
    active_adaptation/envs/mdp/supermimic_residual.py \
    active_adaptation/envs/mdp/rewards/contact_guidance.py \
    cfg/task/G1/G1_supermimic_aligned8_online_latent_increment_contact_spring_weight075.yaml \
    cfg/task/G1/G1_supermimic_aligned8_online_latent_increment_curriculum.yaml \
    > "$root/input_sha256.txt"
printf '%s\n' "$cache" > "$root/force_cache_path.txt"
{
    echo "Physical GPUs: $CUDA_VISIBLE_DEVICES"
    echo "Environments per GPU: $envs"
    echo "Training stages: teacher 4B, distill 1B, finetune 4B transitions"
    echo "Force estimator loss: equal active-point loss, threshold 1 N, inactive penalty weight 0.1"
    echo "Force estimator output: current 24-D selected-8 point forces in N"
    echo "Policy force input: raw estimated history offsets [0,1,2,4,8,16] (144-D); no force latent encoder"
    echo "Force guided reward: inherited aligned-8 contact-spring weight 0.75"
    echo "Motion curriculum and accumulated 32-D latent-increment residual: unchanged"
    echo "Dataset, force cache, frozen SuperMimic, optimizer, PPO settings: same as current-force student"
} | tee "$root/run_info.txt"

checkpoint=null
if [[ "${RESUME_PHASE:-}" == "teacher" ]]; then
    : "${RESUME_CHECKPOINT:?Set RESUME_CHECKPOINT to the latest complete teacher checkpoint}"
    : "${RESUME_FRAMES:?Set RESUME_FRAMES to the number of completed global transitions}"
    checkpoint="$RESUME_CHECKPOINT"
fi
for phase in teacher distill finetune; do
    case "$phase" in
        teacher) frames="${TEACHER_FRAMES:-4000000000}"; use_reference=true; vecnorm=train ;;
        distill) frames="${DISTILL_FRAMES:-1000000000}"; use_reference=false; vecnorm=eval ;;
        finetune) frames="${FINETUNE_FRAMES:-4000000000}"; use_reference=false; vecnorm=eval ;;
    esac
    phase_frames="$frames"
    resume_args=("start_iter=0" "resume_frames=0" "phase_frames=$phase_frames")
    if [[ "$phase" == "teacher" && "${RESUME_PHASE:-}" == "teacher" ]]; then
        if (( RESUME_FRAMES >= phase_frames )); then
            echo "RESUME_FRAMES ($RESUME_FRAMES) must be smaller than teacher budget ($phase_frames)" >&2
            exit 2
        fi
        frames=$((phase_frames - RESUME_FRAMES))
        output="$root/teacher-resume-gpu${CUDA_VISIBLE_DEVICES//,/}"
        # Iteration numbering is reset because world size changed; the checkpoint
        # preserves policy/optimizer state and resume_frames preserves schedules.
        resume_args=("start_iter=0" "resume_frames=$RESUME_FRAMES" "phase_frames=$phase_frames")
    else
        output="$root/$phase"
    fi
    if (( frames < envs * ${#gpus[@]} * 32 )); then
        echo "$phase must contain at least one full rollout batch" >&2
        exit 2
    fi
    mkdir "$output"
    export WANDB_DIR="$output/wandb"
    echo "Starting $phase ($frames transitions), checkpoint $checkpoint"
    "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="${#gpus[@]}" scripts/train.py \
        "task=$task" "algo=$algo" "algo.phase=$phase" \
        "task.command.force_cache=$cache" "task.num_envs=$envs" \
        "task.command.latent_curriculum_enabled=$use_reference" "task.action.seed_from_reference=$use_reference" \
        "total_frames=$frames" "checkpoint_path=$checkpoint" "vecnorm=$vecnorm" \
        "${resume_args[@]}" save_interval=50 skip_final_eval=true \
        "hydra.run.dir=$output" \
        "wandb.mode=${WANDB_MODE:-online}" "wandb.project=$project" \
        "wandb.run_name=$(basename "$root")-$phase" "$@" 2>&1 | tee "$output/train.log"
    checkpoint_source="$(sed -n 's/^.*Saved checkpoint to //p' "$output/train.log" | tail -n 1)"
    if [[ -z "$checkpoint_source" || ! -f "$checkpoint_source" ]]; then
        echo "Could not locate the $phase checkpoint reported by train.py: $checkpoint_source" >&2
        exit 1
    fi
    checkpoint="$output/checkpoint_final.pt"
    cp "$checkpoint_source" "$checkpoint"
    printf '%s\n' "$checkpoint" > "$root/${phase}_checkpoint.txt"
done
printf '%s\n' "$checkpoint" > "$root/final_checkpoint.txt"
echo "Training finished: $root"
