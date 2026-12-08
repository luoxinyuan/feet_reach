#!/usr/bin/env bash
# Rebuild the Ours force cache for the observable layout, then run the Ours student pipeline.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export MEMPATH="${MEMPATH:-$PWD/dataset}"
export PYTHON_BIN="${PYTHON_BIN:-/home/xl521/software/miniconda3/envs/gentle/bin/python}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

root="${OUTPUT_ROOT:-$PWD/outputs/$(date +%Y%m%d_%H%M%S)-supermimic-jacobian-observable8-student-gpu${CUDA_VISIBLE_DEVICES//,/}}"
mkdir -p "$root"
root="$(realpath "$root")"
cache="$root/force_cache"
layout="$root/force_layout.json"
source_layout="${FORCE_LAYOUT:-cfg/force_layouts/observable8.json}"
if [[ -e "$layout" ]]; then
    cmp "$source_layout" "$layout"
else
    cp "$source_layout" "$layout"
fi
study="$PWD/artifacts/surface_contact_study/coverage000_boundary_fixed_20261122"
synthesis="$PWD/artifacts/force_mapping_eval/20261127_jacobian_aligned40_net_seed11"
selection="$PWD/artifacts/force_mapping_eval/20261127_shared_3kp_8kp_scorers/report.json"
reference="$PWD/artifacts/force_mapping_eval/20261111_v2_root_valid/data.npz"
IFS=',' read -r -a cards <<< "$CUDA_VISIBLE_DEVICES"
builder=("$PYTHON_BIN" -m scripts.force_mapping_eval.cache_jacobian_motion8
         --dataset "$MEMPATH" --output "$cache")

if [[ ! -e "$cache/manifest.json" ]]; then
    if [[ ! -e "$cache/build.json" ]]; then
        CUDA_VISIBLE_DEVICES="${cards[0]}" "${builder[@]}" --init --workers "${#cards[@]}" \
            --study "$study" --solver "$synthesis/synthesis_models.pt" --result "$synthesis/report.json" \
            --state-reference "$reference" --motion-based-result "$selection" --layout-points "$layout"
    fi
    workers=()
    for rank in "${!cards[@]}"; do
        if [[ ! -s "$cache/worker$rank.json" ]]; then
            CUDA_VISIBLE_DEVICES="${cards[rank]}" "${builder[@]}" --worker "$rank" \
                > "$cache/worker$rank.log" 2>&1 &
            workers+=("$!")
        fi
    done
    failed=0
    for pid in "${workers[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        echo "Force cache build failed. See $cache/worker*.log" >&2
        exit 1
    fi
    "${builder[@]}" --finalize
fi

export FORCE_CACHE="$cache" OUTPUT_ROOT="$root"
exec bash scripts/train_supermimic_jacobian_motion8_student.sh "$@"
