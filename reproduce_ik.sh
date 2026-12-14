#!/usr/bin/env bash
# 基线和时序实验目录只读，所有新结果写入单独目录。
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "用法: bash reproduce_ik.sh 已有实验目录 上游源码目录 新输出目录" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
existing=$(realpath "$1")
upstream=$(realpath "$2")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$root/scripts:$root/scripts/shared_temporal:$upstream:$upstream/common/utils/smplx${PYTHONPATH:+:$PYTHONPATH}"
unset PYTHONOPTIMIZE
for n in SceneEgo EgoPW EgoWholeBody UnrealEgo-RW EgoFishBody; do
    for file in "inputs/$n.npz" "scores/$n.npz" "shared_temporal/${n}_index.npz" "weight_sweep/targets/$n.npz"; do
        test -f "$existing/$file" || { echo "缺少 $file" >&2; exit 1; }
    done
done
test -f "$upstream/human_body_prior/models/ik_engine.py"
test -f "$existing/SMPLX_NEUTRAL.npz"
test -f "$existing/vp/snapshots/vp.ckpt"
mkdir -- "$3"
cd -- "$3"
for entry in SMPLX_NEUTRAL.npz vp inputs scores shared_temporal weight_sweep; do
    ln -s "$existing/$entry" .
done
python -u "$root/scripts/compare_ik.py" 2>&1 | tee fit.log
python -u "$root/scripts/validate_ik.py" 2>&1 | tee validation.log
python -u "$root/scripts/ik_batch_check.py" 2>&1 | tee batch.log
python -u "$root/scripts/ik_diagnostics.py" 2>&1 | tee diagnostics.log
python -u "$root/scripts/aggregate_ik.py" 2>&1 | tee summary.log
