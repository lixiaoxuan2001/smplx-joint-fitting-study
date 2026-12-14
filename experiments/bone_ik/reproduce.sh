#!/usr/bin/env bash
# 从已有的逐帧 E 和共享体型 T00 实验目录重建本轮结果。
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "用法: bash reproduce.sh 基线目录 上游源码目录 新输出目录" >&2
    exit 2
fi
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=$(realpath "$1")
src=$(realpath "$2")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo/scripts:$repo/scripts/shared_temporal:$src:$src/common/utils/smplx:$base/lib${PYTHONPATH:+:$PYTHONPATH}"
unset PYTHONOPTIMIZE
for n in EgoPW SceneEgo EgoWholeBody UnrealEgo-RW EgoFishBody; do
    for f in "inputs/$n.npz" "scores/$n.npz" "shared_temporal/${n}_index.npz" "shared_temporal/shared/$n.npz" "shared_temporal/shared/${n}_scores.npz" "shared_temporal/temporal/${n}_scores.npz"; do
        test -f "$base/$f" || { echo "缺少 $base/$f" >&2; exit 1; }
    done
done
test -r "$base/SMPLX_NEUTRAL.npz"
test -f "$src/human_body_prior/tools/rotation_tools.py"
mkdir -- "$3"
cd -- "$3"
for f in SMPLX_NEUTRAL.npz inputs scores shared_temporal; do ln -s "$base/$f" .; done
python -u "$repo/scripts/bone_ik.py" --output bone
python -u "$repo/scripts/bone_ik.py" --output no_bone --limit 0
python -u "$repo/scripts/bone_ik.py" --output flat --flat
python -u "$repo/scripts/bone_ik.py" --output tight --limit 4
python -u "$repo/scripts/bone_ik.py" --output guard --limit 4 --cap 30
python -u "$repo/scripts/bone_validate.py" bone no_bone flat tight guard
python -u "$repo/scripts/bone_report.py"
