#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "用法: bash reproduce.sh 标注根目录 SMPLX_NEUTRAL.npz VPoser目录 上游源码目录 新输出目录" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
data=$(realpath "$1")
model=$(realpath "$2")
vp=$(realpath "$3")
source_dir=$(realpath "$4")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$root/scripts:$root/scripts/shared_temporal:$root/scripts/weight_sweep:$source_dir:$source_dir/common/utils/smplx${PYTHONPATH:+:$PYTHONPATH}"
unset STEPS BATCH OUT PYTHONOPTIMIZE
for d in EgoPW SceneEgo EgoWholeBody UnrealEgo-RW EgoFishBody; do
  test -r "$data/$d/humandata.npz" || { echo "缺少 $d 标注" >&2; exit 1; }
done
for file in "$model" "$vp/V02_05.yaml" "$vp/snapshots/vp.ckpt" "$source_dir/human_body_prior/models/ik_engine.py" "$source_dir/common/utils/smplx/smplx/__init__.py"; do
  test -f "$file" || { echo "缺少 $file" >&2; exit 1; }
done
mkdir -- "$5"
cd -- "$5"
ln -s "$data" EgoSMPLX_annotations
ln -s "$model" SMPLX_NEUTRAL.npz
ln -s "$vp" vp
mkdir shared_temporal weight_sweep
run() {
  echo ">>> $*" >&2
  python "$root/scripts/$@"
}
run sanity.py
run check.py "$data" > metrics.json
run baseline.py
run fit.py
run verify.py
run report.py
run inspect_fit.py > fit_diagnostics.json
run shape_control.py
run shape_control.py --zero
run shared_temporal/grouping.py
run shared_temporal/solve.py
run shared_temporal/validate.py
run shared_temporal/shape_check.py
run weight_sweep/fisheye.py
run weight_sweep/solve_time.py
run weight_sweep/solve_uv.py .05,.05 .05,.20 .02,.05
variants=(t02 t05 t10 t05uv05 t05uv20 t02uv05)
run weight_sweep/validate_weights.py "${variants[@]}"
run weight_sweep/pixels.py train free t00 t20 "${variants[@]}"
run weight_sweep/aggregate.py
run weight_sweep/by_subject.py
