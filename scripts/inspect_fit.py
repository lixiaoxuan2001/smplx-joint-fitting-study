import json
from pathlib import Path

import numpy as np

out = {}
for name in ["EgoPW", "SceneEgo", "UnrealEgo-RW", "EgoWholeBody", "EgoFishBody"]:
    fit = [np.load(p) for p in sorted(Path("fits").glob(name + "_*.npz"))]
    if not fit:
        continue
    x = np.load("inputs/" + name + ".npz")["x"][:, 1:14]
    beta = np.vstack([f["betas"] for f in fit])
    assert len(beta) == len(x)
    for field in ["pose_body", "root_orient", "trans", "poZ_body", "betas"]:
        assert all(np.isfinite(f[field]).all() for f in fit)
    s = np.load("scores/" + name + ".npz")["s"]
    out[name] = {
        "n": len(s),
        "beta_abs_p99": float(np.quantile(abs(beta).max(1), 0.99)),
        "beta_abs_max": float(abs(beta).max()),
        "rows_beta_abs_over_3": int((abs(beta).max(1) > 3).sum()),
        "worse_pa_over_10mm": int((s[:, 5] - s[:, 2] > 10).sum()),
        "worse_camera_over_10mm": int((s[:, 3] - s[:, 0] > 10).sum()),
    }
print(json.dumps(out, indent=2))
