import json
from pathlib import Path

import numpy as np
from grouping import names, out

result = {}
for name in names:
    z = np.load(out / "temporal" / (name + ".npz"))
    b = z["betas"]
    free = np.concatenate(
        [np.load(p)["betas"] for p in sorted(Path("fits").glob(name + "_*.npz"))]
    )
    q = np.load(out / (name + "_index.npz"))
    ix = q["pid"]
    assert len(free) == len(ix) == len(b)

    def check(arr):
        within = []
        a = arr.astype(float)
        for g in range(ix.max() + 1):
            u = a[ix == g]
            within.append((u - u.mean(0)) ** 2)
        return dict(
            peak_abs=float(abs(a).max()),
            row_over_3=int((abs(a).max(1) > 3).sum()),
            pooled_within_subject_rms=float(np.concatenate(within).mean() ** 0.5),
        )

    new = check(b)
    assert new["pooled_within_subject_rms"] < 1e-10
    result[name] = dict(free=check(free), shared_temporal=new)
    print(name, result[name])
(out / "shape_check.json").write_text(json.dumps(result, indent=2))
