import json
import sys
from pathlib import Path

import numpy as np
import torch
from baseline import loadmodel, metrics
from fit import Joints, VPoser, ik_fit, init, load_model, loss

torch.manual_seed(20261214)
rng = np.random.default_rng(20261214)
fk = Joints(loadmodel())
vp, _ = load_model("vp", model_code=VPoser, remove_words_in_model_weights="vp_model.")
vp.cuda().eval().requires_grad_(False)
sets = ["EgoPW", "SceneEgo", "UnrealEgo-RW", "EgoWholeBody", "EgoFishBody"]
B = 1024
fixed_shapes = []
xs = []
results = {}
access = []
tot = np.zeros(5)
for name in sets:
    z = np.load("inputs/" + name + ".npz")
    x = z["x"][:, 1:14].astype(float)
    p = z["pred"][:, 1:14].astype(float)
    shifted = p + (x - p).mean(1, keepdims=True)
    s = np.load("scores/" + name + ".npz")["s"]
    ce = np.linalg.norm(x - shifted, axis=2).mean(1) * 1000
    vec = np.stack([s[:, 0], ce, s[:, 3], s[:, 2], s[:, 5]], 1)
    tot += vec.sum(0)
    mid = np.median(vec, 0)
    k = int(np.argmin(np.sum(((vec - mid) / np.maximum(mid, 1)) ** 2, 1)))
    results[name] = dict(row=k, aggregate=vec.mean(0).tolist(), states={})

    def add(key, q):
        a = metrics(q[None], x[k : k + 1])[0]
        results[name]["states"][key] = [
            np.round(q * 1000, 2).tolist(),
            np.round(a[[0, 2]], 2).tolist(),
        ]

    add("target", x[k])
    add("old", p[k])
    add("translated", shifted[k])
    choice = rng.choice(len(x), B, replace=False)
    raw = np.load("EgoSMPLX_annotations/" + name + "/humandata.npz", allow_pickle=True)[
        "smplx"
    ]
    fixed_shapes.append(np.stack([raw[j]["shape"] for j in choice]))
    if "--zero" in sys.argv:
        fixed_shapes[-1].fill(0)
    del raw
    access.append(x[k])
    xs.append(x[choice])
    print(name, vec.mean(0), k, vec[k], flush=True)
print("overall", tot / 522248)
y = np.concatenate(xs + [np.array(access)])
data = np.concatenate([y, y])
target, ro, t = init(fk, data)
n = len(data)
half = n // 2
values = {
    "root_orient": ro,
    "trans": t,
    "betas": t.new_zeros(n, 10),
    "poZ_body": vp.encode(t.new_zeros(n, 63)).mean,
}
v = {k: torch.nn.Parameter(x.float().contiguous()) for k, x in values.items()}
with torch.no_grad():
    v["betas"][half : half + B * len(sets)] = torch.as_tensor(
        np.concatenate(fixed_shapes), device="cuda"
    )
opt = torch.optim.Adam(
    [{"params": [v[k]], "lr": lr} for k, lr in zip(v, [0.04, 0.015, 0.05, 0.08])],
    foreach=True,
)
closure = ik_fit(opt, fk, {"target_kpts": target}, vp, extra_params={"data_loss": loss})
weights = {"data": 10.0, "poZ_body": 0.01, "betas": 0.5}
for step in range(301):
    if step in [0, 5, 10, 25, 50, 100, 150, 200, 250, 300]:
        with torch.no_grad():
            v["pose_body"] = vp.decode(v["poZ_body"])["pose_body"].reshape(n, 63)
            pred = fk(v)["source_kpts"].cpu().numpy()
            for j, name in enumerate(sets):
                i = half - len(sets) + j
                a = metrics(pred[i : i + 1], data[i : i + 1])[0]
                results[name]["states"][step] = [
                    np.round(pred[i].astype(float) * 1000, 2).tolist(),
                    np.round(a[[0, 2]], 2).tolist(),
                ]
    if step == 300:
        break
    if step in [195, 270]:
        for g in opt.param_groups:
            g["lr"] *= 0.2
    closure(weights, v)
    v["betas"].grad[half:] = 0
    opt.step()
assert np.array_equal(
    v["betas"][half : half + B * len(sets)].detach().cpu().numpy(),
    np.concatenate(fixed_shapes).astype("f"),
)
s = metrics(pred, data)
for j, name in enumerate(sets):
    r = results[name]
    r["free"] = s[j * B : (j + 1) * B].mean(0).tolist()
    r["fixed"] = s[half + j * B : half + (j + 1) * B].mean(0).tolist()
    print(
        name,
        "free vs fixed shape",
        r["free"],
        r["fixed"],
        "end",
        r["states"][300][1],
        flush=True,
    )
Path("explanation.json" if "--zero" in sys.argv else "shape_control.json").write_text(
    json.dumps(results, ensure_ascii=False, allow_nan=False)
)
