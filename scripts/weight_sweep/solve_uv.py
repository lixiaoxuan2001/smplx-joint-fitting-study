import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from baseline import ids, loadmodel, metrics
from fisheye import Projection
from fit import Joints, VPoser, init, load_model, loss
from grouping import names, out
from smplx.lbs import batch_rodrigues


# Same VPoser & SMPL-X geometry as fit.py. Use the decoded matrices directly;
# convert to axis-angle for saved parameters and full-mesh re-evaluation.
def joints(fk, rot, trans, shape, latent, membership, net):
    j = fk.rest + (membership @ shape @ fk.dirs).reshape(-1, 22, 3)
    r = net.decoder_net(latent).reshape(-1, 21, 3, 3)
    R = [batch_rodrigues(rot)]
    p = [j[:, 0]]
    for i, parent in enumerate(fk.parents[1:], 1):
        p.append(
            p[parent] + (R[parent] @ (j[:, i] - j[:, parent]).unsqueeze(2)).squeeze(2)
        )
        if i < 20:
            R.append(R[parent] @ r[:, i - 1])
    return torch.stack([p[k] for k in ids[1:14]], 1) + trans[:, None]


def solve(name, fk, net, lam, uv_weight):
    dest = (
        Path("weight_sweep")
        / f"t{int(round(lam * 100)):02d}uv{int(round(uv_weight * 100)):02d}"
    )
    dest.mkdir(exist_ok=True)
    path = dest / (name + ".npz")
    if path.exists():
        assert np.load(path)["lam"] == lam
        return
    start = time.monotonic()
    meta = np.load(out / (name + "_index.npz"))
    perm = meta["perm"]
    inv = np.argsort(perm)
    centers = meta["center"]
    mask = np.zeros(len(perm) - 2, np.float32)
    mask[centers - 1] = 1
    valid = torch.as_tensor(mask, device="cuda")[:, None, None]
    people = meta["pid"][perm]
    member = torch.tensor(
        np.eye(people.max() + 1, dtype=np.float32)[people], device="cuda"
    )
    z = np.load("inputs/" + name + ".npz")
    x = z["x"][:, 1:14].copy()
    target, ro, t = init(fk, x[perm])
    projection = Projection(name, perm)
    n = len(perm)
    rot, trans, shape, latent = [
        torch.nn.Parameter(a.contiguous())
        for a in (
            ro,
            t,
            t.new_zeros(member.shape[1], 10),
            net.encode(t.new_zeros(n, 63)).mean,
        )
    ]
    opt = torch.optim.Adam(
        [
            {"params": [v], "lr": lr}
            for v, lr in zip([rot, trans, shape, latent], [0.04, 0.015, 0.05, 0.08])
        ],
        foreach=True,
    )
    print("start", name, n, lam, flush=True)
    for k in range(300):
        if k in (195, 270):
            for g in opt.param_groups:
                g["lr"] *= 0.2
        opt.zero_grad(set_to_none=True)
        pred = joints(fk, rot, trans, shape, latent, member, net)
        obj = (
            10 * loss(pred, target)
            + 0.01 * latent.square().sum()
            + 0.5 * (member @ shape).square().sum()
        )
        if lam:
            acc = (pred[:-2] - 2 * pred[1:-1] + pred[2:]) * 1000
            reg = F.smooth_l1_loss(
                acc, torch.zeros_like(acc), beta=30.0, reduction="none"
            )
            obj = obj + 10 * lam * (reg * valid).sum() / 39
        obj = obj + 10 * uv_weight * projection.loss(pred)
        obj.backward()
        opt.step()
        if k in (0, 49, 149, 299):
            print(
                name,
                k + 1,
                round(obj.item() / n, 4),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    with torch.no_grad():
        v = dict(
            root_orient=rot,
            trans=trans,
            betas=member @ shape,
            poZ_body=latent,
            pose_body=net.decode(latent)["pose_body"].reshape(n, 63),
        )
        pred = fk(v)["source_kpts"]
        err = fk.verify(v, pred)
        data = {k: a.cpu().numpy()[inv] for k, a in v.items()}
        assert all(np.isfinite(a).all() for a in data.values())
        p = pred.cpu().numpy()[inv]
        assert np.array_equal(data["betas"], shape.cpu().numpy()[meta["pid"]])
        temp = dest / (name + ".tmp.npz")
        np.savez(
            temp,
            **data,
            shared_beta=shape.cpu().numpy(),
            pred=p,
            lam=lam,
            steps=300,
            uv_weight=uv_weight,
        )
        temp.replace(path)
        print(
            "saved",
            path,
            metrics(p, x).mean(0),
            err,
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    torch.manual_seed(20261214)
    fk = Joints(loadmodel())
    vp, _ = load_model(
        "vp", model_code=VPoser, remove_words_in_model_weights="vp_model."
    )
    sd = torch.load("vp/snapshots/vp.ckpt", map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    vp.load_state_dict(
        {k[9:]: v for k, v in sd.items() if k.startswith("vp_model.")}, strict=True
    )
    vp.cuda().eval().requires_grad_(False)
    for arg in sys.argv[1:]:
        lam, uv_weight = map(float, arg.split(","))
        for name in names:
            solve(name, fk, vp, lam, uv_weight)
