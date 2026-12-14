import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from baseline import ids, loadmodel, metrics, names
from human_body_prior.models.ik_engine import VPoser, ik_fit, load_model
from human_body_prior.tools.rotation_tools import matrot2aa
from smplx.lbs import batch_rodrigues


# Fit only the 13 shared, labelled body joints. The hip center is not fitted.
class Joints:
    def __init__(self, model):
        self.m = model
        reg = model.J_regressor[:22].double()
        self.rest = (reg @ model.v_template.double()).float()
        self.dirs = (
            (reg @ model.shapedirs.double().flatten(1))
            .float()
            .reshape(66, model.shapedirs.shape[-1])
            .T.contiguous()
        )
        self.parents = model.parents[:22].tolist()

    def __call__(self, v):
        b = v["betas"]
        j = self.rest + (b @ self.dirs).view(-1, 22, 3)
        r = batch_rodrigues(
            torch.cat([v["root_orient"], v["pose_body"]], 1).reshape(-1, 3)
        ).view(-1, 22, 3, 3)
        # Exact kinematics of first 22 SMPL-X joints (no mesh skinning needed).
        t = [j[:, 0]]
        R = [r[:, 0]]
        for i, p in enumerate(self.parents[1:], 1):
            t.append(t[p] + (R[p] @ (j[:, i] - j[:, p]).unsqueeze(2)).squeeze(2))
            if i < 20:
                R.append(R[p] @ r[:, i])
        return dict(
            source_kpts=torch.stack([t[k] for k in ids[1:14]], 1) + v["trans"][:, None]
        )

    def verify(self, v, pred):
        n = min(128, len(pred))
        z = torch.zeros(n, 3, device="cuda")
        full = self.m(
            global_orient=v["root_orient"][:n],
            body_pose=v["pose_body"][:n],
            betas=v["betas"][:n],
            transl=v["trans"][:n],
            expression=z.new_zeros(n, 10),
            left_hand_pose=z.new_zeros(n, 45),
            right_hand_pose=z.new_zeros(n, 45),
            jaw_pose=z,
            leye_pose=z,
            reye_pose=z,
        ).joints[:, ids[1:14]]
        err = (full - pred[:n]).abs().max().item()
        assert err < 5e-6, err
        return err


def init(fk, y):
    # Orientation from the rigid torso, translation from hips. No SMPL-X labels.
    torso = [0, 1, 6, 7, 8]
    a = fk.rest[ids[1:14]][torso].cpu().numpy().astype(float)
    b = y[:, torso].astype(float)
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(1, keepdims=True)))
    u[np.linalg.det(u @ vt) < 0, :, -1] *= -1
    r = torch.tensor((u @ vt).transpose(0, 2, 1), device="cuda", dtype=torch.float32)
    ro = matrot2aa(r.contiguous())
    assert torch.isfinite(ro).all()
    yo = torch.as_tensor(y, device="cuda", dtype=torch.float32)
    t = yo[:, :2].mean(1) - fk.rest[0] - (r @ (fk.rest[1:3].mean(0) - fk.rest[0]))
    return yo, ro, t


def loss(a, b):
    # Per-frame mean smooth L1 in mm, sum across frames to match sum priors.
    return F.smooth_l1_loss(a * 1000, b * 1000, beta=30.0, reduction="sum") / 39


def solve(y, fk, vp, steps, *, decay=True):
    target, ro, t = init(fk, y)
    n = len(y)
    values = {
        "root_orient": ro,
        "trans": t,
        "betas": t.new_zeros(n, 10),
        "poZ_body": vp.encode(t.new_zeros(n, 63)).mean,
    }
    v = {k: torch.nn.Parameter(x.float().contiguous()) for k, x in values.items()}
    opt = torch.optim.Adam(
        [{"params": [v[k]], "lr": lr} for k, lr in zip(v, [0.04, 0.015, 0.05, 0.08])],
        foreach=True,
    )
    closure = ik_fit(
        opt, fk, {"target_kpts": target}, vp, extra_params={"data_loss": loss}
    )
    weights = {"data": 10.0, "poZ_body": 0.01, "betas": 0.5}
    for step in range(steps):
        if decay and step in [int(0.65 * steps), int(0.9 * steps)]:
            for g in opt.param_groups:
                g["lr"] *= 0.2
        closure(weights, v)
        opt.step()
    with torch.no_grad():
        v["pose_body"] = vp.decode(v["poZ_body"])["pose_body"].reshape(n, 63)
        pred = fk(v)["source_kpts"]
        e = fk.verify(v, pred)
        return (
            pred.cpu().numpy(),
            {k: a.detach().cpu().numpy() for k, a in v.items()},
            e,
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
    steps = int(os.getenv("STEPS", "300"))
    batch = int(os.getenv("BATCH", "32768"))
    out = Path(os.getenv("OUT", "fits"))
    out.mkdir(exist_ok=True)
    for name in sys.argv[1:] or names:
        z = np.load("inputs/" + name + ".npz")
        x = z["x"][:, 1:14].copy()
        old = z["pred"][:, 1:14].copy()
        for i in range(0, len(x), batch):
            path = out / f"{name}_{i:06d}.npz"
            if path.exists():
                continue
            start = time.monotonic()
            y = x[i : i + batch]
            pred, params, e = solve(y, fk, vp, steps)
            fit = metrics(pred, y)
            pair = metrics(pred, old[i : i + batch])
            assert np.isfinite(fit).all()
            np.savez(
                path, **params, pred=pred, fit=fit, pair=pair, steps=steps, fk_check=e
            )
            print(
                name,
                i,
                len(y),
                fit.mean(0),
                pair.mean(0),
                "max FK diff (m)",
                e,
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
