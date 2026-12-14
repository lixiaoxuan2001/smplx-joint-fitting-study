import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch

torch.set_float32_matmul_precision("highest")
import smplx

names = ["SceneEgo", "UnrealEgo-RW", "EgoPW", "EgoWholeBody", "EgoFishBody"]
ids = [
    0,
    1,
    2,
    4,
    5,
    7,
    8,
    12,
    16,
    17,
    18,
    19,
    20,
    21,
    60,
    61,
    62,
    63,
    64,
    65,
    59,
    58,
    57,
    56,
    55,
]


def metrics(x, y):
    # Columns: camera, hip-midpoint-relative, PA. Batched proper similarity.
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    d = x - y
    a = x - x.mean(1, keepdims=True)
    b = y - y.mean(1, keepdims=True)
    u, s, vh = np.linalg.svd(a.transpose(0, 2, 1) @ b)
    flip = np.linalg.det(u @ vh) < 0
    u[flip, :, -1] *= -1
    s[flip, -1] *= -1
    scale = s.sum(1) / (a * a).sum((1, 2))
    assert np.isfinite(scale).all() and (scale > 0).all()
    return np.stack(
        [
            np.linalg.norm(t, axis=-1).mean(1) * 1000
            for t in [
                d,
                d - d[:, :2].mean(1, keepdims=True),
                (a @ (u @ vh)) * scale[:, None, None] - b,
            ]
        ],
        1,
    )


def loadmodel():
    return (
        smplx.SMPLX("SMPLX_NEUTRAL.npz", use_pca=False, gender="neutral", num_betas=10)
        .eval()
        .requires_grad_(False)
        .cuda()
    )


def make(name, m):
    out = Path("inputs")
    out.mkdir(exist_ok=True)
    with np.load(
        "EgoSMPLX_annotations/" + name + "/humandata.npz", allow_pickle=True
    ) as z:
        mask = z["keypoints3d_smplx_mask"][:, :25].copy()
        x = z["keypoints3d_smplx"][:, :25].copy()
        p = z["smplx"]
        n = len(p)
        assert np.all(mask[:, 1:14] > 0) and np.isfinite(x[mask > 0]).all()
        print(name, n, mask[0], np.unique(p[0].get("gender", "neutral")), flush=True)
        if "joint_supervision_policy" in z:
            print(str(z["joint_supervision_policy"])[:380])
        params = {}
        for kw, k, l in [
            ("body_pose", "body_pose", 63),
            ("global_orient", "global_orient", 3),
            ("betas", "shape", 10),
            ("transl", "trans", 3),
            ("expression", "expression", 10),
            ("left_hand_pose", "left_hand_pose", 45),
            ("right_hand_pose", "right_hand_pose", 45),
            ("jaw_pose", "jaw_pose", 3),
            ("leye_pose", "leye_pose", 3),
            ("reye_pose", "reye_pose", 3),
        ]:
            v = (
                np.stack([a[k] for a in p]).reshape(n, -1)[:, :l]
                if k in p[0]
                else np.zeros((n, l), np.float32)
            )
            assert np.isfinite(v).all()
            params[kw] = torch.as_tensor(v, device="cuda", dtype=torch.float32)
        del p
        with torch.inference_mode():
            pred = (
                torch.cat(
                    [
                        m(
                            **{k: v[i : i + 512] for k, v in params.items()},
                            return_verts=False,
                        ).joints[:, ids]
                        for i in range(0, n, 512)
                    ]
                )
                .cpu()
                .numpy()
            )
        incl = np.where(mask[0] > 0)[0]
        assert ((mask > 0) == (mask[0] > 0)).all()

        def score(j):
            return np.vstack(
                [
                    metrics(pred[i : i + 8192, j], x[i : i + 8192, j])
                    for i in range(0, n, 8192)
                ]
            )

        base = score(slice(1, 14))
        native = score(np.r_[1, 2, np.setdiff1d(incl, [1, 2])])
        print("baseline core + native abs/hip/pa", base.mean(0), native.mean(0))
        chk = {}
        if "fit_mpjpe_mm" in z:
            ref = z["fit_mpjpe_mm"]
            chk = dict(
                archived_mean=float(ref.mean()),
                max_diff=float(abs(base[:, 0] - ref).max()),
                mean_diff=float(abs(base[:, 0] - ref).mean()),
            )
            print(chk)
        np.savez(
            out / (name + ".npz"), x=x, mask=mask, pred=pred, base=base, native=native
        )
        (out / (name + ".json")).write_text(json.dumps(chk))


if __name__ == "__main__":
    m = loadmodel()
    for name in sys.argv[1:] or names:
        make(name, m)
