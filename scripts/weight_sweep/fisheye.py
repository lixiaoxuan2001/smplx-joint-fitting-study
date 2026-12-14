import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from check import radial
from grouping import names

folder = Path("weight_sweep")
models = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "configs/camera/annotation_projection.json"
    ).read_text()
)


def project_np(name, x, side):
    y = np.empty(x.shape[:2] + (2,), np.float64)
    in_fov = np.zeros(x.shape[:2], bool)
    m = models[name]
    for k, camera in enumerate(
        [m["left"], m["right"]] if name == "UnrealEgo-RW" else [m]
    ):
        idx = side == k
        if not idx.any():
            continue
        p, v = radial(x[idx].reshape(-1, 3).astype(float), camera)
        y[idx] = p.reshape(-1, 13, 2)
        in_fov[idx] = v.reshape(-1, 13)
    return y, in_fov


class Projection:
    # Uniform off-axis-angle lookup. Linear interpolation keeps radial gradients.
    def __init__(self, name, perm):
        d = np.load(folder / "targets" / (name + ".npz"))
        tensor = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.float32)
        self.uv = tensor(d["uv"][perm])
        self.mask = tensor(d["valid"][perm])[:, :, None]
        self.w = self.mask / (self.mask.sum(1, keepdim=True).clamp_min(1.0) * 2)
        m = models[name]
        cams = [m["left"], m["right"]] if name == "UnrealEgo-RW" else [m]
        side = d["side"][perm].astype(int)
        self.n = 8192
        angles = np.linspace(0, np.pi, self.n + 1)
        tables = []
        for camera in cams:
            if "polynomial_k" in camera:
                grid = np.linspace(0, 23.0, 100001)
                rho = (
                    np.interp(
                        angles,
                        -np.polynomial.polynomial.polyval(grid, camera["polynomial_k"]),
                        grid,
                    )
                    * 1280
                    / camera["sensor_width_mm_inferred"]
                )
            else:
                rho = np.polynomial.polynomial.polyval(
                    angles - np.pi / 2, camera["polynomialW2C"]
                )
            tables.append(rho)
        self.table = tensor(np.concatenate(tables))
        self.offset = torch.as_tensor(
            side[:, None] * (self.n + 1), device="cuda", dtype=torch.long
        )
        self.center = tensor(np.array([c["principal_point_px"] for c in cams])[side])[
            :, None, :
        ]
        self.affine = None
        if len(cams) > 1:
            self.affine = tensor(np.array([c["affine"] for c in cams])[side])[
                :, None, :
            ].unbind(2)

    def project(self, p):
        x, y, z = p.unbind(-1)
        r = torch.sqrt(x * x + y * y + 1e-16)
        t = torch.atan2(r, z) * (self.n / np.pi)
        i = t.to(torch.long).clamp(0, self.n - 1)
        frac = t - i.float()
        idx = i + self.offset
        a = self.table[idx]
        b = self.table[idx + 1]
        scale = (a + (b - a) * frac) / r
        if self.affine is not None:
            a, b, d = self.affine
            x, y = a * x + b * y, d * x + y
        return torch.stack([x * scale, y * scale], dim=-1) + self.center

    def loss(self, p):
        # 10 pixels in the 2D term and 30 mm in the 3D term correspond to one Huber transition.
        return (
            3
            * (
                F.smooth_l1_loss(self.project(p), self.uv, beta=10.0, reduction="none")
                * self.w
            ).sum()
        )


def prepare(name):
    z = np.load("EgoSMPLX_annotations/" + name + "/humandata.npz", allow_pickle=False)
    x = np.load("inputs/" + name + ".npz")["x"][:, 1:14]
    uv = z["keypoints2d_smplx"][:, 1:14, :2].copy()
    side = (
        (z["camera_side"] == "right").astype("i")
        if name == "UnrealEgo-RW"
        else np.zeros(len(x), "i")
    )
    positive = (z["keypoints2d_smplx_mask"][:, 1:14] > 0) & (
        z["keypoints3d_smplx_mask"][:, 1:14] > 0
    )
    size = (872, 872) if name == "UnrealEgo-RW" else (1280, 1024)
    finite = np.isfinite(uv).all(2)
    pred, inside = project_np(name, x, side)
    usable = (
        positive
        & finite
        & inside
        & (uv >= 0).all(2)
        & (uv < size).all(2)
        & (uv != 0).any(2)
    )
    err = np.linalg.norm(uv[usable] - pred[usable], axis=1)
    assert err.max() < 0.01 and usable.sum(1).min() > 0
    np.savez(
        folder / "targets" / (name + ".npz"),
        uv=np.where(usable[:, :, None], uv, 0),
        valid=usable,
        side=side,
    )
    cam = Projection(name, np.arange(len(x)))
    ref = torch.tensor(x, device="cuda", dtype=torch.float32, requires_grad=True)
    df = np.linalg.norm(
        cam.project(ref).detach().cpu().numpy()[usable] - pred[usable], axis=-1
    )
    assert df.max() < 0.01
    cam.loss(ref).backward()
    assert torch.isfinite(ref.grad).all()
    r = dict(
        valid=int(usable.sum()),
        removed=int(usable.size - usable.sum()),
        min_per_row=int(usable.sum(1).min()),
        mean_px=float(err.mean()),
        p95_px=float(np.percentile(err, 95)),
        max_px=float(err.max()),
        max_lut_deviation_px=float(df.max()),
    )
    print(name, r, flush=True)
    return r


if __name__ == "__main__":
    (folder / "targets").mkdir(exist_ok=True)
    (folder / "audit.json").write_text(
        json.dumps({n: prepare(n) for n in names}, indent=2)
    )
