"""Run with Python + NumPy: python check.py /path/to/EgoSMPLX_annotations"""

import json
import sys
from pathlib import Path

import numpy as np


def radial(x, model):
    """Camera axes +X right, +Y down, +Z forward. Return pixels, FOV mask."""
    r = np.linalg.norm(x[:, :2], axis=1)
    unit = x[:, :2] / np.maximum(r, 1e-12)[:, None]
    if "polynomial_k" in model:
        theta = np.arctan2(r, x[:, 2])
        keep = theta <= np.deg2rad(model["fisheye_fov_degrees"] / 2)
        grid = np.linspace(0.0, 23.0, 100001)
        angles = -np.polynomial.polynomial.polyval(grid, model["polynomial_k"])
        assert np.all(np.diff(angles) > 0) and angles[-1] > theta[keep].max()
        rho = np.interp(theta, angles, grid) * 1280 / model["sensor_width_mm_inferred"]
        xy = unit * rho[:, None]
    else:
        theta = np.arctan2(-x[:, 2], r)
        rho = np.polynomial.polynomial.polyval(theta, model["polynomialW2C"])
        a, b, d = model["affine"]
        xy = (unit * rho[:, None]) @ np.array([[a, d], [b, 1.0]])
        keep = np.ones(len(x), dtype=bool)
    return xy + model["principal_point_px"], keep


def metrics(e):
    return dict(
        points=len(e),
        median=float(np.median(e)),
        mean=float(e.mean()),
        p95=float(np.percentile(e, 95)),
        maximum=float(e.max()),
    )


def audit_set(name, z, model, by_date):
    mask = (z["keypoints2d_smplx_mask"] > 0) & (z["keypoints3d_smplx_mask"] > 0)
    f, joint = np.where(mask)
    uv = z["keypoints2d_smplx"][mask].astype(float)
    x = z["keypoints3d_smplx"][mask].astype(float)
    assert np.isfinite(x).all() and np.isfinite(uv).all()
    result = dict(samples=len(mask), masked_points=len(f))
    if name == "UnrealEgo-RW":
        pred = np.empty_like(uv[:, :2])
        keep = np.ones(len(f), dtype=bool)
        side = z["camera_side"]
        assert set(side) == {"left", "right"}
        for s in ("left", "right"):
            idx = side[f] == s
            pred[idx], _ = radial(x[idx], model[s])
        assert np.all(mask.sum(1) == 13) and np.all(mask[:, 1:14])
        xyz = x.reshape(-1, 13, 3)
        seq = z["source_sequence"]
        frame = z["frame_index"]
        errors = []
        for day, rig in by_date.items():
            daysel = np.char.find(seq, "/" + day + "/") >= 0
            pair = []
            for s in ("left", "right"):
                k = np.flatnonzero(daysel & (side == s))
                pair.append(k[np.lexsort((frame[k], seq[k]))])
            l, r = pair
            assert np.array_equal(seq[l], seq[r]) and np.array_equal(frame[l], frame[r])
            hold = seq[l] != rig["fit_sequence"]
            delta = xyz[l[hold]] @ np.array(rig["R"]).T + rig["t_m"] - xyz[r[hold]]
            errors.append(np.linalg.norm(delta, axis=-1).ravel() * 1000)
        result["stereo_holdout_mm"] = metrics(np.concatenate(errors))
    else:
        pred, keep = radial(x, model)
    wh = (872, 872) if name == "UnrealEgo-RW" else (1280, 1024)
    inside = ((uv[:, :2] >= 0) & (uv[:, :2] < wh)).all(1)
    result.update(
        outside_image=int((~inside).sum()),
        outside_fov=int((~keep).sum()),
        outside_fov_samples=len(np.unique(f[~keep])),
        out_of_fov_zero_xy=int(((uv[~keep, :2] == 0).all(1)).sum()),
        reproject_px=metrics(np.linalg.norm(pred[keep] - uv[keep, :2], axis=1)),
    )
    if name != "EgoFishBody":
        for key in ("outside_fov", "outside_fov_samples", "out_of_fov_zero_xy"):
            result.pop(key)
    if name in ("SceneEgo", "EgoWholeBody", "EgoFishBody"):
        result["max_depth_difference_m"] = float(np.abs(x[:, 2] - uv[:, 2]).max())
    if name == "EgoWholeBody":
        matrix = z["camera_to_world"].astype(float)
        rot = matrix[:, :3, :3]
        result["max_orthogonality_error"] = float(
            np.abs(rot.transpose(0, 2, 1) @ rot - np.eye(3)).max()
        )
        result["max_det_error"] = float(np.abs(np.linalg.det(rot) - 1).max())
    return result


if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[1] / "configs" / "camera"
    models = json.loads((directory / "annotation_projection.json").read_text())
    dates = json.loads((directory / "stereo_by_date.json").read_text())["dates"]
    results = {}
    for name, model in models.items():
        with np.load(
            Path(sys.argv[1]) / name / "humandata.npz", allow_pickle=False
        ) as archive:
            results[name] = audit_set(name, archive, model, dates)
    print(json.dumps(results, indent=2, allow_nan=False))
