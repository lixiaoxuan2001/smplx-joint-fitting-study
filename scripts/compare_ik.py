"""原仓库默认 IK 与逐步适配。运行目录须包含 inputs、vp 和 SMPLX_NEUTRAL.npz。"""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from baseline import metrics, names, smplx
from fit import Joints, init, loss, solve
from human_body_prior.models.ik_engine import IK_Engine

BATCH = 32768
STAGES = ["A16", "A10", "B", "C", "D"]
OUT = Path("ik")


class Source(Joints):
    # IK_Engine 即使关闭可视化也会读取这三个字段。空顶点不参与损失。
    kpts_colors = None
    bm_f = None
    calls = 0
    empty = SimpleNamespace(v=np.empty((0, 3)))

    def __call__(self, v):
        self.calls += 1
        result = super().__call__(v)
        result["body"] = self.empty
        return result


def build(stage):
    args = {} if stage == "A16" else {"num_betas": 10}
    engine = (
        IK_Engine(
            "vp", data_loss=loss if stage in ("C", "D") else None, verbosity=0, **args
        )
        .cuda()
        .eval()
    )
    vp = engine.vp_model
    sd = torch.load("vp/snapshots/vp.ckpt", map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    for key, value in vp.state_dict().items():
        assert torch.equal(value.cpu(), sd["vp_model." + key]), key
    model = (
        smplx.SMPLX(
            "SMPLX_NEUTRAL.npz",
            use_pca=False,
            gender="neutral",
            num_betas=engine.num_betas,
        )
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    assert model.shapedirs.shape[-1] == engine.num_betas
    return Source(model), engine


def run(stage, x, fk, engine):
    fk.calls = 0
    if stage == "D":
        # 100 步下仅改学习率，取消 fit.solve 的两次衰减。
        pred, params, _ = solve(x, fk, engine.vp_model, 100, decay=False)
        return pred, params, 100
    initial = {}
    if stage in ("B", "C"):
        target, ro, t = init(fk, x)
        initial = dict(root_orient=ro, trans=t)
    else:
        target = torch.as_tensor(x, device="cuda", dtype=torch.float32)
    v = engine(fk, target, initial_body_params=initial)
    steps = fk.calls
    with torch.no_grad():
        # 上游返回的 pose_body 缓存在最后一次 step 之前，按更新后的编码重新解码。
        v["pose_body"] = engine.vp_model.decode(v["poZ_body"])["pose_body"].reshape(
            len(x), 63
        )
        pred = fk(v)["source_kpts"]
        fk.verify(v, pred)
        return (
            pred.cpu().numpy(),
            {k: a.detach().cpu().numpy() for k, a in v.items()},
            steps,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="*", default=STAGES)
    args = parser.parse_args()
    torch.manual_seed(20261214)
    for stage in args.stages:
        assert stage in STAGES
        fk, engine = build(stage)
        folder = OUT / stage
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            x = np.load(f"inputs/{name}.npz")["x"][:, 1:14].copy()
            for i in range(0, len(x), BATCH):
                file = folder / f"{name}_{i:06d}.npz"
                if file.exists():
                    continue
                start = time.monotonic()
                y = x[i : i + BATCH]
                pred, params, steps = run(stage, y, fk, engine)
                s = metrics(pred, y)
                assert np.isfinite(s).all() and all(
                    np.isfinite(a).all() for a in params.values()
                )
                tmp = file.with_suffix(".tmp.npz")
                np.savez(tmp, **params, pred=pred, steps=steps)
                tmp.replace(file)
                print(
                    stage,
                    name,
                    i,
                    len(y),
                    steps,
                    s.mean(0).round(4),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()
