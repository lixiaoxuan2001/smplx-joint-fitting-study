"""在已有 T00 同人共享基线上分离骨长与逐帧姿态优化。坐标内部用 mm。"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from baseline import ids, loadmodel, metrics, names
from fit import Joints, batch_rodrigues, matrot2aa

J = ids[1:14]
A = [0, 0, 1, 2, 3, 7, 8, 9, 10]
B = [1, 2, 3, 4, 5, 9, 10, 11, 12]
TORSO = [0, 3, 6, 9, 13, 14]
LIMBS = [1, 2, 4, 5, 16, 17, 18, 19]
FULL = TORSO + LIMBS
OBS = [0, 1, 6, 7, 8]
DISTAL = [2, 3, 4, 5, 9, 10, 11, 12]


def lengths(x):
    return np.linalg.norm(x[..., A, :] - x[..., B, :], axis=-1)


def shape_fit(fk, x, pid, limit, prior, anchor=2):
    # 用双髋间距及两侧大小臂、大小腿共九个刚性距离，避免把肩宽当作常量。
    med = np.array(
        [np.median(lengths(x[pid == k]) * 1000, axis=0) for k in range(pid.max() + 1)]
    )
    rest = fk.rest.cpu().double().numpy()[J] * 1000
    dirs = fk.dirs.T.reshape(22, 3, 10).cpu().double().numpy()[J] * 1000
    h = rest[A] - rest[B]
    g = dirs[A] - dirs[B]
    # 以 T00 作为身材先验。用中立姿势的髋颈跨度及颈肩跨度稳定未被九条骨长限定的躯干。
    extra = np.stack([dirs[6] - dirs[:2].mean(0), dirs[7] - dirs[6], dirs[8] - dirs[6]])
    h2 = np.stack([rest[6] - rest[:2].mean(0), rest[7] - rest[6], rest[8] - rest[6]])
    g = np.concatenate((g, anchor * extra))
    h = np.concatenate((h, anchor * h2))
    goal = np.hstack(
        (
            med,
            anchor
            * np.linalg.norm(h2 + np.einsum("jcd,nd->njc", extra, prior), axis=-1),
        )
    )
    step = 1 / (np.linalg.norm(g.reshape(-1, 10), ord=2) ** 2 + 5**2)
    beta = prior.astype(float).copy()
    for _ in range(1200):
        v = h + np.einsum("jcd,nd->njc", g, beta)
        dist = np.linalg.norm(v, axis=-1)
        grad = np.einsum("jcd,njc,nj->nd", g, v, 1 - goal / dist) + 5**2 * (
            beta - prior
        )
        beta = np.clip(beta - step * grad, -3, 3)
        beta /= np.maximum(1, np.linalg.norm(beta, axis=1, keepdims=True) / limit)
    return beta.astype("f"), med


def ten(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def exp(v):
    return batch_rodrigues(v.reshape(-1, 3)).reshape(*v.shape[:-1], 3, 3)


def log(r):
    return matrot2aa(r.reshape(-1, 3, 3).contiguous()).reshape(*r.shape[:-2], 3)


def cross_mat(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, z, -y, -z, o, x, y, -x, o), -1).reshape(*v.shape[:-1], 3, 3)


def fk_world(parent, bones, r, base):
    pos = [base]
    world = [r[:, 0]]
    for i, p in enumerate(parent[1:], 1):
        pos.append(pos[p] + (world[p] @ bones[:, i, :, None]).squeeze(-1))
        world.append(world[p] @ r[:, i])
    return torch.stack(pos, 1), torch.stack(world, 1)


def descend(parent):
    connected = np.zeros((22, 22))
    for i in range(1, 22):
        p = parent[i]
        while p >= 0:
            connected[i, p] = 1
            p = parent[p]
    return connected


def phase(parent, tree, bones, r, r0, base, target, active, obs, schedule, reg, cap):
    # 阻尼最小二乘。第 k 个旋转只影响其后代，雅可比为 δ × (p_j − p_k)。
    n = len(r)
    m = len(active)
    k = len(obs)
    move = 0 in active
    select = [J[j] for j in obs]
    mask = ten(tree[np.ix_(select, active)])[None, :, :, None]
    pidx = [max(parent[j], 0) for j in active]
    eye = torch.eye(3, device=r.device)
    trans_j = eye[None, None].expand(n, k, 3, 3) * 300
    rhs = target[:, obs]
    coeff = r.new_full((1, m, 1), reg)
    if move:
        coeff[:, 0] = 0
    for damp, eps in schedule:
        p, w = fk_world(parent, bones, r, base)
        err = rhs - p[:, select]
        v = (p[:, select, None] - p[:, None, active]) * mask
        jac = cross_mat(v).transpose(2, 3).reshape(n, k, 3, m * 3)
        if move:
            jac = torch.cat((jac, trans_j), -1)
        # 逐关节平滑欧氏损失，迭代重加权。
        weight = (eps**2 / (eps**2 + err.square().sum(-1, keepdim=True))).sqrt()
        jt = (jac * weight[..., None]).flatten(1, 2).transpose(1, 2)
        h = jt @ jac.flatten(1, 2)
        b = (jt @ err.reshape(n, -1, 1)).squeeze(-1)
        par = w[:, pidx]
        if move:
            par[:, 0] = eye
        # 以 T00 的 VPoser 解为姿态先验，以弦距离限制局部旋转偏离。
        dr = r0[:, active] @ r[:, active].transpose(-1, -2)
        skew = (dr - dr.transpose(-2, -1)) * 0.5
        prior = torch.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], -1)
        b[:, : 3 * m] += (
            (par @ prior[..., None]).squeeze(-1) * coeff.square()
        ).flatten(1)
        diag = h.diagonal(dim1=1, dim2=2)
        diag += damp * damp
        diag[:, : 3 * m] += coeff.square().expand(1, m, 3).reshape(1, -1)
        chol, info = torch.linalg.cholesky_ex(h)
        delta = torch.cholesky_solve(b[..., None], chol).squeeze(-1)
        delta = delta.masked_fill((info != 0)[:, None], float("nan"))
        step = delta[:, : 3 * m].reshape(n, m, 3)
        scale = 0.85 / ((step.norm(dim=-1).amax(1, keepdim=True) / 0.20).clamp_min(1))
        step = step * scale[..., None]
        local = (par.transpose(-1, -2) @ step[..., None]).squeeze(-1)
        r[:, active] = exp(local) @ r[:, active]
        if cap:
            # 限制身体局部关节相对 T00 的旋转角，不限整体朝向。
            subset = [j for j in active if j != 0]
            offset = log(r[:, subset] @ r0[:, subset].transpose(-1, -2))
            angle = offset.norm(dim=-1, keepdim=True)
            clipped = offset / ((angle / np.radians(cap)).clamp_min(1))
            r[:, subset] = torch.where(
                (angle > np.radians(cap))[..., None],
                exp(clipped) @ r0[:, subset],
                r[:, subset],
            )
        if move:
            base += delta[:, -3:] * (300 * scale)


def solve(fk, par, x, betas, reg, flat=False, cap=0):
    y = ten(x) * 1000
    j = (fk.rest + (ten(betas) @ fk.dirs).reshape(-1, 22, 3)) * 1000
    bones = j - j[:, fk.parents]
    r0 = exp(
        ten(np.column_stack((par["root_orient"], par["pose_body"]))).reshape(-1, 22, 3)
    )
    r = r0.clone()
    base = j[:, 0] + ten(par["trans"]) * 1000
    tree = descend(fk.parents)
    warm = [(55, 35), (35, 25), (25, 20), (18, 16)]
    if not flat:
        phase(fk.parents, tree, bones, r, r0, base, y, TORSO, OBS, warm, reg, cap)
        phase(fk.parents, tree, bones, r, r0, base, y, LIMBS, DISTAL, warm, reg, cap)
    schedule = [
        (35, 25),
        (22, 18),
        (14, 12),
        (10, 9),
        (8, 7),
        (6, 5),
        (5, 4),
        (5, 4),
        (5, 4),
        (5, 4),
    ]
    phase(
        fk.parents,
        tree,
        bones,
        r,
        r0,
        base,
        y,
        FULL,
        list(range(13)),
        (warm * 2 if flat else []) + schedule,
        reg,
        cap,
    )
    pose = log(r)
    v = dict(
        root_orient=pose[:, 0],
        pose_body=pose[:, 1:].reshape(-1, 63),
        trans=(base - j[:, 0]) / 1000,
        betas=ten(betas),
    )
    p = fk(v)["source_kpts"]
    assert torch.isfinite(p).all()
    v["pred"] = p
    v["rot_delta"] = log(r[:, FULL[1:]] @ r0[:, FULL[1:]].transpose(-1, -2)).norm(
        dim=-1
    )
    return {k: t.cpu().numpy() for k, t in v.items()}


def read(name):
    x = np.load("inputs/" + name + ".npz")["x"][:, 1:14].copy()
    pid = np.load(f"shared_temporal/{name}_index.npz")["pid"]
    with np.load(f"shared_temporal/shared/{name}.npz") as z:
        prev = {k: z[k] for k in ["root_orient", "trans", "pose_body"]}
        beta = z["shared_beta"]
    return x, pid, prev, beta


def test(fk):
    rng = np.random.default_rng(20261215)
    for name in names:
        x, pid, prev, beta = read(name)
        ix = rng.choice(len(x), 1536, replace=False)
        par = {k: v[ix] for k, v in prev.items()}
        print(
            name,
            "prior scores",
            np.load(f"scores/{name}.npz")["s"][ix, 3:6].mean(0),
            flush=True,
        )
        for limit, reg, flat in [
            (0, 10, False),
            (4, 10, False),
            (5, 10, False),
            (5, 5, False),
            (5, 15, False),
            (5, 10, True),
        ]:
            b = shape_fit(fk, x, pid, limit, beta)[0] if limit else beta
            res = solve(fk, par, x[ix], b[pid[ix]], reg, flat)
            print(
                name,
                limit,
                reg,
                flat,
                metrics(res["pred"], x[ix]).mean(0).round(4),
                "delta angle",
                np.degrees(np.percentile(res["rot_delta"], [50, 95, 99])).round(1),
                flush=True,
            )


def run(fk, name, args):
    out = Path(args.output)
    out.mkdir(exist_ok=True)
    file = out / f"{name}.npz"
    if file.exists():
        raise FileExistsError(file)
    x, pid, prev, beta = read(name)
    b, med = shape_fit(fk, x, pid, args.limit or 5, beta)
    if not args.limit:
        b = beta
    chunks = []
    start = time.monotonic()
    for i in range(0, len(x), args.batch):
        ix = slice(i, i + args.batch)
        res = solve(
            fk,
            {k: v[ix] for k, v in prev.items()},
            x[ix],
            b[pid[ix]],
            args.reg,
            args.flat,
            args.cap,
        )
        chunks.append(res)
        if i == 0:
            print("first batch", name, round(time.monotonic() - start, 2), flush=True)
    data = {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    assert np.array_equal(data["betas"], b[pid])
    assert all(np.isfinite(t).all() for t in data.values())
    tmp = file.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        **data,
        shared_beta=b,
        target_lengths_mm=med,
        reg=args.reg,
        limit=args.limit,
        flat=args.flat,
        cap=args.cap,
    )
    tmp.replace(file)
    print(
        "saved",
        file,
        metrics(data["pred"], x).mean(0),
        round(time.monotonic() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    p.add_argument("--flat", action="store_true")
    p.add_argument("--limit", type=float, default=5)
    p.add_argument("--reg", type=float, default=10)
    p.add_argument("--cap", type=float, default=0)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--output", default="bone")
    args = p.parse_args()
    with torch.no_grad():
        fk = Joints(loadmodel())
        if args.test:
            test(fk)
        else:
            for name in names:
                run(fk, name, args)
