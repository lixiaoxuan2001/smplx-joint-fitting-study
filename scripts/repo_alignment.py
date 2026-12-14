"""独立逐样本核对 PA。原实验另与上游 rigid_align 做了交叉核对。"""

import numpy as np


def rigid_align(source, target):
    x = source - source.mean(axis=0)
    y = target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(y.T @ x)
    sign = 1 if np.linalg.det(u @ vt) > 0 else -1
    rotation = u @ np.diag([1, 1, sign]) @ vt
    rotated = x @ rotation.T
    scale = np.vdot(rotated, y) / np.vdot(x, x)
    return scale * rotated + target.mean(axis=0)
