import numpy as np
from baseline import metrics

rng = np.random.default_rng(20261214)
x = rng.standard_normal((64, 13, 3))
r = np.linalg.qr(rng.standard_normal((64, 3, 3)))[0]
assert (np.linalg.det(r) > 0).all()
assert abs(metrics(x, x)).max() < 1.0e-9
t = metrics(x, x + np.array([0.02, 0, 0]))
assert np.allclose(t, [20, 0, 0], atol=1.0e-8)
assert metrics(x, (x @ r) * 1.2 + 0.5)[:, 2].max() < 1.0e-8
assert metrics(x, x * [-1, 1, 1])[:, 2].min() > 1.0
print("Identity, translation, similarity and reflection tests passed.")
