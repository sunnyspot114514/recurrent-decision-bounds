"""Exact binary example and a sampled rotation path. No engine data required."""
import numpy as np
from lift import sandwich

# Two equally probable histories: static and 2 pi around z, 12 small steps.
# Independent reconstruction from principal angles of the SO(3) increments.
theta = np.arange(13)[None, :] * np.array([[0.], [np.pi/6]])
q = np.zeros((2, 13, 4))
q[..., 0], q[..., 3] = np.cos(theta/2), np.sin(theta/2)
r = sandwich(q[:, :, None, :], np.eye(3))
assert np.allclose(r[0, -1], r[1, -1], atol=1e-14)
assert np.allclose(r[0, :, 2], r[1, :, 2], atol=1e-14)
# Interference with a fixed reference makes the relative sign observable.
y = (q[:, -1, 0] < 0).astype(int)
assert y.tolist() == [0, 1]
delta = r[:, 1:] @ r[:, :-1].swapaxes(-1, -2)
angle = np.arctan2(delta[..., 0, 1], delta[..., 0, 0])
assert np.array_equal(np.cos(angle.sum(1)/2) < 0, y)
print('Reference-sensitive target: terminal rotation 1/2, lift 2/2, rotation path 2/2')
