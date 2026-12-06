"""Nodal conservative Darcy operator, sensor pressure/flux and exact discrete derivatives."""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


class Darcy:
    def __init__(self, n, sensors):
        self.n = n
        axis = np.linspace(0, 1, n + 1)
        x, y = np.meshgrid(axis, axis, indexing="ij")
        self.xy = np.stack([x.ravel(), y.ravel()], 1)
        ids = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
        self.inside = ids[1:-1, 1:-1].ravel()
        N = len(self.xy)
        m = len(self.inside)
        self.i = np.r_[ids[:-1, 1:-1].ravel(), ids[1:-1, :-1].ravel()]
        self.j = np.r_[ids[1:, 1:-1].ravel(), ids[1:-1, 1:].ravel()]
        e = len(self.i)
        fullB = sp.csr_matrix(
            (
                np.r_[np.ones(e), -np.ones(e)],
                (np.r_[np.arange(e), np.arange(e)], np.r_[self.i, self.j]),
            ),
            shape=(e, N),
        )
        self.B = fullB[:, self.inside]
        sx = np.minimum((sensors[:, 0] * n).astype(int), n - 1)
        sy = np.minimum((sensors[:, 1] * n).astype(int), n - 1)
        tx = sensors[:, 0] * n - sx
        ty = sensors[:, 1] * n - sy
        cols = np.stack(
            [ids[sx, sy], ids[sx + 1, sy], ids[sx, sy + 1], ids[sx + 1, sy + 1]], 1
        )
        weights = np.stack(
            [(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1
        )
        self.Hfull = sp.csr_matrix(
            (weights.ravel(), (np.repeat(np.arange(len(sensors)), 4), cols.ravel())),
            shape=(len(sensors), N),
        )
        self.H = self.Hfull[:, self.inside]
        D = sp.diags(
            [-np.ones(n) * n / 2, np.ones(n) * n / 2],
            [-1, 1],
            shape=(n + 1, n + 1),
            format="lil",
        )
        D[0, 0] = -n
        D[0, 1] = n
        D[-1, -2] = -n
        D[-1, -1] = n
        D = D.tocsr()
        self.Gx = (self.Hfull @ sp.kron(D, sp.eye(n + 1)))[:, self.inside]
        self.Gy = (self.Hfull @ sp.kron(sp.eye(n + 1), D))[:, self.inside]
        xx, yy = self.xy[self.inside].T
        self.f = np.stack(
            [
                np.ones(m),
                np.sin(np.pi * xx) * np.sin(2 * np.pi * yy),
                np.sin(2 * np.pi * xx) * np.sin(np.pi * yy),
            ],
            1,
        )
        self.forward_calls = 0
        self.adjoint_rhs = 0
        self.tangent_rhs = 0

    def forward(self, k):
        a, b = k[self.i], k[self.j]
        face = 2 * a * b / (a + b) * self.n**2
        lu = splu((self.B.T @ sp.diags(face) @ self.B).tocsc())
        u = lu.solve(self.f)
        ks = self.Hfull @ k
        gx = self.Gx @ u
        gy = self.Gy @ u
        obs = np.stack([self.H @ u, -ks[:, None] * gx, -ks[:, None] * gy], -1)
        self.forward_calls += 1
        return obs, (k, lu, u, ks, gx, gy)

    def gradient(self, cache, g):
        k, lu, u, ks, gx, gy = cache
        rhs = (
            self.H.T @ g[:, :, 0]
            - self.Gx.T @ (ks[:, None] * g[:, :, 1])
            - self.Gy.T @ (ks[:, None] * g[:, :, 2])
        )
        lam = lu.solve(rhs, trans="T")
        self.adjoint_rhs += 3
        v = -np.sum((self.B @ u) * (self.B @ lam), axis=1) * self.n**2
        a, b = k[self.i], k[self.j]
        grad = np.zeros_like(k)
        np.add.at(grad, self.i, v * 2 * b * b / (a + b) ** 2)
        np.add.at(grad, self.j, v * 2 * a * a / (a + b) ** 2)
        grad += self.Hfull.T @ (-np.sum(g[:, :, 1] * gx + g[:, :, 2] * gy, axis=1))
        return grad
