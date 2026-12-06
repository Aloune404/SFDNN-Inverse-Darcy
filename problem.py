"""Curved-channel input, Darcy loads, regularization and evaluation."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.interpolate import RegularGridInterpolator
from networks import SFDNN, SubdomainSpec
from darcy import Darcy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def data(case, condition):
    path = Path(__file__).parent / "data" / "curved_channel_2821.npz"
    with np.load(path, allow_pickle=False) as source:
        values = dict(source.items())
    digest = hashlib.sha256(values["observed"].tobytes()).hexdigest()
    if digest != "5d292b3b96715d023a92084b117ef38f3bcd586c20e0f3b862fa52f2cbe6b394":
        raise ValueError("Observation checksum mismatch")
    values["nf"] = int(values["nf"])
    return values


def truth(case, xy):
    x, y = xy.T

    background = 0.3 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    channel = np.exp(-0.5 * ((y - 0.5 - 0.15 * np.sin(2 * np.pi * x)) / 0.06) ** 2)
    fine = 0.7 * channel * (1 + 0.3 * np.sin(32 * np.pi * x))
    return np.exp(background + fine)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    for _ in range(50):
        try:
            tmp.write_text(
                json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.1)
    raise PermissionError(str(path))


def physics(case, n, sensors):
    return Darcy(n, sensors)


def resample(h, n, xy):
    return RegularGridInterpolator(
        (np.linspace(0, 1, n + 1),) * 2, h.reshape(n + 1, n + 1)
    )(xy)


def regularize(h, n, weight):
    z = h.reshape(n + 1, n + 1)
    dx = (z[1:, :-1] - z[:-1, :-1]) * n
    dy = (z[:-1, 1:] - z[:-1, :-1]) * n
    norm = np.sqrt(dx * dx + dy * dy + 0.05**2)
    value = weight * np.mean(norm - 0.05 + 0.005 * (dx * dx + dy * dy))
    gx = weight * (dx / norm + 0.01 * dx) / n
    gy = weight * (dy / norm + 0.01 * dy) / n
    g = np.zeros_like(z)
    g[1:, :-1] += gx
    g[:-1, 1:] += gy
    g[:-1, :-1] -= gx + gy
    return float(value), g.ravel()


def field(model, xy):
    with torch.no_grad():
        return np.concatenate(
            [
                model(torch.as_tensor(x, device=DEVICE)).cpu().numpy()
                for x in np.array_split(xy, max(1, int(np.ceil(len(xy) / 2048))))
            ]
        )


def geometry(branch, lo, hi, transition):
    branch.spec = SubdomainSpec(
        tuple(float(x) for x in lo),
        tuple(float(x) for x in hi),
        (transition, transition),
        0,
        0,
    )
    with torch.no_grad():
        branch.lower.copy_(torch.as_tensor(lo, device=DEVICE))
        branch.upper.copy_(torch.as_tensor(hi, device=DEVICE))
        branch.transition.fill_(transition)
    branch.taper_lower = tuple(lo > 1e-7)
    branch.taper_upper = tuple(hi < 1 - 1e-7)


def plot(case, out, h, n, history, tag, model=None):
    axis = np.linspace(0, 1, 257)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    xy = np.stack([xx.ravel(), yy.ravel()], 1)
    exact = truth(case, xy)
    pred = np.exp(resample(h, n, xy))
    err = float(100 * np.linalg.norm(pred - exact) / np.linalg.norm(exact))
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained")
    lo = min(exact.min(), pred.min())
    hi = max(exact.max(), pred.max())
    lim = max(abs(pred - exact).max(), 1e-12)
    for ax, z, title, kw in zip(
        axs[:3],
        [exact, pred, pred - exact],
        ["Reference: evaluation only", "Recovered K", "K error"],
        [
            dict(vmin=lo, vmax=hi),
            dict(vmin=lo, vmax=hi),
            dict(vmin=-lim, vmax=lim, cmap="RdBu_r"),
        ],
    ):
        im = ax.imshow(z.reshape(257, 257).T, origin="lower", extent=[0, 1, 0, 1], **kw)
        fig.colorbar(im, ax=ax)
        ax.set_title(title)
    for key in ["fit", "holdout"]:
        axs[3].semilogy(
            [r["calls"] for r in history], [r[key] for r in history], label=key
        )
    axs[3].legend()
    fig.suptitle(f"{case} / {tag} / K error {err:.3f}%")
    fig.savefig(out / f"plot_{tag}.png", dpi=120)
    plt.close(fig)
    if model is not None:
        # Use a separate regular 129x129 plotting grid, with shared local scales.
        q = np.linspace(0, 1, 129)
        x1, x2 = np.meshgrid(q, q, indexing="ij")
        x = torch.as_tensor(np.stack([x1.ravel(), x2.ravel()], 1), device=DEVICE)
        with torch.no_grad():
            base = model.net.base_forward(x).ravel().cpu().numpy()
            parts = np.array([b(x, x).ravel().cpu().numpy() for b in model.net.locals])
            windows = np.array(
                [b.window(x).ravel().cpu().numpy() for b in model.net.locals]
            )
            full = model(x).cpu().numpy()
        active = parts if model.active else np.zeros_like(parts)
        assert np.max(abs(base + active.sum(0) - full)) < 1e-10
        count = len(parts)
        fig, axs = plt.subplots(
            3, max(count, 4), figsize=(3 * max(count, 4), 9), layout="constrained"
        )
        for ax in axs.ravel():
            ax.set_visible(False)

        def draw(ax, z, title, vmin=None, vmax=None, cmap="viridis"):
            ax.set_visible(True)
            im = ax.imshow(
                z.reshape(129, 129).T,
                origin="lower",
                extent=[0, 1, 0, 1],
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
            )
            fig.colorbar(im, ax=ax, shrink=0.7)
            ax.set_title(title)

        lim = max(abs(base).max(), abs(active.sum(0)).max(), abs(full).max(), 1e-12)
        for ax, z, title in zip(
            axs[0, :3],
            [base, active.sum(0), full],
            ["Global log-K", "Active local sum", "Full log-K"],
        ):
            draw(ax, z, title, -lim, lim, "RdBu_r")
        draw(axs[0, 3], np.exp(np.clip(full, -8, 8)), "Recovered K")
        lim = max(abs(active).max(), 1e-12)
        for i, b in enumerate(model.net.locals):
            draw(axs[1, i], active[i], f"Local {i}", -lim, lim, "RdBu_r")
            draw(axs[2, i], windows[i], f"Window {i}", 0, 1)
            lo = b.lower.cpu().numpy()
            hi = b.upper.cpu().numpy()
            axs[0, 3].add_patch(Rectangle(lo, *(hi - lo), fill=False, color="black"))
        fig.suptitle(f"{case} / {tag} / active={model.active}")
        fig.savefig(out / f"domains_{tag}.png", dpi=100)
        plt.close(fig)
    return err
