"""Recover permeability from noisy Darcy pressure and flux observations."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import torch
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from sklearn.cluster import DBSCAN, KMeans

import problem
from problem import DEVICE


@dataclass
class Config:
    name: str
    case: str = "curved_channel"
    placement: str = "dbscan"  # dbscan | kmeans | peaks
    n_locals: int = 6
    growth: str = "2-4-6"  # none | 2-4-6 | 2-5-8
    eps: float = 0.06
    min_samples: int = 8
    quantile: float = 0.90
    global_freqs: tuple[float, ...] = (1, 2, 4, 8, 12)
    local_freqs: tuple[float, ...] = (2, 4, 8, 12, 16)
    hidden_dim: int = 32
    hidden_layers: int = 2
    seed: int = 709
    coverage_aware: bool = False  # s8c: down-weight already-covered regions
    iou_max: float = 0.30  # s8c: reject new boxes overlapping existing ones

    @property
    def growth_steps(self) -> list[int]:
        if self.growth == "none":
            return [self.n_locals]
        return [int(x) for x in self.growth.split("-")]

    @property
    def growth_schedule(self) -> dict[int, int]:
        """Map stage index -> cumulative number of active locals."""
        if self.growth == "none":
            return {2: self.n_locals}
        steps = self.growth_steps
        if len(steps) == 3:
            return {2: steps[0], 4: steps[1], 5: steps[2]}
        if len(steps) == 4:
            return {2: steps[0], 3: steps[1], 4: steps[2], 5: steps[3]}
        raise ValueError(f"unsupported growth plan: {self.growth}")

    @property
    def n_max(self) -> int:
        return max(self.n_locals, max(self.growth_steps))


def _zero_local(branch):
    with torch.no_grad():
        branch.network.output.weight.zero_()
        branch.network.output.bias.zero_()
        if branch.network.cross_output is not None:
            branch.network.cross_output.weight.zero_()


class InverseModel(torch.nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.active = False
        self.active_indices: list[int] = []
        self.net = problem.SFDNN(
            [[0, 1], [0, 1]],
            list(config.global_freqs),
            hidden_dim=config.hidden_dim,
            hidden_layers=config.hidden_layers,
            learnable_frequencies=True,
            frequency_convention="cycles_unit",
            local_tensor_product_head=True,
        )
        specs = [
            problem.SubdomainSpec(
                (max(0, x - 0.25), max(0, y - 0.25)),
                (min(1, x + 0.25), min(1, y + 0.25)),
                (0.08, 0.08),
                0,
                0,
            )
            for x in [0.2, 0.5, 0.8]
            for y in [0.3, 0.7]
        ]
        if len(specs) < config.n_max:
            specs += specs[: config.n_max - len(specs)]
        self.net.add_subdomains(specs[: config.n_max], list(config.local_freqs))
        torch.nn.init.zeros_(self.net.base.output.weight)
        torch.nn.init.zeros_(self.net.base.output.bias)
        for branch in self.net.locals:
            _zero_local(branch)
            for parameter in branch.parameters():
                parameter.requires_grad = False

    def activate(self, indices):
        for index in indices:
            branch = self.net.locals[index]
            for parameter in branch.parameters():
                parameter.requires_grad = True
            _zero_local(branch)
            if index not in self.active_indices:
                self.active_indices.append(index)
        self.active = bool(self.active_indices)

    def forward(self, x):
        return (self.net(x) if self.active else self.net.base_forward(x)).ravel()


def _score(model, p, d):
    before = problem.field(model, p.xy)
    k = np.exp(np.clip(before, -8, 8))
    pred, cache = p.forward(k)
    gobs = np.zeros_like(pred)
    nf = d["nf"]
    gobs[:nf] = (
        2 * (pred[:nf] - d["observed"][:nf]) / d["scale"] ** 2 / d["observed"][:nf].size
    )
    g = p.gradient(cache, gobs) * k
    score = gaussian_filter(g.reshape(p.n + 1, p.n + 1) ** 2, sigma=0.10 * p.n)
    return before, score


def _assign(model, p, index, lo, hi):
    branch = model.net.locals[index]
    problem.geometry(branch, np.asarray(lo), np.asarray(hi), 0.08)
    _zero_local(branch)


def _clusters(points, score, config: Config, k):
    """Return up to k (weight, point array) clusters for the chosen mode."""
    if config.placement == "peaks":
        return []
    flat = score.ravel()
    threshold = np.quantile(flat, config.quantile)
    index = np.flatnonzero(flat >= threshold)
    if index.size > 8000:
        index = index[np.argsort(flat[index])[-8000:]]
    coordinates = points[index]
    if coordinates.shape[0] < 10:
        return []
    labels = None
    if config.placement == "dbscan":
        labels = DBSCAN(eps=config.eps, min_samples=config.min_samples).fit_predict(
            coordinates
        )
    found = []
    if labels is not None:
        for label in sorted(set(labels)):
            if label == -1:
                continue
            member = labels == label
            if member.sum() < 5:
                continue
            found.append((float(flat[index[member]].mean()), coordinates[member]))
    found.sort(key=lambda item: -item[0])
    if len(found) < k:
        # A connected sensitivity ridge is common; split it into k compact
        # regions.  This is the dynamic/robust part of the placement.
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(
            coordinates
        )
        found = []
        for label in range(k):
            member = labels == label
            if member.sum() < 5:
                continue
            found.append((float(flat[index[member]].mean()), coordinates[member]))
        found.sort(key=lambda item: -item[0])
    return found


def _iou(a_lo, a_hi, b_lo, b_hi):
    inter = np.maximum(0.0, np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo))
    area = float(np.prod(inter))
    if area <= 0:
        return 0.0
    union = float(np.prod(a_hi - a_lo) + np.prod(b_hi - b_lo) - area)
    return area / max(union, 1e-12)


def _reject(lo, hi, boxes, iou_max):
    return any(
        _iou(lo, hi, other_lo, other_hi) > iou_max for other_lo, other_hi in boxes
    )


def _window_coverage(model, p, exclude):
    """Max existing-window coverage, excluding the indices being placed now."""
    coverage = np.zeros(p.xy.shape[0])
    for i, branch in enumerate(model.net.locals):
        if i not in model.active_indices or i in exclude:
            continue
        with torch.no_grad():
            coordinates = torch.as_tensor(
                p.xy, device=DEVICE, dtype=torch.get_default_dtype()
            )
            window = branch.window(coordinates).ravel().cpu().numpy()
        coverage = np.maximum(coverage, window)
    return coverage


def place(model, p, d, indices, config: Config, *, out=None, tag=None):
    """Assign compact windows; optionally coverage-aware and overlap-rejecting."""
    before, score = _score(model, p, d)
    raw_score = score.copy()
    coverage = np.zeros(p.xy.shape[0])
    if config.coverage_aware:
        coverage = _window_coverage(model, p, set(indices))
        score = score * np.clip(1.0 - coverage, 0.0, 1.0).reshape(score.shape)
        score[coverage.reshape(score.shape) > 0.5] = 0.0
    if out is not None and tag is not None:
        np.savez_compressed(
            out / f"sensitivity_{tag}.npz",
            raw=raw_score,
            adjusted=score,
            coverage=coverage.reshape(score.shape),
        )

    found = _clusters(p.xy, score, config, len(indices))
    old_boxes = [
        (branch.lower.cpu().numpy().copy(), branch.upper.cpu().numpy().copy())
        for i, branch in enumerate(model.net.locals)
        if i in model.active_indices and i not in indices
    ]
    boxes = list(old_boxes)
    selected = []
    used = 0
    working = score.copy()

    for index in indices:
        assigned = False
        # Try DBSCAN / k-means clusters first.
        while used < len(found):
            _, cluster = found[used]
            used += 1
            lo = np.maximum(0.0, cluster.min(axis=0) - 0.06)
            hi = np.minimum(1.0, cluster.max(axis=0) + 0.06)
            lo = np.clip(np.minimum(lo, hi - 0.12), 0.0, 1.0)
            hi = np.clip(np.maximum(hi, lo + 0.12), 0.0, 1.0)
            if config.coverage_aware and _reject(lo, hi, boxes, config.iou_max):
                continue
            assigned = True
            break
        # Peak fallback, also respecting the overlap rule.
        if not assigned:
            for _ in range(64):
                ix = np.unravel_index(np.argmax(working), working.shape)
                center = np.clip(np.array(ix) / p.n, 0.08, 0.92)
                lo = np.maximum(0.0, center - 0.20)
                hi = np.minimum(1.0, center + 0.20)
                working[
                    np.linalg.norm(p.xy - center, axis=1).reshape(working.shape) < 0.18
                ] = -1
                if not config.coverage_aware or not _reject(
                    lo, hi, boxes, config.iou_max
                ):
                    assigned = True
                    break
        if not assigned:  # last resort: tiny center box, never crash the run
            lo = np.array([0.45, 0.45])
            hi = np.array([0.55, 0.55])
        _assign(model, p, index, lo, hi)
        boxes.append((lo, hi))
        selected.append(model.net.locals[index].spec.as_dict())

    after = problem.field(model, p.xy)
    difference = float(np.abs(after - before).max())
    assert difference < 1e-12, difference
    return dict(
        specs=selected,
        initial_field_difference=difference,
        placement=config.placement,
        coverage_aware=config.coverage_aware,
        iou_max=config.iou_max,
    )


class Budget(Exception):
    pass


def run_config(config: Config, output_root: Path, smoke=False):
    out = output_root / ("smoke" if smoke else "results") / config.name / config.case
    if (out / "RESULT.json").exists():
        print(f"SKIP {config.name}/{config.case}", flush=True)
        return None
    out.mkdir(parents=True, exist_ok=True)
    problem.save(out / "config.json", config.__dict__)
    d = problem.data(config.case, "standard")
    n = 16 if smoke else 256
    p = problem.physics(config.case, n, d["sensors"])
    nf = d["nf"]
    torch.manual_seed(config.seed)
    model = InverseModel(config).to(DEVICE).double()
    bestmodel = copy.deepcopy(model)
    besth = np.zeros((n + 1) ** 2)
    best = float("inf")
    bestmeta = {}
    hist = []
    logs = []
    calls = 0
    started = time.time()
    cap = 8 if smoke else 420
    weights = [1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-6]
    schedule = config.growth_schedule
    previous = 0

    def checkpoint():
        np.savez_compressed(out / "best.npz", logk=besth, grid=n)
        torch.save(
            dict(
                state=bestmodel.state_dict(),
                metadata={**bestmeta, "active_indices": bestmodel.active_indices},
                config=config.__dict__,
            ),
            out / "best.pt",
        )

    for stage, weight in enumerate(weights):
        model = copy.deepcopy(bestmodel)
        stagecalls = 0
        if stage in schedule:
            target = schedule[stage]
            indices = list(range(previous, target))
            if indices:
                model.activate(indices)
                info = place(model, p, d, indices, config, out=out, tag=stage)
                name = "placement_2.json" if stage == 2 else f"growth_{stage}.json"
                problem.save(out / name, info)
                bestmodel = copy.deepcopy(model)
                checkpoint()
            previous = target

        params = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        sizes = [parameter.numel() for parameter in params]
        z = np.concatenate(
            [parameter.detach().cpu().numpy().ravel() for parameter in params]
        )

        def objective(z):
            nonlocal best, besth, bestmodel, bestmeta, calls, stagecalls
            if stagecalls >= cap:
                raise Budget()
            offset = 0
            with torch.no_grad():
                for parameter, size in zip(params, sizes):
                    parameter.copy_(
                        torch.as_tensor(
                            z[offset : offset + size].reshape(parameter.shape),
                            device=DEVICE,
                        )
                    )
                    offset += size
            model.zero_grad()
            raw = problem.field(model, p.xy)
            if not np.isfinite(raw).all():
                raise FloatingPointError("Nonfinite log field")
            h = np.clip(raw, -8, 8)
            k = np.exp(h)
            pred, cache = p.forward(k)
            residual = (pred - d["observed"]) / d["scale"]
            loss = float(np.mean(residual[:nf] ** 2))
            held = float(np.sqrt(np.mean(residual[nf:] ** 2)))
            gobs = np.zeros_like(pred)
            gobs[:nf] = (
                2
                * (pred[:nf] - d["observed"][:nf])
                / d["scale"] ** 2
                / d["observed"][:nf].size
            )
            reg, rg = problem.regularize(h, n, weight)
            gradient = (p.gradient(cache, gobs) * k + rg) * ((raw >= -8) & (raw <= 8))
            for start in range(0, len(h), 2048):
                model(
                    torch.as_tensor(p.xy[start : start + 2048], device=DEVICE)
                ).backward(
                    torch.as_tensor(gradient[start : start + 2048], device=DEVICE)
                )
            jac = np.concatenate(
                [
                    (
                        parameter.grad.cpu().numpy().ravel()
                        if parameter.grad is not None
                        else np.zeros(parameter.numel())
                    )
                    for parameter in params
                ]
            )
            calls += 1
            stagecalls += 1
            if held < best - 1e-12:
                best = held
                besth = h.copy()
                bestmodel = copy.deepcopy(model)
                bestmeta = dict(
                    call=calls,
                    stage=stage,
                    weight=weight,
                    active_indices=list(model.active_indices),
                )
            hist.append(
                dict(
                    calls=calls,
                    stage=stage,
                    fit=float(np.sqrt(loss)),
                    holdout=held,
                    best_holdout=best,
                    objective=loss + reg,
                    rhs=3 * p.forward_calls + p.adjoint_rhs,
                    seconds=time.time() - started,
                    parameter_count=len(z),
                    active_domains=len(model.active_indices),
                    clipped_fraction=float(np.mean(raw != h)),
                )
            )
            if calls % 10 == 0 or calls == 1:
                checkpoint()
                problem.save(out / "history.json", hist)
            if calls % 200 == 0 and not smoke:
                problem.plot(config.case, out, h, n, hist, f"{calls:05d}", model)
            return loss + reg, jac

        try:
            result = minimize(
                objective,
                z,
                jac=True,
                method="L-BFGS-B",
                options=dict(
                    maxiter=cap, maxfun=cap, maxls=20, maxcor=20, ftol=1e-12, gtol=1e-8
                ),
            )
            message = str(result.message)
        except Budget:
            message = "hard objective-call cap reached"
        logs.append(
            dict(
                stage=stage,
                weight=weight,
                calls=stagecalls,
                message=message,
                best_holdout=best,
            )
        )
        problem.save(out / "stages.json", logs)
        checkpoint()
        problem.save(out / "history.json", hist)

    training_seconds = time.time() - started
    rhs = 3 * p.forward_calls + p.adjoint_rhs
    error = problem.plot(config.case, out, besth, n, hist, "selected", bestmodel)
    solver = problem.physics(config.case, 32 if smoke else 512, d["validation"])
    pred, _ = solver.forward(np.exp(problem.resample(besth, n, solver.xy)))
    coarse = problem.physics(config.case, n, d["validation"])
    cp, _ = coarse.forward(np.exp(problem.resample(besth, n, coarse.xy)))
    row = dict(
        name=config.name,
        case=config.case,
        placement=config.placement,
        n_locals=config.n_locals,
        growth=config.growth,
        eps=config.eps,
        min_samples=config.min_samples,
        quantile=config.quantile,
        global_freqs=list(config.global_freqs),
        local_freqs=list(config.local_freqs),
        hidden_dim=config.hidden_dim,
        hidden_layers=config.hidden_layers,
        seed=config.seed,
        coverage_aware=config.coverage_aware,
        iou_max=config.iou_max,
        coefficient_pct=error,
        holdout_pct=100 * best,
        independent_observation_pct=float(
            100 * np.sqrt(np.mean(((pred - d["validation_clean"]) / d["scale"]) ** 2))
        ),
        grid_gap_pct=float(100 * np.sqrt(np.mean(((cp - pred) / d["scale"]) ** 2))),
        calls=calls,
        rhs=rhs,
        training_seconds=training_seconds,
        selected=bestmeta,
        selected_domains=len(bestmeta.get("active_indices", [])),
        parameter_count=sum(
            parameter.numel()
            for parameter in bestmodel.parameters()
            if parameter.requires_grad
        ),
        training_grid=n,
        reference_grid=32 if smoke else 512,
    )
    problem.save(out / "RESULT.json", row)
    problem.save(out / "history.json", hist)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use a reduced grid and optimization budget",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    run_config(Config(name="sfdnn_a"), args.output, smoke=args.smoke)
