"""Quantum Tunnel Annealing (QTA) vs Simulated Annealing (SA) on a synthetic
beamlet-intensity optimisation problem.

Algorithm source
----------------
J. M. Pakela, I. El Naqa, M. L. Kessler, et al., "Quantum-inspired algorithm for
radiotherapy planning optimization", Med. Phys. 47(1):5-18 (2020),
doi:10.1002/mp.13840.  In that paper a worse solution is accepted with probability
    SA :  exp(-dV / T)
    QTA:  exp(-w * sqrt(dV) / Gamma)
where w is a "barrier width" (extra degree of freedom) and Gamma plays the role of
temperature with the logarithmic schedule  Gamma(t) = Gamma0 * [1 - ln t / ln N].
(Mass and hbar from the WKB derivation are absorbed in w and Gamma.)

What is NOT reproduced
----------------------
The original work used two clinical SBRT liver cases and a commercial-grade dose
engine, an MOCVD-derived width schedule and a Savitzky-Golay post-filter.  Here we
use a synthetic 2-D phantom and a simple fractional-power width schedule, so
results test the *algorithmic* claim (QTA vs SA on a non-convex, DVH-penalised
objective), not the clinical numbers.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from numba import njit

from common import FIGURES, bootstrap_ci, paired_wilcoxon, save_json, seed_everything


# ----------------------------------------------------------------------------
# Synthetic phantom and dose-influence matrix
# ----------------------------------------------------------------------------
def build_phantom(n_beams: int, n_beamlets: int = 20, grid: int = 28, seed: int = 0):
    """2-D phantom: round PTV, crescent OAR next to it, body elsewhere.

    Returns D (n_vox x n_bl) with voxels ordered [PTV | OAR | body], the group
    sizes, and the beam index of each beamlet.
    """
    rng = np.random.default_rng(seed)
    xs = np.arange(grid) - (grid - 1) / 2
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    R = np.hypot(X, Y)
    body = R <= grid / 2 - 1
    ptv = np.hypot(X - 1.5, Y) <= 4.0
    oar = (np.hypot(X + 4.5, Y - 1.0) <= 3.2) & ~ptv & body
    rest = body & ~ptv & ~oar
    groups = [ptv, oar, rest]
    vox = np.concatenate([np.stack([X[g], Y[g]], 1) for g in groups])
    sizes = [int(g.sum()) for g in groups]

    angles = np.linspace(0, 2 * np.pi, n_beams, endpoint=False) + rng.uniform(0, 0.2)
    offs = np.linspace(-grid / 2.8, grid / 2.8, n_beamlets)
    cols, beam_of = [], []
    sigma, mu = 0.9, 0.035
    for k, th in enumerate(angles):
        d = np.array([np.cos(th), np.sin(th)])  # beam direction
        n = np.array([-np.sin(th), np.cos(th)])  # lateral axis
        lat = vox @ n
        depth = vox @ d + grid / 2  # distance from entrance
        for s in offs:
            col = np.exp(-((lat - s) ** 2) / (2 * sigma**2)) * np.exp(-mu * np.clip(depth, 0, None))
            cols.append(col)
            beam_of.append(k)
    D = np.array(cols).T
    D /= D[: sizes[0]].sum(1).mean() / n_beams * 0 + D[: sizes[0]].max()  # scale: max PTV dose per unit
    return D, sizes, np.array(beam_of), n_beamlets


# ----------------------------------------------------------------------------
# Objective (non-convex because of the DVH-count penalties)
# ----------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def objective(dose, b, n_ptv, n_oar, n_bl, n_beams, w_oar, w_body, beta, alpha, oar_cut, oar_frac, ptv_lo, ptv_frac):
    n = dose.shape[0]
    e_ptv = 0.0
    n_under = 0
    for i in range(n_ptv):
        r = dose[i] - 1.0
        e_ptv += r * r
        if dose[i] < ptv_lo:
            n_under += 1
    e_ptv /= n_ptv
    e_oar = 0.0
    n_over = 0
    for i in range(n_ptv, n_ptv + n_oar):
        e_oar += dose[i] * dose[i]
        if dose[i] > oar_cut:
            n_over += 1
    e_oar /= n_oar
    e_body = 0.0
    nb = n - n_ptv - n_oar
    for i in range(n_ptv + n_oar, n):
        e_body += dose[i] * dose[i]
    e_body /= nb
    smooth = 0.0
    for k in range(n_beams):
        for j in range(1, n_bl - 1):
            idx = k * n_bl + j
            t = b[idx - 1] - 2.0 * b[idx] + b[idx + 1]
            smooth += t * t
    smooth /= b.shape[0]
    f_under = n_under / n_ptv
    f_over = n_over / n_oar
    pen = 0.0
    if f_under > ptv_frac:
        pen += (f_under - ptv_frac) ** 2
    if f_over > oar_frac:
        pen += (f_over - oar_frac) ** 2
    return e_ptv + w_oar * e_oar + w_body * e_body + beta * smooth + alpha * pen


OBJ_PARAMS = dict(w_oar=0.4, w_body=0.05, beta=2.0, alpha=3.0, oar_cut=0.35, oar_frac=0.25, ptv_lo=0.95, ptv_frac=0.05)


@njit(cache=True, fastmath=True)
def anneal(D, b0, n_ptv, n_oar, n_bl, n_beams, n_iter, mode, g0, w_scale, step, seed, n_check,
           w_oar, w_body, beta, alpha, oar_cut, oar_frac, ptv_lo, ptv_frac):
    """mode 0 = SA, mode 1 = QTA.  Returns best-so-far energy at n_check checkpoints and final b."""
    n_check = min(n_check, n_iter)
    if n_check < 1:
        raise ValueError("n_iter must be at least 1")
    np.random.seed(seed)
    b = b0.copy()
    dose = D @ b
    e = objective(dose, b, n_ptv, n_oar, n_bl, n_beams, w_oar, w_body, beta, alpha, oar_cut, oar_frac, ptv_lo, ptv_frac)
    best = e
    best_b = b.copy()
    trace = np.empty(n_check)
    nb = b.shape[0]
    ln_n = np.log(max(n_iter, 2))
    chk = max(1, n_iter // n_check)
    for t in range(1, n_iter + 1):
        gam = g0 * (1.0 - np.log(t) / ln_n)
        if gam < 1e-12:
            gam = 1e-12
        j = np.random.randint(0, nb)
        old = b[j]
        new = old + np.random.randn() * step
        if new < 0.0:
            new = 0.0
        delta = new - old
        if delta == 0.0:
            if t % chk == 0 and t // chk <= n_check:
                trace[t // chk - 1] = best
            continue
        dose_new = dose + D[:, j] * delta
        b[j] = new
        e_new = objective(dose_new, b, n_ptv, n_oar, n_bl, n_beams, w_oar, w_body, beta, alpha, oar_cut, oar_frac, ptv_lo, ptv_frac)
        dv = e_new - e
        if dv <= 0.0:
            acc = True
        else:
            if mode == 0:
                p = np.exp(-dv / gam)
            else:
                # barrier width: fractional-power growth with squared-sine modulation
                frac = t / n_iter
                w = w_scale * frac ** (1.0 / 3.0) * (1.0 + np.sin(6.0 * np.pi * frac) ** 2)
                p = np.exp(-w * np.sqrt(dv) / gam)
            acc = np.random.random() < p
        if acc:
            dose = dose_new
            e = e_new
            if e < best:
                best = e
                best_b[:] = b
        else:
            b[j] = old
        if t % chk == 0 and t // chk <= n_check:
            trace[t // chk - 1] = best
    return trace, best_b


def run(D, sizes, n_bl, n_beams, n_iter, mode, g0, w_scale, step, seed, n_check=200):
    b0 = np.full(D.shape[1], 0.1)
    p = OBJ_PARAMS
    return anneal(D, b0, sizes[0], sizes[1], n_bl, n_beams, n_iter, mode, g0, w_scale, step, seed, n_check,
                  p["w_oar"], p["w_body"], p["beta"], p["alpha"], p["oar_cut"], p["oar_frac"], p["ptv_lo"], p["ptv_frac"])


def iters_to_reach(trace, target, n_iter):
    hit = np.where(trace <= target)[0]
    return np.nan if len(hit) == 0 else (hit[0] + 1) * (n_iter // len(trace))


# ----------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------
CASES = {"easy_12beams": 12, "hard_5beams": 5}


def tune(D, sizes, n_bl, n_beams, n_iter, tune_seeds):
    """Grid-tune SA (Gamma0) and QTA (Gamma0, w) on seeds disjoint from the test seeds."""
    g_grid = [0.001, 0.003, 0.01, 0.03, 0.1]
    w_grid = [0.1, 0.3, 1.0, 3.0, 10.0]
    step = 0.1

    def score(mode, g0, w):
        vals = [run(D, sizes, n_bl, n_beams, n_iter, mode, g0, w, step, s)[0][-1] for s in tune_seeds]
        return float(np.mean(vals))

    sa = min(((score(0, g, 0.0), g) for g in g_grid))
    qta = min(((score(1, g, w), g, w) for g in g_grid for w in w_grid))
    return dict(sa_g0=sa[1], sa_score=sa[0], qta_g0=qta[1], qta_w=qta[2], qta_score=qta[0], step=step)


def main(n_iter: int, n_seeds: int, quick: bool):
    seed_everything(0)
    out = {"config": dict(n_iter=n_iter, n_seeds=n_seeds, objective=OBJ_PARAMS), "cases": {}}
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(CASES), figsize=(10, 3.8), sharey=False)
    for ax, (name, n_beams) in zip(np.atleast_1d(axes), CASES.items()):
        D, sizes, _, n_bl = build_phantom(n_beams, seed=1)
        t0 = time.time()
        hp = tune(D, sizes, n_bl, n_beams, n_iter // 2 if quick else n_iter, tune_seeds=range(1000, 1004))
        seeds = range(n_seeds)
        tr = {0: [], 1: []}
        for s in seeds:
            tr[0].append(run(D, sizes, n_bl, n_beams, n_iter, 0, hp["sa_g0"], 0.0, hp["step"], s)[0])
            tr[1].append(run(D, sizes, n_bl, n_beams, n_iter, 1, hp["qta_g0"], hp["qta_w"], hp["step"], s)[0])
        tr = {k: np.array(v) for k, v in tr.items()}
        # reference = best energy found by any run in this case (non-convex => no certified optimum)
        e_ref = float(min(tr[0][:, -1].min(), tr[1][:, -1].min()))
        res = {"hyperparams": hp, "e_ref": e_ref, "n_vox": D.shape[0], "n_beamlets": D.shape[1]}
        for tol in (0.05, 0.10, 0.25):
            target = e_ref * (1 + tol)
            its = {m: np.array([iters_to_reach(x, target, n_iter) for x in tr[m]]) for m in (0, 1)}
            reached = {m: float(np.mean(~np.isnan(its[m]))) for m in (0, 1)}
            med = {m: (float(np.nanmedian(its[m])) if np.any(~np.isnan(its[m])) else None) for m in (0, 1)}
            res[f"tol{int(tol*100)}"] = dict(reached_SA=reached[0], reached_QTA=reached[1], median_iters_SA=med[0],
                                              median_iters_QTA=med[1],
                                              speedup=(None if None in med.values() else 1 - med[1] / med[0]))
        fin = {m: tr[m][:, -1] for m in (0, 1)}
        stat, p = paired_wilcoxon(fin[0], fin[1])
        res["final_energy"] = dict(
            SA_mean=float(fin[0].mean()), SA_ci=bootstrap_ci(fin[0]), QTA_mean=float(fin[1].mean()),
            QTA_ci=bootstrap_ci(fin[1]), wilcoxon_p=p, qta_better_frac=float(np.mean(fin[1] < fin[0])))
        res["runtime_s"] = time.time() - t0
        out["cases"][name] = res
        x = np.linspace(0, n_iter, tr[0].shape[1])
        for m, lab, c in ((0, "SA", "C0"), (1, "QTA", "C3")):
            med = np.median(tr[m], 0)
            lo, hi = np.quantile(tr[m], [0.1, 0.9], axis=0)
            ax.plot(x, med, c, label=lab)
            ax.fill_between(x, lo, hi, color=c, alpha=0.2)
        ax.axhline(e_ref, color="k", ls=":", lw=0.8)
        ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_title(name.replace("_", " "))
    np.atleast_1d(axes)[0].set_ylabel("best objective so far"); np.atleast_1d(axes)[0].legend()
    fig.tight_layout(); fig.savefig(FIGURES / "qta_convergence.pdf"); fig.savefig(FIGURES / "qta_convergence.png", dpi=160)
    save_json(out, "qta_results.json")
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter", type=int, default=200_000)
    ap.add_argument("--n-seeds", type=int, default=30)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.n_iter, a.n_seeds, a.quick)
