"""QAOA vs classical heuristics on a QUBO beam-angle-selection toy problem.

Algorithm sources
-----------------
* QAOA: E. Farhi, J. Goldstone, S. Gutmann, arXiv:1411.4028 (2014).
* QUBO/Ising formulation of beam-angle optimisation for radiotherapy: see the article's refs
  (Malekmohammadi et al. 2020 'HERO'; Rahimi et al. 2026) and the QUBO beam-angle study found in
  PMC12036446 ("A quantum computing approach to beam angle optimization").
* The problem here is a *self-made small instance*, not a clinical case: choose k of m candidate
  coplanar beam angles on the synthetic phantom of qta.py, maximising PTV coverage benefit minus
  organ-at-risk dose, with pairwise terms for redundant (overlapping) beams.

    min_x  sum_i h_i x_i + sum_{i<j} J_ij x_i x_j + P (sum_i x_i - k)^2 ,  x in {0,1}^m
    h_i = (OAR dose / PTV dose) of beam i   (lower is better),   J_ij = lambda * overlap(i, j)

All QAOA simulation is exact statevector (diagonal cost, X-mixer) in NumPy; classical optimiser = COBYLA from
multiple random restarts.  Baselines: exhaustive search (ground truth), greedy, simulated annealing, random.
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
from scipy.optimize import minimize

from common import FIGURES, bootstrap_ci, paired_wilcoxon, save_json

from qta import build_phantom


def make_instance(m: int, k: int, seed: int, lam: float = 1.5):
    """QUBO matrix from the phantom: m equally spaced candidate beams (one beamlet row each)."""
    rng = np.random.default_rng(seed)
    D, sizes, beam_of, n_bl = build_phantom(m, n_beamlets=12, seed=seed)
    n_ptv, n_oar = sizes[0], sizes[1]
    ptv = np.array([D[:n_ptv, beam_of == b].sum() for b in range(m)])
    oar = np.array([D[n_ptv:n_ptv + n_oar, beam_of == b].sum() for b in range(m)])
    h = oar / ptv.clip(1e-9)
    h = (h - h.mean()) / h.std()
    ang = np.arange(m) * 2 * np.pi / m
    ov = np.cos(ang[:, None] - ang[None]) ** 2  # beams at similar / opposite angles overlap
    np.fill_diagonal(ov, 0)
    J = lam * ov * (1 + 0.8 * rng.standard_normal((m, m)))
    J = (J + J.T) / 2
    P = 4.0 * (np.abs(h).max() + J.max() * k)
    Q = np.zeros((m, m))
    Q += np.diag(h) + np.triu(J, 1)
    # penalty P (sum x - k)^2 = P (sum x_i + 2 sum_{i<j} x_i x_j - 2k sum x_i + k^2) using x_i^2 = x_i
    Q += np.diag(P * (1 - 2 * k) * np.ones(m)) + P * 2 * np.triu(np.ones((m, m)), 1)
    const = P * k * k
    return Q, const, k


def all_costs(Q, const):
    m = len(Q)
    bits = ((np.arange(2**m)[:, None] >> np.arange(m)[::-1]) & 1).astype(float)
    return np.einsum("bi,ij,bj->b", bits, Q, bits) + const, bits


def qaoa_state(costs, gammas, betas, m):
    dim = 2**m
    psi = np.full(dim, 1 / np.sqrt(dim), dtype=complex)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * costs)
        psi = psi.reshape([2] * m)
        c, s = np.cos(b), -1j * np.sin(b)
        for q in range(m):
            a0, a1 = np.take(psi, 0, axis=q), np.take(psi, 1, axis=q)
            psi = np.stack([c * a0 + s * a1, s * a0 + c * a1], axis=q)
        psi = psi.reshape(dim)
    return psi


def qaoa_state_xy(costs, gammas, betas, m, k, feas):
    """Quantum-alternating-operator ansatz (Hadfield et al. 2019): Dicke start + ring-XY mixer (preserves Hamming weight).
    Only the feasible subspace is populated, so no penalty is needed."""
    dim = 2**m
    psi = np.where(feas, 1.0, 0.0).astype(complex)
    psi /= np.linalg.norm(psi)
    bonds = [(i, (i + 1) % m) for i in range(0, m, 2)] + [(i, (i + 1) % m) for i in range(1, m, 2)]
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * np.where(feas, costs, 0.0))
        t = psi.reshape([2] * m)
        c, s = np.cos(b), -1j * np.sin(b)
        for (i, j) in bonds:
            t = np.moveaxis(t, (i, j), (0, 1)).copy()
            a01, a10 = t[0, 1].copy(), t[1, 0].copy()
            t[0, 1] = c * a01 + s * a10
            t[1, 0] = s * a01 + c * a10
            t = np.moveaxis(t, (0, 1), (i, j))
        psi = t.reshape(dim)
    return psi


def run_qaoa(costs, m, p, restarts, rng, mixer="x", k=None, feas=None):
    lo, hi = (costs[feas].min(), costs[feas].max()) if mixer == "xy" else (costs.min(), costs.max())
    cn = (costs - lo) / (hi - lo)  # normalise so angle scales are comparable
    state = (lambda x: qaoa_state_xy(cn, x[:p], x[p:], m, k, feas)) if mixer == "xy" else (lambda x: qaoa_state(cn, x[:p], x[p:], m))
    def f(x):
        psi = state(x)
        return float(np.real(np.sum(np.abs(psi) ** 2 * cn)))
    best = None
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, 2, p), rng.uniform(0, np.pi / 2, p)])
        r = minimize(f, x0, method="COBYLA", options=dict(maxiter=150))
        if best is None or r.fun < best.fun:
            best = r
    prob = np.abs(state(best.x)) ** 2
    return prob, best.nfev * restarts


def sa_qubo(Q, const, k, n_iter, rng):
    m = len(Q)
    x = np.zeros(m); x[rng.choice(m, k, replace=False)] = 1
    f = lambda x: x @ Q @ x + const
    e = f(x); best = e
    for t in range(1, n_iter + 1):
        T = 1.0 * (1 - np.log(t) / np.log(n_iter)) + 1e-9
        i, j = rng.choice(np.flatnonzero(x == 1)), rng.choice(np.flatnonzero(x == 0))
        y = x.copy(); y[i], y[j] = 0, 1
        ey = f(y)
        if ey <= e or rng.random() < np.exp(-(ey - e) / T):
            x, e = y, ey
            best = min(best, e)
    return best


def greedy(Q, const, k):
    m = len(Q); x = np.zeros(m)
    for _ in range(k):
        cand = [(((x + np.eye(m)[i]) @ Q @ (x + np.eye(m)[i])), i) for i in range(m) if x[i] == 0]
        x[min(cand)[1]] = 1
    return x @ Q @ x + const


def main(n_inst, m, k, depths, restarts, quick):
    out = {"config": dict(n_instances=n_inst, m=m, k=k, depths=depths, restarts=restarts), "instances": []}
    t0 = time.time()
    rows = []
    for seed in range(n_inst):
        Q, const, k_ = make_instance(m, k, seed)
        costs, bits = all_costs(Q, const)
        feas = bits.sum(1) == k
        e_opt = costs[feas].min()
        e_worst_feas = costs[feas].max()
        norm = lambda e: float((e_worst_feas - e) / (e_worst_feas - e_opt))  # 1 = optimal, 0 = worst feasible
        rng = np.random.default_rng(seed)
        row = dict(seed=seed, e_opt=float(e_opt))
        for mixer, tag in (("x", "QAOA"), ("xy", "QAOA-XY")):
          for p in depths:
            prob, nfev = run_qaoa(costs, m, p, restarts, rng, mixer=mixer, k=k, feas=feas)
            pf = prob[feas].sum()
            exp_e = float(np.sum(prob[feas] * costs[feas]) / pf)  # expectation post-selected on feasible bitstrings
            row[f"{tag}_p{p}"] = dict(
                ar=norm(exp_e), p_opt=float(prob[np.isclose(costs, e_opt) & feas].sum()), p_feas=float(prob[feas].sum()),
                best_of_100_shots=norm(float(np.min(costs[rng.choice(len(costs), 100, p=prob / prob.sum())]))), evals=nfev)
        row["SA"] = dict(ar=norm(sa_qubo(Q, const, k, 2000, rng)))
        row["greedy"] = dict(ar=norm(greedy(Q, const, k)))
        rnd = costs[feas]
        row["random_expected"] = dict(ar=norm(float(rnd.mean())), p_opt=float(np.mean(np.isclose(rnd, e_opt))))
        fe = np.flatnonzero(feas)
        row["random_best100"] = dict(ar=float(np.mean([norm(costs[rng.choice(fe, 100)].min()) for _ in range(300)])))  # best of 100 uniform feasible draws
        row["uniform_superposition"] = dict(p_opt=float(np.isclose(costs, e_opt)[feas].sum() / 2**m))
        rows.append(row)
        print(seed, {p: round(row[f"QAOA_p{p}"]["ar"], 3) for p in depths}, "SA", round(row["SA"]["ar"], 3), "greedy", round(row["greedy"]["ar"], 3), f"[{time.time()-t0:.0f}s]", flush=True)
    out["instances"] = rows
    summ = {}
    for key in [f"{t}_p{p}" for t in ("QAOA", "QAOA-XY") for p in depths] + ["SA", "greedy", "random_expected", "random_best100"]:
        a = np.array([r[key]["ar"] for r in rows])
        summ[key] = dict(ar_mean=float(a.mean()), ar_ci=bootstrap_ci(a))
        if key.startswith("QAOA"):
            for f in ("p_opt", "p_feas", "best_of_100_shots"):
                v = np.array([r[key][f] for r in rows]); summ[key][f] = float(v.mean())
    summ["uniform_p_opt"] = float(np.mean([r["uniform_superposition"]["p_opt"] for r in rows]))
    for t in ("QAOA", "QAOA-XY"):
        pmax = f"{t}_p{depths[-1]}"
        summ[f"wilcoxon_p_{t}_vs_greedy"] = paired_wilcoxon([r[pmax]["ar"] for r in rows], [r["greedy"]["ar"] for r in rows])[1]
        summ[f"wilcoxon_p_{t}_vs_SA"] = paired_wilcoxon([r[pmax]["ar"] for r in rows], [r["SA"]["ar"] for r in rows])[1]
    out["summary"] = summ
    save_json(out, "qaoa_results.json")
    print(summ)
    plot(out, depths)


def plot(out, depths):
    import matplotlib.pyplot as plt

    s = out["summary"]
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    for t, c in (("QAOA", "C3"), ("QAOA-XY", "C4")):
        ax.plot(depths, [s[f"{t}_p{p}"]["ar_mean"] for p in depths], "o-", color=c, label=f"{t} (mean quality)")
        ax.plot(depths, [s[f"{t}_p{p}"]["best_of_100_shots"] for p in depths], "s--", color=c, alpha=0.6, label=f"{t} (best of 100 shots)")
    for k, c, ls in (("SA", "C0", "--"), ("greedy", "C2", "-."), ("random_best100", "C1", ":"), ("random_expected", "gray", ":")):
        ax.axhline(s[k]["ar_mean"], color=c, ls=ls, label=k.replace("_", " "))
    ax.set_xlabel("QAOA depth p"); ax.set_xticks(depths); ax.set_ylabel("normalised solution quality (1 = optimal)"); ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout(); fig.savefig(FIGURES / "qaoa_depth.pdf", bbox_inches="tight"); fig.savefig(FIGURES / "qaoa_depth.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-instances", type=int, default=30)
    ap.add_argument("--m", type=int, default=12)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.n_instances, a.m, a.k, a.depths, a.restarts, a.quick)
