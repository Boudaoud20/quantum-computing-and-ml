"""Quantum-kernel SVM (QSVM) vs classical SVMs on Breast Cancer Wisconsin (Diagnostic).

Algorithm sources
-----------------
* Quantum kernel SVM:  V. Havlicek et al., Nature 567, 209-212 (2019), doi:10.1038/s41586-019-0980-2
  (ZZ-type "IQP" feature map);  M. Schuld & N. Killoran, PRL 122, 040504 (2019);
  P. Rebentrost, M. Mohseni, S. Lloyd, PRL 113, 130503 (2014) for the original QSVM idea.
* Kernel  K(x,x') = |<phi(x)|phi(x')>|^2.
* Geometric difference g(K_C || K_Q) and the data-dependence of advantage:
  H.-Y. Huang et al., Nat. Commun. 12, 2631 (2021), doi:10.1038/s41467-021-22539-9.
* Data: W. N. Street, W. H. Wolberg, O. L. Mangasarian (1993), as shipped in scikit-learn
  (``load_breast_cancer``) - real public clinical-cytology features, 569 samples, 30 features.

The kernel is computed by exact statevector simulation (noiseless) implemented directly in
NumPy; tests/test_kernel.py checks it against PennyLane circuits.  Finite-shot sampling noise is
emulated by drawing each kernel entry from Binomial(S, K)/S.
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
from scipy.linalg import hadamard, sqrtm
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from common import FIGURES, bootstrap_ci, paired_wilcoxon, save_json, seed_everything

_H_CACHE: dict[int, np.ndarray] = {}


def _hadamard(n: int) -> np.ndarray:
    if n not in _H_CACHE:
        _H_CACHE[n] = hadamard(2**n) / np.sqrt(2**n)
    return _H_CACHE[n]


def zz_feature_states(X: np.ndarray, reps: int = 2) -> np.ndarray:
    """|phi(x)> = (U_phi H^n)^reps |0^n>, with U_phi = exp(i sum_i x_i Z_i + i sum_{i<j} (pi-x_i)(pi-x_j) Z_i Z_j)."""
    N, n = X.shape
    dim = 2**n
    bits = ((np.arange(dim)[:, None] >> (n - 1 - np.arange(n))) & 1)
    Z = 1.0 - 2.0 * bits  # (dim, n), qubit 0 = most significant bit
    a = np.pi - X
    phase = X @ Z.T + 0.5 * ((a @ Z.T) ** 2 - (a**2).sum(1, keepdims=True))
    D = np.exp(1j * phase)
    H = _hadamard(n)
    psi = np.zeros((N, dim), dtype=complex)
    psi[:, 0] = 1.0
    for _ in range(reps):
        psi = (psi @ H.T) * D  # H^n then diagonal phase
    return psi


def quantum_kernel(XA: np.ndarray, XB: np.ndarray | None = None, reps: int = 2) -> np.ndarray:
    A = zz_feature_states(XA, reps)
    B = A if XB is None else zz_feature_states(XB, reps)
    return np.abs(A.conj() @ B.T) ** 2


def shot_noise(K: np.ndarray, shots: int, rng, symmetric: bool) -> np.ndarray:
    """Replace each entry by a Binomial(shots, K)/shots estimate (diagonal stays 1 when symmetric)."""
    Kn = rng.binomial(shots, np.clip(K, 0, 1)) / shots
    if symmetric:
        Kn = np.triu(Kn, 1)
        Kn = Kn + Kn.T + np.eye(len(Kn))
    return Kn


def make_psd(K: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh((K + K.T) / 2)
    return (V * np.clip(w, 0, None)) @ V.T


def geometric_difference(Kc: np.ndarray, Kq: np.ndarray, lam: float = 1e-3) -> float:
    """g(K_C||K_Q) = sqrt(|| sqrt(K_Q) (K_C + lam I)^-1 sqrt(K_Q) ||_inf) with trace-normalised kernels (Huang 2021)."""
    n = len(Kc)
    Kc = Kc * n / np.trace(Kc)
    Kq = Kq * n / np.trace(Kq)
    sq = np.real(sqrtm(Kq))
    M = sq @ np.linalg.inv(Kc + lam * np.eye(n)) @ sq
    return float(np.sqrt(np.linalg.norm(M, 2)))


# ----------------------------------------------------------------------------
# Model selection helpers (inner CV on the training fold only)
# ----------------------------------------------------------------------------
def _cv_score(K, y, C, seed):
    k = int(min(3, np.bincount(y).min()))
    if k < 2:
        return 0.0
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    sc = []
    for tr, va in skf.split(np.zeros(len(y)), y):
        m = SVC(C=C, kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr])
        sc.append(accuracy_score(y[va], m.predict(K[np.ix_(va, tr)])))
    return float(np.mean(sc))


def fit_precomputed(Ktr_by_g, Kte_by_g, y, Cs, seed):
    """Choose (kernel-variant, C) by inner CV on the training Gram, return decision values on the test set."""
    best = (-1, None, None)
    for g, Ktr in Ktr_by_g.items():
        for C in Cs:
            s = _cv_score(Ktr, y, C, seed)
            if s > best[0] + 1e-12:
                best = (s, g, C)
    _, g, C = best
    m = SVC(C=C, kernel="precomputed").fit(Ktr_by_g[g], y)
    return m.decision_function(Kte_by_g[g]), (g, C)


def fit_vector_svm(Xtr, y, Xte, kernel, seed):
    k = int(min(3, np.bincount(y).min()))
    gam = np.array([1e-2, 3e-2, 1e-1, 3e-1, 1.0]) / Xtr.shape[1]
    grid = [dict(C=C, gamma=g) for C in 10.0 ** np.arange(-2, 4) for g in gam] if kernel == "rbf" else [dict(C=C) for C in 10.0 ** np.arange(-2, 4)]
    best, bp = -1, None
    skf = StratifiedKFold(max(k, 2), shuffle=True, random_state=seed)
    for p in grid:
        sc = []
        for tr, va in skf.split(Xtr, y):
            m = SVC(kernel=kernel, **p).fit(Xtr[tr], y[tr])
            sc.append(accuracy_score(y[va], m.predict(Xtr[va])))
        if np.mean(sc) > best + 1e-12:
            best, bp = np.mean(sc), p
    m = SVC(kernel=kernel, **bp).fit(Xtr, y)
    return m.decision_function(Xte), bp


# ----------------------------------------------------------------------------
def one_split(Xall, yall, n_q, n_train, seed, scales, Cs, shots_list):
    Xtr_pool, Xte, ytr_pool, yte = train_test_split(Xall, yall, test_size=0.3, stratify=yall, random_state=seed)
    if n_train < len(Xtr_pool):
        Xtr, _, ytr, _ = train_test_split(Xtr_pool, ytr_pool, train_size=n_train, stratify=ytr_pool, random_state=seed + 1)
    else:
        Xtr, ytr = Xtr_pool, ytr_pool
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_components=n_q, random_state=seed).fit(sc.transform(Xtr))
    Ztr, Zte = pca.transform(sc.transform(Xtr)), pca.transform(sc.transform(Xte))
    mm = MinMaxScaler((0, 1)).fit(Ztr)
    Ztr01, Zte01 = mm.transform(Ztr), mm.transform(Zte)  # in [0,1]; scale factor s maps to [0, s*pi]

    out = {}
    # classical baselines on the same n_q-dimensional PCA features (same information budget)
    for kern in ("rbf", "linear"):
        d, p = fit_vector_svm(Ztr, ytr, Zte, kern, seed)
        out[f"SVM-{kern}"] = (roc_auc_score(yte, d), accuracy_score(yte, d > 0))
    # also the full 30-feature RBF SVM as a "no compression" reference
    d, p = fit_vector_svm(sc.transform(Xtr), ytr, sc.transform(Xte), "rbf", seed)
    out["SVM-rbf-30feat"] = (roc_auc_score(yte, d), accuracy_score(yte, d > 0))

    Ktr, Kte, Kfull = {}, {}, {}
    for s in scales:
        Ktr[s] = quantum_kernel(Ztr01 * s * np.pi)
        Kte[s] = quantum_kernel(Zte01 * s * np.pi, Ztr01 * s * np.pi)
    d, (s_best, C) = fit_precomputed(Ktr, Kte, ytr, Cs, seed)
    out["QSVM-exact"] = (roc_auc_score(yte, d), accuracy_score(yte, d > 0))
    out["_scale"] = s_best

    rng = np.random.default_rng(seed)
    for S in shots_list:
        Ktr_n = {s: make_psd(shot_noise(Ktr[s], S, rng, True)) for s in scales}
        Kte_n = {s: shot_noise(Kte[s], S, rng, False) for s in scales}
        d, _ = fit_precomputed(Ktr_n, Kte_n, ytr, Cs, seed)
        out[f"QSVM-{S}shots"] = (roc_auc_score(yte, d), accuracy_score(yte, d > 0))

    # geometric difference between the best classical RBF kernel and the quantum kernel (training Gram)
    gam = 0.3 / n_q
    Kc = np.exp(-gam * ((Ztr[:, None] - Ztr[None]) ** 2).sum(-1))
    out["_g"] = geometric_difference(Kc, Ktr[s_best]) if len(ytr) <= 200 else np.nan
    return out


def main(n_repeats: int, quick: bool):
    seed_everything(0)
    data = load_breast_cancer()
    X, y = data.data, data.target
    sizes = [16, 32, 64, 128, 398] if not quick else [32]
    qubits = [4, 6, 8] if not quick else [4]
    scales = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    Cs = list(10.0 ** np.arange(-1, 4))
    shots_list = [100, 1000, 10000]
    res = {"config": dict(n_repeats=n_repeats, sizes=sizes, qubits=qubits, scales=scales, shots=shots_list, reps=2), "runs": {}}
    t0 = time.time()
    for nq, n in itertools.product(qubits, sizes):
        runs = [one_split(X, y, nq, n, seed, scales, Cs, shots_list) for seed in range(n_repeats)]
        keys = [k for k in runs[0] if not k.startswith("_")]
        cell = {}
        for k in keys:
            auc = np.array([r[k][0] for r in runs]); acc = np.array([r[k][1] for r in runs])
            cell[k] = dict(auc_mean=float(auc.mean()), auc_ci=bootstrap_ci(auc), acc_mean=float(acc.mean()), acc_ci=bootstrap_ci(acc), auc=auc, acc=acc)
        for base in ("SVM-rbf", "SVM-linear"):
            stat, p = paired_wilcoxon(cell["QSVM-exact"]["auc"], cell[base]["auc"])
            cell[f"QSVM_vs_{base}"] = dict(delta_auc=float((cell["QSVM-exact"]["auc"] - cell[base]["auc"]).mean()), wilcoxon_p=p,
                                           qsvm_wins=float(np.mean(cell["QSVM-exact"]["auc"] > cell[base]["auc"])))
        cell["geometric_difference_mean"] = float(np.nanmean([r["_g"] for r in runs]))
        cell["chosen_scale_counts"] = {str(s): int(sum(r["_scale"] == s for r in runs)) for s in scales}
        res["runs"][f"q{nq}_n{n}"] = cell
        print(f"q={nq} n={n}: QSVM {cell['QSVM-exact']['auc_mean']:.3f} | RBF {cell['SVM-rbf']['auc_mean']:.3f} | "
              f"lin {cell['SVM-linear']['auc_mean']:.3f} | g={cell['geometric_difference_mean']:.2f}  [{time.time()-t0:.0f}s]", flush=True)
    save_json(res, "qsvm_results.json")
    plot(res)


def plot(res):
    import matplotlib.pyplot as plt

    qs = sorted({int(k.split("_")[0][1:]) for k in res["runs"]})
    fig, axes = plt.subplots(1, len(qs), figsize=(4 * len(qs), 3.6), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        ns = sorted({int(k.split("_n")[1]) for k in res["runs"] if k.startswith(f"q{q}_")})
        for lab, c in (("QSVM-exact", "C3"), ("SVM-rbf", "C0"), ("SVM-linear", "C2")):
            m = [res["runs"][f"q{q}_n{n}"][lab]["auc_mean"] for n in ns]
            ci = np.array([res["runs"][f"q{q}_n{n}"][lab]["auc_ci"] for n in ns])
            ax.plot(ns, m, "o-", color=c, label=lab); ax.fill_between(ns, ci[:, 0], ci[:, 1], color=c, alpha=0.15)
        ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.minorticks_off(); ax.set_xlabel("training samples"); ax.set_title(f"{q} qubits / PCA components")
    np.atleast_1d(axes)[0].set_ylabel("test ROC-AUC"); np.atleast_1d(axes)[0].legend()
    fig.tight_layout(); fig.savefig(FIGURES / "qsvm_learning_curves.pdf"); fig.savefig(FIGURES / "qsvm_learning_curves.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-repeats", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.n_repeats, a.quick)
