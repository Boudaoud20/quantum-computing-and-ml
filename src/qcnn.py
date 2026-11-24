"""Hybrid quantum-convolutional-style network (amplitude embedding) vs classical CNN/MLP.

Algorithm sources
-----------------
* QCNN architecture (convolution + pooling layers on a qubit register):
  I. Cong, S. Choi, M. D. Lukin, Nat. Phys. 15, 1273-1278 (2019), doi:10.1038/s41567-019-0648-8.
* Amplitude embedding of image pixels + hybrid quantum/classical read-out as in
  N. Ajlouni et al., BMC Med. Imaging 23, 126 (2023) (the article's ref. [ajlouni2023]).
  NOTE: this is a *simplified re-implementation of the idea*, not a reproduction of their exact circuit.
* Parameter-shift-free training: exact statevector simulation in PyTorch (autograd), noiseless.
* Trainability caveat (barren plateaus): J. R. McClean et al., Nat. Commun. 9, 4812 (2018);
  QCNNs avoid them: Pesah et al., Phys. Rev. X 11, 041011 (2021).

Circuit (6 qubits, real amplitudes -> only RY + CNOT gates so the state stays real):
  amplitude-embed 64 pixels -> [conv: RY layer, CNOT chain, RY layer] -> pool (controlled-RY, q_{2k+1}->q_{2k})
  -> keep qubits 0,2,4 -> [conv] -> measure <Z> on the 3 kept qubits -> classical linear read-out (3 weights + bias).

DATA
----
Default benchmark is sklearn ``load_digits`` (8x8 grey-scale, public, bundled offline) because the
MedMNIST hosts are not reachable from the sandbox in which these results were produced.  It is NOT a
medical dataset.  ``--dataset breastmnist`` loads data/breastmnist.npz (download it from
https://medmnist.com) and downsamples to 8x8; use that to reproduce a medical-imaging version.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from common import FIGURES, ROOT, bootstrap_ci, paired_wilcoxon, save_json, seed_everything

torch.set_num_threads(1)
NQ = 6


# ---------------------------------------------------------------- statevector helpers (real, batched)
def _ry(state, q, theta, n):
    """Apply RY(theta) to qubit q. state: (B, 2,...,2)."""
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    st = torch.movedim(state, q + 1, 1)
    a, b = st[:, 0], st[:, 1]
    out = torch.stack([c * a - s * b, s * a + c * b], 1)
    return torch.movedim(out, 1, q + 1)


def _cnot(state, c, t):
    st = torch.movedim(state, (c + 1, t + 1), (1, 2))
    out = torch.stack([st[:, 0], torch.stack([st[:, 1, 1], st[:, 1, 0]], 1)], 1)
    return torch.movedim(out, (1, 2), (c + 1, t + 1))


def _cry(state, c, t, theta):
    st = torch.movedim(state, (c + 1, t + 1), (1, 2))
    cs, sn = torch.cos(theta / 2), torch.sin(theta / 2)
    a, b = st[:, 1, 0], st[:, 1, 1]
    ctrl1 = torch.stack([cs * a - sn * b, sn * a + cs * b], 1)
    out = torch.stack([st[:, 0], ctrl1], 1)
    return torch.movedim(out, (1, 2), (c + 1, t + 1))


def _expz(state, q):
    st = torch.movedim(state, q + 1, 1)
    return (st[:, 0] ** 2).flatten(1).sum(1) - (st[:, 1] ** 2).flatten(1).sum(1)


class HybridQCNN(nn.Module):
    def __init__(self, seed_scale=0.5):
        super().__init__()
        self.conv1 = nn.Parameter(torch.randn(2, NQ) * seed_scale)
        self.pool = nn.Parameter(torch.randn(3) * seed_scale)
        self.conv2 = nn.Parameter(torch.randn(2, 3) * seed_scale)
        self.readout = nn.Linear(3, 1)

    def conv(self, st, active, p):
        for i, q in enumerate(active):
            st = _ry(st, q, p[0, i], NQ)
        for i in range(len(active) - 1):
            st = _cnot(st, active[i], active[i + 1])
        for i, q in enumerate(active):
            st = _ry(st, q, p[1, i], NQ)
        return st

    def forward(self, x):  # x: (B, 64) non-negative pixel intensities
        amp = x / (x.norm(dim=1, keepdim=True) + 1e-9)  # amplitude embedding
        st = amp.reshape(-1, *([2] * NQ))
        st = self.conv(st, list(range(NQ)), self.conv1)
        for k in range(3):
            st = _cry(st, 2 * k + 1, 2 * k, self.pool[k])
        keep = [0, 2, 4]
        st = self.conv(st, keep, self.conv2)
        z = torch.stack([_expz(st, q) for q in keep], 1)
        return self.readout(z).squeeze(1)


class SmallCNN(nn.Module):
    def __init__(self, ch=2):
        super().__init__()
        self.c = nn.Conv2d(1, ch, 3, padding=1)
        self.fc = nn.Linear(ch * 16, 1)

    def forward(self, x):
        h = F.max_pool2d(F.relu(self.c(x.reshape(-1, 1, 8, 8))), 2)
        return self.fc(h.flatten(1)).squeeze(1)


class MLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- data
def load_data(dataset: str, pair=(3, 5)):
    if dataset == "digits":
        d = load_digits()
        m = np.isin(d.target, pair)
        X, y = d.data[m] / 16.0, (d.target[m] == pair[1]).astype(np.float32)
        return X.astype(np.float32), y
    if dataset == "breastmnist":
        from skimage.transform import resize

        z = np.load(ROOT / "data" / "breastmnist.npz")
        X = np.concatenate([z["train_images"], z["val_images"], z["test_images"]]) / 255.0
        y = np.concatenate([z["train_labels"], z["val_labels"], z["test_labels"]]).ravel().astype(np.float32)
        X = np.stack([resize(im, (8, 8), anti_aliasing=True) for im in X]).reshape(len(X), -1)
        return X.astype(np.float32), y
    raise ValueError(dataset)


def train_eval(model, Xtr, ytr, Xte, yte, epochs, lr, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, ytr, Xte = map(torch.as_tensor, (Xtr, ytr, Xte))
    for _ in range(epochs):  # full-batch Adam (training sets are tiny)
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(Xtr), ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        s = model(Xte).numpy()
    from sklearn.metrics import accuracy_score, roc_auc_score

    return roc_auc_score(yte, s), accuracy_score(yte, s > 0)


def main(dataset, n_repeats, sizes, epochs, quick):
    seed_everything(0)
    X, y = load_data(dataset)
    models = {
        "HybridQCNN": lambda: HybridQCNN(),
        "CNN(2ch)": lambda: SmallCNN(2),
        "CNN(8ch)": lambda: SmallCNN(8),
        "MLP(h=2)": lambda: MLP(2),
        "MLP(h=16)": lambda: MLP(16),
    }
    counts = {k: n_params(f()) for k, f in models.items()}
    res = {"config": dict(dataset=dataset, n_repeats=n_repeats, sizes=sizes, epochs=epochs, n_params=counts, n_total=len(X)), "cells": {}}
    t0 = time.time()
    for n in sizes:
        per = {k: ([], []) for k in models}
        for seed in range(n_repeats):
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
            if n < len(Xtr):
                Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=n, stratify=ytr, random_state=seed)
            for k, f in models.items():
                torch.manual_seed(seed)
                lr = 0.05 if k == "HybridQCNN" else 0.02
                a, c = train_eval(f(), Xtr, ytr, Xte, yte, epochs, lr, seed)
                per[k][0].append(a); per[k][1].append(c)
        cell = {}
        for k, (auc, acc) in per.items():
            auc, acc = np.array(auc), np.array(acc)
            cell[k] = dict(auc_mean=float(auc.mean()), auc_ci=bootstrap_ci(auc), acc_mean=float(acc.mean()), acc_ci=bootstrap_ci(acc), auc=auc, acc=acc)
        for k in models:
            if k != "HybridQCNN":
                _, p = paired_wilcoxon(cell["HybridQCNN"]["acc"], cell[k]["acc"])
                cell[f"Q_vs_{k}"] = dict(delta_acc=float((cell["HybridQCNN"]["acc"] - cell[k]["acc"]).mean()), wilcoxon_p=p)
        res["cells"][str(n)] = cell
        print(n, {k: round(cell[k]["acc_mean"], 3) for k in models}, f"[{time.time()-t0:.0f}s]", flush=True)
    save_json(res, f"qcnn_results_{dataset}.json")
    plot(res, dataset)


def plot(res, dataset):
    import matplotlib.pyplot as plt

    ns = sorted(int(k) for k in res["cells"])
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for k, c in zip(res["config"]["n_params"], ("C3", "C0", "C9", "C2", "C8")):
        m = [res["cells"][str(n)][k]["acc_mean"] for n in ns]
        ci = np.array([res["cells"][str(n)][k]["acc_ci"] for n in ns])
        ax.plot(ns, m, "o-", color=c, label=f"{k} ({res['config']['n_params'][k]} p)")
        ax.fill_between(ns, ci[:, 0], ci[:, 1], color=c, alpha=0.12)
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.minorticks_off(); ax.set_xlabel("training samples"); ax.set_ylabel("test accuracy"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / f"qcnn_{dataset}.pdf"); fig.savefig(FIGURES / f"qcnn_{dataset}.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="digits", choices=["digits", "breastmnist"])
    ap.add_argument("--n-repeats", type=int, default=10)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 50, 100, 200])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.dataset, a.n_repeats, a.sizes, a.epochs, a.quick)
