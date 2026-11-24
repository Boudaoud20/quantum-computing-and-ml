"""VQE (UCCSD) for H2 and LiH vs Hartree-Fock, CCSD and exact (FCI) energies.

Algorithm sources
-----------------
* VQE: A. Peruzzo et al., Nat. Commun. 5, 4213 (2014), doi:10.1038/ncomms5213.
* Review of quantum computational chemistry: S. McArdle et al., Rev. Mod. Phys. 92, 015003 (2020)
  (the article's ref. [mcardle2020]).
* UCCSD ansatz: A. Peruzzo 2014; J. Romero et al., Quantum Sci. Technol. 4, 014008 (2018).
* Chemical accuracy: 1 kcal/mol = 1.594 mHa (this *corrects* the "1.6 kJ/mol" quoted in the article).
Reference energies: FCI = exact diagonalisation of the same qubit Hamiltonian; HF and CCSD from PySCF
(Sun et al., WIREs Comput. Mol. Sci. 8, e1340 (2018)).  Basis STO-3G.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pennylane as qml
from pennylane import qchem
from pennylane import numpy as pnp
from scipy.optimize import minimize

from common import FIGURES, save_json

BOHR = 0.529177210903
CHEM_ACC_MHA = 1.5936  # 1 kcal/mol in milli-Hartree


def system(name, r):
    if name == "H2":
        sym, co = ["H", "H"], np.array([0, 0, 0, 0, 0, r]) / BOHR
        kw = dict()
        ne = 2
    else:  # LiH, 2 active electrons in 3 active orbitals -> 6 qubits
        sym, co = ["Li", "H"], np.array([0, 0, 0, 0, 0, r]) / BOHR
        kw = dict(active_electrons=2, active_orbitals=3)
        ne = 2
    H, nq = qchem.molecular_hamiltonian(sym, co, basis="sto-3g", **kw)
    return H, nq, ne, sym, co


def pyscf_refs(name, r):
    from pyscf import cc, gto, scf

    atom = f"H 0 0 0; H 0 0 {r}" if name == "H2" else f"Li 0 0 0; H 0 0 {r}"
    mol = gto.M(atom=atom, basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    out = {"HF_full": float(mf.e_tot)}
    if name == "H2":
        out["CCSD"] = float(cc.CCSD(mf).run().e_tot)
    return out


def run_vqe(H, nq, ne, device="default.qubit", shots=None, noise=0.0, maxiter=200, seed=0):
    sing, doub = qchem.excitations(ne, nq)
    s_wires, d_wires = qchem.excitations_to_wires(sing, doub)
    hf = qchem.hf_state(ne, nq)
    dev = qml.device("default.mixed" if noise > 0 else device, wires=nq, **({"shots": shots} if shots else {}))
    diff = "parameter-shift" if (shots or noise > 0) else "backprop"

    @qml.qnode(dev, diff_method=diff, interface="autograd")
    def energy(p):
        qml.UCCSD(p, wires=range(nq), s_wires=s_wires, d_wires=d_wires, init_state=hf)
        if noise > 0:
            for w in range(nq):
                qml.DepolarizingChannel(noise, wires=w)
        return qml.expval(H)

    npar = len(sing) + len(doub)
    rng = np.random.default_rng(seed)
    x0 = pnp.array(rng.normal(0, 0.01, npar), requires_grad=True)
    f = lambda x: float(energy(pnp.array(x, requires_grad=False)))
    g = lambda x: np.array(qml.grad(energy)(pnp.array(x, requires_grad=True)), dtype=float)
    if shots or noise > 0:
        res = minimize(f, x0, method="COBYLA", options=dict(maxiter=maxiter))
    else:
        res = minimize(f, x0, jac=g, method="L-BFGS-B", options=dict(maxiter=maxiter))
    # true (noiseless, infinite-shot) energy of the parameters found -- what the state is really worth
    exact = qml.device("default.qubit", wires=nq)

    @qml.qnode(exact)
    def e_exact(p):
        qml.UCCSD(p, wires=range(nq), s_wires=s_wires, d_wires=d_wires, init_state=hf)
        return qml.expval(H)

    return float(res.fun), int(res.nfev), npar, float(e_exact(pnp.array(res.x, requires_grad=False)))


def main(quick):
    out = {"chem_acc_mHa": CHEM_ACC_MHA, "curves": {}, "noise": {}}
    t0 = time.time()
    plan = {"H2": [0.5, 0.6, 0.74, 0.9, 1.2, 1.6, 2.0, 2.5], "LiH": [1.0, 1.3, 1.6, 2.0, 2.5, 3.0]}
    if quick:
        plan = {"H2": [0.74], "LiH": [1.6]}
    for name, rs in plan.items():
        rows = []
        for r in rs:
            H, nq, ne, *_ = system(name, r)
            Hm = qml.matrix(H, wire_order=range(nq))
            e_fci = float(np.linalg.eigvalsh(Hm).min())
            e_vqe, nfev, npar, _ = run_vqe(H, nq, ne)
            hf_state = qchem.hf_state(ne, nq)
            idx = int("".join(map(str, hf_state)), 2)
            e_hf = float(np.real(Hm[idx, idx]))  # HF energy within the same (active-space) Hamiltonian
            row = dict(r=r, n_qubits=nq, n_params=npar, E_FCI=e_fci, E_HF=e_hf, E_VQE=e_vqe, nfev=nfev,
                       err_VQE_mHa=1e3 * (e_vqe - e_fci), err_HF_mHa=1e3 * (e_hf - e_fci))
            if name == "H2":
                ref = pyscf_refs(name, r)
                row["E_CCSD"] = ref["CCSD"]; row["err_CCSD_mHa"] = 1e3 * (ref["CCSD"] - e_fci)
            rows.append(row)
            print(name, r, {k: round(v, 5) for k, v in row.items() if isinstance(v, float)}, f"[{time.time()-t0:.0f}s]", flush=True)
        out["curves"][name] = rows

    # --- hardware-noise study at the H2 equilibrium geometry ---
    H, nq, ne, *_ = system("H2", 0.74)
    e_fci = float(np.linalg.eigvalsh(qml.matrix(H, wire_order=range(nq))).min())
    shots_list = [1000, 10000, 100000] if not quick else [1000]
    noise_list = [0.0, 0.001, 0.005, 0.01, 0.02] if not quick else [0.01]
    out["noise"]["shots"] = {}
    for S in shots_list:
        runs = [run_vqe(H, nq, ne, shots=S, maxiter=100, seed=s) for s in range(5 if not quick else 2)]
        errs = [1e3 * (r[3] - e_fci) for r in runs]  # exact energy of the optimised state
        est = [1e3 * (r[0] - e_fci) for r in runs]  # what the noisy estimator reported
        out["noise"]["shots"][S] = dict(mean_err_mHa=float(np.mean(errs)), std=float(np.std(errs)), errs=errs, reported_err_mHa=float(np.mean(est)))
        print("shots", S, out["noise"]["shots"][S]["mean_err_mHa"], flush=True)
    out["noise"]["depolarizing"] = {}
    for p in noise_list:
        r = run_vqe(H, nq, ne, noise=p, maxiter=100)
        e = dict(measured_err_mHa=1e3 * (r[0] - e_fci), true_state_err_mHa=1e3 * (r[3] - e_fci))
        out["noise"]["depolarizing"][p] = e
        print("depol", p, e, flush=True)
    save_json(out, "vqe_results.json")
    plot(out)


def plot(out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, name in zip(axes, out["curves"]):
        rows = out["curves"][name]
        r = [x["r"] for x in rows]
        ax.semilogy(r, [max(abs(x["err_HF_mHa"]), 1e-6) for x in rows], "s--", label="HF", color="C0")
        if name == "H2":
            ax.semilogy(r, [max(abs(x["err_CCSD_mHa"]), 1e-6) for x in rows], "^--", label="CCSD", color="C2")
        ax.semilogy(r, [max(abs(x["err_VQE_mHa"]), 1e-6) for x in rows], "o-", label="VQE-UCCSD", color="C3")
        ax.axhline(out["chem_acc_mHa"], color="k", ls=":", label="chemical accuracy")
        ax.set_xlabel("bond length (Å)"); ax.set_title(name); ax.set_ylabel("|E − E_FCI| (mHa)")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "vqe_curves.pdf"); fig.savefig(FIGURES / "vqe_curves.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
