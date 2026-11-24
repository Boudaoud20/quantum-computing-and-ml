"""Generate LaTeX tables for the paper straight from results/*.json (no hand-copied numbers)."""
import json

from common import RESULTS, ROOT

OUT = ROOT / "paper" / "generated_tables.tex"


def L(name):
    return json.load(open(RESULTS / name))


def f(x, d=3):
    return "--" if x is None else f"{x:.{d}f}"


def ci(c, d=3):
    return f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def pfmt(p):
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


tabs = []

# ---------------- QTA
q = L("qta_results.json")
rows = []
for case, v in q["cases"].items():
    fe = v["final_energy"]
    sp = lambda t: "--" if v[t]["speedup"] is None else f"{100*v[t]['speedup']:+.0f}\\%"
    rows.append(f"{case.replace('_', ' ')} & {f(fe['SA_mean'],4)} & {f(fe['QTA_mean'],4)} & "
                f"{fe['qta_better_frac']*100:.0f}\\% & {pfmt(fe['wilcoxon_p'])} & {v['tol10']['reached_SA']*100:.0f}\\% / {v['tol10']['reached_QTA']*100:.0f}\\% & {sp('tol10')} & {sp('tol25')}\\\\")
tabs.append(("qta", "\\begin{tabular}{lcccccrr}\\toprule Case & SA final $E$ & QTA final $E$ & QTA better & Wilcoxon $p$ & reached 10\\% (SA / QTA) & speed-up (10\\%) & speed-up (25\\%)\\\\\\midrule\n"
             + "\n".join(rows) + "\n\\bottomrule\\end{tabular}"))

# ---------------- QSVM
s = L("qsvm_results.json")
rows = []
for key, c in s["runs"].items():
    nq, n = key[1:].split("_n")
    d = c["QSVM_vs_SVM-rbf"]
    rows.append(f"{nq} & {n} & {f(c['QSVM-exact']['auc_mean'])} & {f(c['SVM-rbf']['auc_mean'])} & {f(c['SVM-linear']['auc_mean'])} & "
                f"{d['delta_auc']:+.3f} & {pfmt(d['wilcoxon_p'])} & {100*d['qsvm_wins']:.0f}\\% & "
                f"{f(c['QSVM-1000shots']['auc_mean'])} & {'--' if c['geometric_difference_mean']!=c['geometric_difference_mean'] else f(c['geometric_difference_mean'],1)}\\\\")
tabs.append(("qsvm", "\\begin{tabular}{rrcccrrrcc}\\toprule $q$ & $n_{\\rm train}$ & QSVM & RBF-SVM & Lin-SVM & $\\Delta$AUC & $p$ & QSVM wins & QSVM (10$^3$ shots) & $g(K_C\\|K_Q)$\\\\\\midrule\n"
             + "\n".join(rows) + "\n\\bottomrule\\end{tabular}"))

# ---------------- QCNN
c = L("qcnn_results_digits.json")
names = list(c["config"]["n_params"])
hdr = " & ".join(f"{k} ({c['config']['n_params'][k]} p)" for k in names)
rows = []
for n, cell in c["cells"].items():
    rows.append(f"{n} & " + " & ".join(f"{cell[k]['acc_mean']:.3f}" for k in names) + "\\\\")
tabs.append(("qcnn", f"\\begin{{tabular}}{{r{'c'*len(names)}}}\\toprule $n_{{\\rm train}}$ & {hdr}\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}"))
rows = []
for n, cell in c["cells"].items():
    parts = []
    for k in names[1:]:
        d = cell[f"Q_vs_{k}"]
        parts.append(f"{d['delta_acc']:+.3f} ({pfmt(d['wilcoxon_p'])})")
    rows.append(f"{n} & " + " & ".join(parts) + "\\\\")
tabs.append(("qcnn_sig", f"\\begin{{tabular}}{{r{'c'*(len(names)-1)}}}\\toprule $n_{{\\rm train}}$ & " + " & ".join(names[1:]) + "\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}"))

# ---------------- VQE
v = L("vqe_results.json")
rows = []
for name, rs in v["curves"].items():
    for r in rs:
        rows.append(f"{name} & {r['r']:.2f} & {r['n_qubits']} & {r['n_params']} & {r['err_HF_mHa']:.2f} & "
                    f"{'--' if 'err_CCSD_mHa' not in r else f'{abs(r['err_CCSD_mHa']):.4f}'} & {abs(r['err_VQE_mHa']):.4f}\\\\")
tabs.append(("vqe", "\\begin{tabular}{lrrrrrr}\\toprule Molecule & $R$ (\\AA) & qubits & params & HF err (mHa) & CCSD err (mHa) & VQE err (mHa)\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}"))
rows = [f"{S} shots & {d['mean_err_mHa']:.2f} $\\pm$ {d['std']:.2f}\\\\" for S, d in v["noise"]["shots"].items()]
rows += [f"depolarising $p={p}$ & {d['measured_err_mHa']:.2f} (measured) / {d['true_state_err_mHa']:.3f} (state)\\\\" for p, d in v["noise"]["depolarizing"].items()]
tabs.append(("vqe_noise", "\\begin{tabular}{lc}\\toprule H$_2$ at 0.74~\\AA & error vs FCI (mHa)\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}"))

# ---------------- QAOA
try:
    a = L("qaoa_results.json")
    S = a["summary"]
    rows = []
    for key in [k for k in S if isinstance(S[k], dict) and "ar_mean" in S[k]]:
        d = S[key]
        extra = f"{d['p_feas']:.2f} & {d['p_opt']:.4f} & {d['best_of_100_shots']:.3f}" if "p_feas" in d else "-- & -- & --"
        rows.append(f"{key.replace('_', ' ')} & {d['ar_mean']:.3f} {ci(d['ar_ci'])} & {extra}\\\\")
    tabs.append(("qaoa", "\\begin{tabular}{lcccc}\\toprule Method & quality [95\\% CI] & feasible prob. & optimum prob. & best of 100 shots\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}"))
except FileNotFoundError:
    pass

with open(OUT, "w") as fh:
    for name, body in tabs:
        fh.write(f"\\newcommand{{\\tab{name.replace('_', '')}}}{{%\n{body}\n}}\n\n")
print("wrote", OUT, [n for n, _ in tabs])
