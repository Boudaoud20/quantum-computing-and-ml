# Quantum Computing and Medical-Physics Machine Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Authors

- Abderrahmane Boudaoud
- Ismail Abdelaziz Ahmed Bourahla

This repository re-implements five quantum-inspired or quantum algorithm families and compares them with tuned classical baselines under matched experimental protocols:

- **QTA**: quantum-inspired tunnel annealing versus simulated annealing
- **QSVM**: a quantum-kernel support vector machine versus linear and RBF-SVM baselines
- **Hybrid QCNN**: an amplitude-embedded quantum convolutional network versus CNN and MLP baselines
- **VQE**: UCCSD variational quantum eigensolver calculations for H2 and LiH
- **QAOA**: standard and XY-mixer QAOA for a small beam-selection QUBO

The work accompanies a study of claims made in the quantum computing and medical-physics literature. All quantum components are classically simulated; the results measure algorithmic competitiveness, not performance on quantum hardware.

## Key conclusions

- No gate-model quantum method outperformed a properly tuned classical baseline.
- QSVM performance deteriorates as the number of qubits increases and improves toward the RBF-SVM baseline as training data grows.
- A hybrid QCNN can appear advantageous when compared with an under-capacity classical model, but is competitive or slightly weaker than well-sized CNN and MLP baselines.
- UCCSD-VQE reproduces exact energies for the tested two-electron systems, where classical CCSD is also exact.
- Small-instance QAOA and the simplified QTA implementation do not establish a clear advantage over the supplied classical heuristics.

These are simulation results on small, mostly synthetic or public datasets. They do not claim that quantum advantage is impossible at larger scales or on real hardware.

## Repository layout

```text
src/       Experiment implementations and LaTeX table generation
tests/     Numerical and circuit sanity tests
results/   Raw JSON experiment outputs
figures/   Generated publication plots
paper/     LaTeX manuscript and generated PDF
run_all.sh Full reproducibility workflow
```

## Setup

Create a virtual environment and install the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Building the paper additionally requires a LaTeX distribution with `pdflatex`.

## Reproduce everything

From the repository root:

```bash
bash run_all.sh
```

The script runs the tests, executes all experiments, generates the figures and tables in `results/`, `figures/`, and `paper/generated_tables.tex`, and compiles `paper/main.tex` twice.

The full workflow is expected to take roughly 25 minutes on two CPU cores.

## Run individual experiments

All experiment scripts should be run from `src/` so that their relative imports and output directories are resolved correctly.

```bash
cd src

python -m pytest -q ../tests

python qta.py --n-iter 300000 --n-seeds 30
python qsvm.py --n-repeats 20
python qcnn.py --n-repeats 15 --epochs 150
python vqe.py
python qaoa.py --n-instances 30 --restarts 6

python make_tables.py
```

For a short smoke test of the code, use the `--quick` option supported by the experiment scripts:

```bash
python qta.py --quick
python qsvm.py --quick
python qcnn.py --quick
python vqe.py --quick
python qaoa.py --quick
```

## Optional medical-image dataset

The default QCNN experiment uses scikit-learn's 8x8 handwritten-digit dataset. It is a convenient public benchmark, not a medical dataset.

The QCNN loader also supports BreastMNIST:

```bash
python qcnn.py --dataset breastmnist \
  --n-repeats 15 \
  --epochs 150
```

This requires `data/breastmnist.npz`. Download the NPZ file from [MedMNIST](https://medmnist.com/) and place it at `data/breastmnist.npz`.

## Datasets and references

### Used in the experiments

- **Breast Cancer Wisconsin (Diagnostic)**: used for the QSVM. It is available directly through `sklearn.datasets.load_breast_cancer()`. The original UCI dataset is [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
- **Optical Recognition of Handwritten Digits**: used as the non-medical QCNN stand-in. It is available directly through `sklearn.datasets.load_digits()`. The original UCI dataset is [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). scikit-learn bundles the 1,797-sample test portion of this dataset.

### Optional medical images

These datasets were not used in the reported results because the download host was blocked in the experiment environment:

- [MedMNIST](https://medmnist.com/), including BreastMNIST
- [MedMNIST code and download instructions](https://github.com/MedMNIST/MedMNIST)
- [MedMNIST v2 Zenodo data record](https://zenodo.org/records/6496656)

## Experimental protocol

For every comparison, the repository aims to provide:

- fixed random seeds and repeated splits or seeds
- classical baselines tuned on training data only
- paired statistical comparisons
- bootstrap confidence intervals
- raw JSON results and generated plots
- exact-statevector or noiseless classical simulations, with finite-shot and depolarising noise emulation where implemented

Nominal p-values are not corrected for multiple comparisons. The manuscript highlights only consistent or large effects.

## Output

- [`paper/main.tex`](paper/main.tex): manuscript source
- [`paper/main.pdf`](paper/main.pdf): compiled manuscript
- [`paper/generated_tables.tex`](paper/generated_tables.tex): tables generated from raw results
- [`results/`](results/): raw JSON and log files
- [`figures/`](figures/): generated PDF and PNG plots

## Testing

The test suite checks:

- quantum feature kernels against PennyLane
- QCNN forward-pass dimensions and differentiability

Run it with:

```bash
cd src
python -m pytest -q ../tests
```

## Limitations

- No physical quantum processor was used.
- VQE and QSVM include emulated noise studies; most experiments are noiseless.
- QTA, QAOA, and the QCNN stand-in use synthetic or non-medical benchmarks.
- The tested circuits and instances are small.
- Some manuscript claims depend on choices of ansatz, feature map, hyperparameters, and baseline capacity.
- Clinical transfer requires validation on appropriate clinical datasets.

## Citation

The manuscript source is [`paper/main.tex`](paper/main.tex). It contains the complete methods, reported results, discussion, and bibliography.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).