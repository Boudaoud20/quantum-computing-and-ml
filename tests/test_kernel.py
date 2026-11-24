"""Validate the NumPy statevector ZZ-feature-map kernel against an explicit PennyLane circuit."""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qsvm import quantum_kernel, zz_feature_states  # noqa: E402


def circuit_state(x, reps=2):
    n = len(x)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def c():
        for _ in range(reps):
            for i in range(n):
                qml.Hadamard(i)
            for i in range(n):
                qml.RZ(-2 * x[i], wires=i)  # exp(+i x Z)
            for i in range(n):
                for j in range(i + 1, n):
                    qml.MultiRZ(-2 * (np.pi - x[i]) * (np.pi - x[j]), wires=[i, j])  # exp(+i a Z Z)
        return qml.state()

    return np.array(c())


def test_states_match_up_to_global_phase():
    rng = np.random.default_rng(0)
    for n in (2, 3, 4):
        x = rng.uniform(0, np.pi, n)
        a = zz_feature_states(x[None])[0]
        b = circuit_state(x)
        assert np.isclose(abs(np.vdot(a, b)), 1.0, atol=1e-10)


def test_kernel_properties():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 2 * np.pi, (6, 4))
    K = quantum_kernel(X)
    assert np.allclose(np.diag(K), 1.0)
    assert np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() > -1e-10
