"""Check the hand-written torch gates against PennyLane."""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qcnn import NQ, _cnot, _cry, _expz, _ry  # noqa: E402


def test_gates_match_pennylane():
    rng = np.random.default_rng(0)
    n = 3
    amp = rng.random(2**n)
    amp /= np.linalg.norm(amp)
    th = rng.normal(size=4)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circ():
        qml.StatePrep(amp, wires=range(n))
        qml.RY(th[0], wires=1)
        qml.CNOT(wires=[1, 2])
        qml.CRY(th[1], wires=[2, 0])
        qml.RY(th[2], wires=0)
        return qml.state(), [qml.expval(qml.PauliZ(i)) for i in range(n)]

    ref_state, ref_z = circ()[0], circ()[1:]
    st = torch.tensor(amp, dtype=torch.float64).reshape(1, 2, 2, 2)
    st = _ry(st, 1, torch.tensor(th[0], dtype=torch.float64), n)
    st = _cnot(st, 1, 2)
    st = _cry(st, 2, 0, torch.tensor(th[1], dtype=torch.float64))
    st = _ry(st, 0, torch.tensor(th[2], dtype=torch.float64), n)
    assert np.allclose(st.flatten().numpy(), np.array(ref_state).real, atol=1e-10)
    for i in range(n):
        assert np.isclose(_expz(st, i).item(), float(circuit_z(amp, th, i)), atol=1e-10)


def circuit_z(amp, th, i):
    n = 3
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def c():
        qml.StatePrep(amp, wires=range(n))
        qml.RY(th[0], wires=1)
        qml.CNOT(wires=[1, 2])
        qml.CRY(th[1], wires=[2, 0])
        qml.RY(th[2], wires=0)
        return qml.expval(qml.PauliZ(i))

    return c()
