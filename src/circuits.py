from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace, purity
import states
import numpy as np



# Applies a BXOR to two state vectors, not necessarily Bell states
# Requires output to be seperable, ie no resulting entanglement between the two pairs
def BXOR(s1: Statevector, s2: Statevector)-> tuple[Statevector, Statevector]:
    """Performs a BXOR operation on two state vectors and returns resulting state vectors if they are seperable.

    Parameters:
    ------------- 
        s1 : Statevector
            The source.
        s2: Statevector
            The target.
    Returns:
    -------------
        tuple[Statevector, Statevector]
            A tuple of resulting state vectors (source, target) if they are seperable.
    """
    BXOR = QuantumCircuit(4)
    BXOR.cx(0, 2)
    BXOR.cx(1, 3)
    # Apply the circuit to the state vectors
    # Remember: little endian, so the qubits are ordered as follows:
    #Combined state: s2 s2 s1 s1
    #            q#: 3  2  1  0
    combined_state = s2.tensor(s1)
    new_state = combined_state.evolve(BXOR)

    # Check that new state has no entanglement between the two pairs
    # If so, seperate it, otherwise raise an error
    source = partial_trace(new_state, [2, 3])
    target = partial_trace(new_state, [0, 1])

    # Check that both source and target are pure density matrices, thus non-entangled & seperable
    if (np.isclose(purity(source).real, 1.0) and np.isclose(purity(target).real, 1.0)):
        return (source.to_statevector(), target.to_statevector())
    else:
        raise ValueError("Resulting state is entangled, cannot separate into two state vectors")


# Bilateral pi/2 rotations
def Bx (s: Statevector) -> Statevector:
    """Bilateral rotation about the x-axis. Takes in a single, 2-qubit, statevector."""
    if s.num_qubits != 2:
        raise ValueError("Input state is not a 2-qubit statevector")

    Bx = QuantumCircuit(2)
    Bx.rx(np.pi/2, 0)
    Bx.rx(np.pi/2, 1)

    return s.evolve(Bx)

def By (s: Statevector) -> Statevector:
    """Bilateral rotation about the y-axis. Takes in a single, 2-qubit, statevector."""
    if s.num_qubits != 2:
        raise ValueError("Input state is not a 2-qubit statevector")

    By = QuantumCircuit(2)
    By.ry(np.pi/2, 0)
    By.ry(np.pi/2, 1)

    return s.evolve(By)



def Bz (s: Statevector) -> Statevector:
    """Bilateral rotation about the x-axis. Takes in a single, 2-qubit, statevector."""
    if s.num_qubits != 2:
        raise ValueError("Input state is not a 2-qubit statevector")

    Bz = QuantumCircuit(2)
    Bz.rz(np.pi/2, 0)
    Bz.rz(np.pi/2, 1)

    return s.evolve(Bz)



