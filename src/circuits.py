from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace, purity, DensityMatrix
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



def density_BXOR(rho: DensityMatrix) -> DensityMatrix:
    """Apply BXOR and return the source and target density matrices if they form a product state.

    The source is on qubits 0 and 1; the target is on qubits 2 and 3.
    """
    
    if rho.num_qubits != 4:
        raise ValueError("Input density matrix must be a 4-qubit density matrix")

    BXOR = QuantumCircuit(4)
    BXOR.cx(0, 2)
    BXOR.cx(1, 3) 

    rho = rho.evolve(BXOR)

    return rho

    # # Trace out qubits 2,3 to get the source
    # source = partial_trace(rho, [2, 3])
    # # Trace out qubits 0,1 to get the target
    # target = partial_trace(rho, [0, 1])

    # # Qiskit's tensor places the receiver on the higher-index subsystem.
    # reconstructed = target.tensor(source)

    # if np.allclose(rho.data, reconstructed.data):
    #     return (source, target)
    # else:
    #     raise ValueError("Resulting state cannot be separated into a product of source and target density matrices")


import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch

def draw_bxor():

    # Colors for the two entangled pairs
    pair1_color = "#3984C6"  # Blue
    pair2_color = "#E69F35"  # Orange

    fig, ax = plt.subplots(figsize=(10, 4))

    # Vertical positions of the four qubits
    y = {
        0: 3,
        1: 2,
        2: 1,
        3: 0
    }

    # Draw the four quantum wires
    for q in range(4):
        color = pair1_color if q in [0, 1] else pair2_color

        ax.plot(
            [0, 7],
            [y[q], y[q]],
            color=color,
            linewidth=2
        )

    # Add qubit labels and Alice/Bob ownership
    for q in range(4):
        ax.text(-0.2, y[q], f"q{q}", ha="right", va="center")
        owner = "Alice" if q in [0, 2] else "Bob"
        ax.text(-0.7, y[q], owner, ha="right", va="center")

    # Draw Alice's CNOT: control q0, target q2
    ax.plot([3, 3], [y[0], y[2]], color="black", linewidth=1.5)
    ax.add_patch(Circle((3, y[0]), 0.09, color="black"))
    ax.add_patch(Circle((3, y[2]), 0.18, fill=False,
                        edgecolor="black", linewidth=1.5))
    ax.plot([2.88, 3.12], [y[2], y[2]], color="black")
    ax.plot([3, 3], [y[2] - 0.12, y[2] + 0.12], color="black")

    # Draw Bob's CNOT: control q1, target q3
    ax.plot([4.5, 4.5], [y[1], y[3]], color="black", linewidth=1.5)
    ax.add_patch(Circle((4.5, y[1]), 0.09, color="black"))
    ax.add_patch(Circle((4.5, y[3]), 0.18, fill=False,
                        edgecolor="black", linewidth=1.5))
    ax.plot([4.38, 4.62], [y[3], y[3]], color="black")
    ax.plot([4.5, 4.5], [y[3] - 0.12, y[3] + 0.12], color="black")

    # Legend
    legend = [
        Patch(facecolor=pair1_color, label="Pair 1 (control)"),
        Patch(facecolor=pair2_color, label="Pair 2 (target)")
    ]

    ax.legend(handles=legend, loc="upper right", frameon=False)

    # Formatting
    ax.set_title("Bilateral CNOT (BXOR)")
    ax.set_xlim(-1.5, 7.2)
    ax.set_ylim(-0.7, 3.7)
    ax.axis("off")

    plt.tight_layout()
    plt.show()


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



