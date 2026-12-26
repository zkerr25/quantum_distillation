from qiskit.quantum_info import DensityMatrix, Statevector
import numpy as np

# Defines commonly used state vectors

zero = Statevector.from_label('0')
one = Statevector.from_label('1')

# 4 qubit computational basis
comp_basis = [zero.tensor(zero), zero.tensor(one), one.tensor(zero), one.tensor(one)]

# Bell Basis
phi_0 = Statevector(np.array([1, 0, 0 ,1])/np.sqrt(2))
phi_1 = Statevector(np.array([1, 0, 0 ,-1])/np.sqrt(2))
psi_0 = Statevector(np.array([0, 1, 1 ,0])/np.sqrt(2))
psi_1 = Statevector(np.array([0, 1, -1 ,0])/np.sqrt(2))

bell_basis = [phi_0, phi_1, psi_0, psi_1]

# Latex representation for each Bell state
bell_states = {
    "00": r"\Phi^+",
    "01": r"\Psi^+",
    "10": r"\Phi^-",
    "11": r"\Psi^-"
} 

bell_bits = {
        "00" : phi_0,
        "01" : psi_0,
        "10" : phi_1,
        "11" : psi_1
    }


def get_bell_bits(s: Statevector) -> str:
    """Returns the corresponding 2 bit notation for an input Bell state"""

    for label, bell_state in bell_bits.items():
        if s.equiv(bell_state):
            return label

    raise ValueError("Input is not a Bell state")

def get_bell_state(bits) -> Statevector:
    """Returns the corresponding Bell state for the 2 bit string input"""
    
    if bits not in bell_bits:
        raise ValueError("Invalid Bell State label")

    return bell_bits[bits]


def get_bell_latex(state)-> str:
    """Returns the latex notation for a given Bell state. Input is either a statevector or two bit string. """
    if isinstance(state, Statevector):
        label = get_bell_bits(state)
    elif isinstance(state, str):
        label = state
    else:
        raise TypeError("Expected a Statevector or Bell state label")

    if label not in bell_states:
        raise ValueError("Input is not a valid Bell state label")

    return bell_states[label]



# Creates a density matrix of a Werner State with fidelity F
def werner_state(F: float) -> DensityMatrix:
    if F < 0 or F > 1:
        raise ValueError("Fidelity must be between 0 and 1")

    return (F * DensityMatrix(psi_1)) + (1-F)/3 * (DensityMatrix(phi_0) + DensityMatrix(phi_1) + DensityMatrix(psi_0))


# Rewrites a density matrix in the Bell basis
def rewrite_bell_basis(rho : DensityMatrix) -> DensityMatrix:
    """Rewrites the density matrix in the Bell basis and returns it"""

    Q = np.column_stack([phi_0, phi_1, psi_0, psi_1])

    return DensityMatrix(Q.conj().T @ rho.data @ Q)


# Reverts a density matrix written in the Bell basis back in the computational basis
def revert_comp_basis(rho : DensityMatrix) -> DensityMatrix:
    """Reverts a density matrix initially in the Bell basis back into the computational basis then returns it"""

    Q = np.column_stack([phi_0, phi_1, psi_0, psi_1])

    return DensityMatrix(Q @ rho.data @ Q.conj().T)