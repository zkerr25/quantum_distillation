import states
import circuits
from qiskit.quantum_info import Statevector, DensityMatrix
import numpy as np




# Methods for single round Qiskit simulation:

def ent_frac(M: DensityMatrix) -> float:
    """Calculates the fully entangled fraction for a 2-qubit mixed state M, following [2, Sec. II-B]"""
    # Creates the |e> basis

    if (M.data.shape != (4,4)):
        raise ValueError("Input must be a 4x4 density matrix.")

    basis = np.column_stack([
        states.phi_0,
        1j * states.phi_1,
        1j * states.psi_0,
        states.psi_1
    ])

    # Rewrite density matrix in terms of new e basis
    M_B = basis.conj().T @ M.data @ basis

    # Find largest eigenvalue of Re M
    M_real = M_B.real
    eigenvalues = np.linalg.eigvalsh(M_real)

    return float(np.max(eigenvalues))



def sample_ensemble(ensemble: dict[str, float], rng=None) -> Statevector:
    """Returns a random Bell state according to the probabilties in ensemble"""
    if rng is None:
        rng = np.random.default_rng()
    
    bits = rng.choice(
        list(ensemble.keys()),
        p=list(ensemble.values())
    )


    return states.get_bell_state(bits)



def bell_twirl(s: Statevector, rng=None) -> Statevector:
    """For the Bell basis, single-round ensemble simulation, simulates a random bilateral rotation that preserves 
    psi_1 states while redistributing the probability amongst the other 3 Bell states, for the sake of maintaing simplicity."""

    if rng is None:
        rng = np.random.default_rng()

    triplet_states = ["00", "01", "10"]

    # If the input state is already psi_1, then it is invariant under the twirl. Otherwrise, randomly choose one of the other three states
    if s.equiv(states.psi_1):
        return s
    else:
        return states.get_bell_state(rng.choice(triplet_states))

