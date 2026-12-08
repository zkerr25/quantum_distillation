import states
import circuits
from qiskit.quantum_info import Statevector, DensityMatrix
import numpy as np
import pandas as pd
import time
from scipy.special import xlogy # Used for entropy calculations
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from itertools import product
from tqdm.auto import tqdm 

# Methods for the label based simulation:

#Creates list of parameters for recurrence simulation
@dataclass
class SimConfig:
    F0: float
    n0: int
    n_trials: int = 200
    max_rounds: int = 30
    target_F: float = .99
    twirl: bool = True
    min_pairs: int = 2
    seed: int = 0

def __post_init__(self):
        if not 0.0 <= self.F0 <= 1.0:
            raise ValueError(f"F0 must be in [0, 1], got {self.F0}")
        if self.n0 < 2:
            raise ValueError("n0 must be at least 2 (a round needs two pairs)")

def make_rngs(seed: int, n: int):
    """Return n independent random generators from one master seed."""
    children = np.random.SeedSequence(seed).spawn(n)
    return [np.random.default_rng(s) for s in children]

@dataclass
class SweepConfig:
    F0_values: list = field(default_factory=lambda: [0.55, 0.65, 0.75, 0.85, 0.95])
    n0_values: list = field(default_factory=lambda: [1_000, 10_000, 100_000])
    n_trials: int = 100
    max_rounds: int = 30
    target_F: float = 0.999
    twirl: bool = True


def sample_werner(F, n, rng):
    p = [F] + [(1 - F) / 3] * 3
    # Picks an integer 0-3 with probabilities assigned according to p, based on the fidelity F
    return rng.choice(4, size=n, p=p)

def F_next(F:float)->float:
    """Calculates F', the fidelity of passed pairs, based on the recurrence relation in eq 7 in PRL"""
    F = np.asarray(F, dtype=float)
    num = F**2 + (1/9)*(1 - F)**2
    return num / p_pass(F)

#
def p_pass(F:float)-> float: 
    F = np.asarray(F, dtype=float)
    return F**2 + (2/3)*F*(1 - F) + (5/9)*(1 - F)**2


def bell_diag_step(p, twirl=False):
    """Executes one recurrence round on a Bell-diagonal distribution, as in PRA eq. 42 & 43.
    Returns (p', p_pass)"""

    p00, p01, p10, p11 = p
    pp = p00**2 + p01**2 + p10**2 + p11**2 + 2*p00*p10 + 2*p01*p11
    new = np.array([(p00**2 + p10**2) / pp,
                    (p01**2 + p11**2) / pp,
                    2*p00*p10 / pp,
                    2*p01*p11 / pp])
    
    # If twirl is enabled, re-distributes probability amongst other three states, leaving phi+ invariant
    # Capable with modifed twirl T' described in  5 of Sec. III A in PRA
    if twirl:                        
        rest = (1 - new[0]) / 3
        new = np.array([new[0], rest, rest, rest])
    return new, pp


def H2(x):
    """Calculates the binary entropy in bits"""
    x = np.asarray(x, dtype=float)
    return -(xlogy(x, x) + xlogy(1 - x, 1 - x)) / np.log(2)

def E_form(F):
    """Calculates the entanglement of formation for a given input F. 
    Equivalent to calculating the entanglement of formation for a Werner state with fidelity F, as in PRL eq. 9"""
    F = np.asarray(F, dtype=float)
    f = np.clip(F, 0, 1) # Ensures the fidelity is a valid input
    h = H2(0.5 + np.sqrt(f * (1 - f)))
    return np.where(f > 0.5, h, 0.0)


# Methods to calculate one-way hashing entanglement, as a standard for comparision. 
def S_werner(F):
    """Calculates the von Neumann entropy of a Werner state, as in PRA eq. 47"""
    F = np.asarray(F, dtype=float)
    return -(xlogy(F, F) + xlogy(1 - F, (1 - F) / 3)) / np.log(2)

def hash_yield(F):
    """The asympotitic yield for the one-way hashing protocol, max(0, 1 - S)."""
    return np.maximum(0.0, 1.0 - S_werner(F))



def theory_trajectory(F0, rounds):
    """Calculated predicted values for fidelity, fraction of pairs kept, and total entanglement for
     rounds 0 - rounds (assumes Werner & twirled each round).
    Returns dict with arrays F, pair_frac, E_total_per_n0."""
    F = np.empty(rounds + 1)
    N = np.empty(rounds + 1)
    F[0], N[0] = F0, 1.0 
    for k in range(1, rounds + 1):
        N[k] = N[k-1] * p_pass(F[k-1]) / 2     # each round: Lose half of pairs (to measurement) and only retain passing fraction
        F[k] = F_next(F[k-1])

    return dict(F=F, pair_frac=N, E_total=N * E_form(F))

# Used in simulator for more efficent BXOR calculation
#The source’s amplitude bit is unchanged
#The target’s amplitude bit becomes source + target mod2
#The target’s phase bit is unchanged
#The source’s phase bit becomes source + target mod 2, result of back-action
def bxor_labels(S, T):
    """Applies BXOR to Bell state labels source S and target T"""
    sp, sa = S >> 1, S & 1        # Gets source phase, source amplitude
    tp, ta = T >> 1, T & 1        # Gets target phase, target amplitude
    S_new = ((sp ^ tp) << 1) | sa
    T_new = (tp << 1) | (sa ^ ta)
    return S_new, T_new

# Used in simulator to twirl, keeping phi+ (00) invariant
# Possible with modified twirl T'
def twirl_labels(labels, rng):
    out = labels.copy() 
    nz = out != 0 # Creates array of boolean values if element is non-zero
    out[nz] = rng.integers(1, 4, size=nz.sum()) # nz acts as a mask, only at positions with true does it update the value
    return out


def recurrence_round(labels, rng, twirl=True):
    """Executes a single round of recurrence. Returns (surviving_labels, number_of_pairs_formed)."""
    labels = rng.permutation(labels)       # Shuffles full set of labels into two lists: sources & targets
    m = len(labels) // 2                   
    S, T = labels[:m], labels[m:2*m]       
    S_new, T_new = bxor_labels(S, T)
    passed = (T_new & 1) == 0              # If target amplitude bit  = 0, then in phi parallel state
    out = S_new[passed]                    # keep only sources whose target passed
    if twirl:
        out = twirl_labels(out, rng)
    return out, m # Returns the number of pairs for stats calculations



def label_fidelity(labels):
    """Calculates the actual fidelity by the fraction of pairs in phi+/= state"""
    # np.mean of booleans returns the fraction of trues. If empty, then NaN
    return np.mean(labels == 0) if len(labels) else np.nan


def label_entropy(labels):
    """Calculates the shannon entropy in bits of the label distribution of bell states"""
    if len(labels) == 0:
        return np.nan
    # Counts the fraction of each bell state out of the total
    p = np.bincount(labels, minlength=4) / len(labels)
    # Uses this probability to sum to get shannon entropy
    return -np.sum(xlogy(p, p)) / np.log(2)




def run_trial(cfg, rng, trial_id=0):
    """Runs a round of a Monte Carlo trial. Returns a list of per-round dictionaries."""
    # Gets distribution using supplies fidelity and number
    labels = sample_werner(cfg.F0, cfg.n0, rng)
    rows = [_row(trial_id, 0, cfg.n0, 0, labels, cfg)]       # round 0 = starting state
    # row is [trial_id, round_num, n_in, num_survivors, labels, cfg]

    for k in range(1, cfg.max_rounds + 1):
        n_in = len(labels)
        labels, m = recurrence_round(labels, rng, cfg.twirl)
        rows.append(_row(trial_id, k, n_in, m, labels, cfg))
        # Checks that there are still min pairs left, or if target fidelity has been reached
        if len(labels) < cfg.min_pairs or label_fidelity(labels) >= cfg.target_F:
            break
    return rows


def _row(trial, k, n_in, m, labels, cfg):
    """Sets up the dictonary for round k as a table row."""
    # Labels corresponds to post BXOR pairs
    n_out = len(labels)
    if n_out:
        # According to PRA eq 19, gets the maximum weight bell state to calculate entanglement of formation
        f = np.bincount(labels, minlength=4).max() / n_out    
        E_pair = float(E_form(f))
    else:
        E_pair = np.nan
    return dict(
        F0=cfg.F0, n0=cfg.n0, trial=trial, round=k,
        n_in=n_in, n_formed=m, n_out=n_out,
        yield_cum=n_out / cfg.n0,
        F_true=label_fidelity(labels),
        #fraction of states that passed testing
        p_pass_emp=(n_out / m) if m else np.nan,
        E_pair=E_pair,
        E_total=(n_out * E_pair) if n_out else 0.0,
        S_emp=label_entropy(labels),
    )



def run_experiment(cfg):
    """Runs cfg.n_trials number of independent trials. Returns a single DataFrame, one row per trial x round."""
    # Give each trial its own rng
    rngs = make_rngs(cfg.seed, cfg.n_trials)
    rows = []
    # Assigns a trial number for each rng
    for i, rng in enumerate(rngs):
        # Extend adds the dictionaries to row individually, rather than the whole list of dictionaries 
        rows.extend(run_trial(cfg, rng, trial_id=i))
    return pd.DataFrame(rows)




def run_sweep(sweep, base_seed=0):
    """Runs every possible (F0, n0) combination and returns one combined DataFrame"""
    # Creates list of every possible combination
    combos = list(product(sweep.F0_values, sweep.n0_values))
    frames = []
    # tdqm creates a progress bar for the loop
    for j, (F0, n0) in enumerate(tqdm(combos, desc="sweep")):
        # Sets up the config for the sim
        cfg = SimConfig(F0=F0, n0=n0, n_trials=sweep.n_trials,
                        max_rounds=sweep.max_rounds, target_F=sweep.target_F,
                        twirl=sweep.twirl, seed=base_seed + j)
        # Adds the results to frames
        frames.append(run_experiment(cfg))
    #Concats, ignore-index allows the rows to be re-ordered and stacked correctly
    return pd.concat(frames, ignore_index=True)



# Gets a baseline single trial time to use to predict  other trials
def time_one_trial(F0, n0, max_rounds=30):
    cfg = SimConfig(F0=F0, n0=n0, max_rounds=max_rounds)
    rng = make_rngs(0, 1)[0]
    t0 = time.perf_counter()
    run_trial(cfg, rng)
    return time.perf_counter() - t0

t = time_one_trial(0.75, 100_000)



def summarize_trials(df, target_F=0.999, min_pairs=2):
    """Creates a one row per trial table"""
    keys = ["F0", "n0", "trial"]
    last = (df.sort_values("round")
              .groupby(keys)
              .tail(1)                      # final row of each trial
              .set_index(keys))

    s = pd.DataFrame({
        "rounds_run":  last["round"],
        "final_F":     last["F_true"],
        "final_n":     last["n_out"],
        "final_yield": last["yield_cum"],
    }).reset_index()

    # Counts how many trials reached target fidelity
    s["reached_target"] = s["final_F"] >= target_F
    # Counts how many trials ran out of pairs without reaching target fidelity 
    s["extinct"] = (~s["reached_target"]) & (s["final_n"] < min_pairs)
    # Counts how many trials hit max rounds without running out of pairs and did not hit target fidelity 
    s["stalled"] = ~s["reached_target"] & ~s["extinct"]   
    s["pairs_per_output"] = np.where(s["reached_target"], s["n0"] / s["final_n"], np.nan)
    return s



def theory_table(F0_values, max_round):
    """ Creates theoretical predictions for every (F0, round) from round 0 -> max_round."""
    frames = []
    for F0 in sorted(set(F0_values)):
        # Gets the predicted fidelity 
        t = theory_trajectory(F0, max_round)
        # Creates a dataframe for the prediction 
        frames.append(pd.DataFrame({
            "F0": F0,
            "round": np.arange(max_round + 1),
            "F_theory": t["F"],
            "yield_theory": t["pair_frac"],          # fraction of n0 remaining
            "E_per_n0_theory": t["E_total"],         # ebits per original pair
            "S_theory": S_werner(t["F"]),
        }))
    return pd.concat(frames, ignore_index=True)



# ELAVORATE
def summarize_by_round(df, metrics=("F_true", "n_out", "yield_cum",
                                    "E_total", "S_emp", "p_pass_emp")):
    """Mean, std, and 5th/95th percentiles over trials, per (F0, n0, round)."""

    # First split the table into groups, organized by (F0, n0, round)
    g = df.groupby(["F0", "n0", "round"])
    out = g.agg(n_active=("trial", "nunique"))        # how many trials contribute

    for m in metrics:
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_std"]  = g[m].std()
        out[f"{m}_p05"]  = g[m].quantile(0.05)
        out[f"{m}_p95"]  = g[m].quantile(0.95)

    return out.reset_index()

def attach_theory(summary):
    """Combines the theoretical prediction columns to the per-round summary table."""
    th = theory_table(summary["F0"].unique(), int(summary["round"].max()))
    out = summary.merge(th, on=["F0", "round"], how="left")

    # convert per-n0 fractions into absolute numbers for this n0
    out["n_out_theory"] = out["yield_theory"] * out["n0"]
    out["E_total_theory"] = out["E_per_n0_theory"] * out["n0"]

    # how far is Monte Carlo from theory, in units of statistical error?
    out["F_resid"] = out["F_true_mean"] - out["F_theory"]
    out["F_sem"] = out["F_true_std"] / np.sqrt(out["n_active"])
    out["F_z"] = out["F_resid"] / out["F_sem"]
    return out



# ------------------------------------------------------------------------------------



# Methods for single round Qiskit simulation:

def ent_frac(M: DensityMatrix) -> float:
    """Calculates the fully entangled fraction for a mixed state M, following [2, Sec. II-B]"""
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

