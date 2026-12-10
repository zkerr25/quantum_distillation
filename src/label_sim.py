from dataclasses import dataclass, field
from itertools import product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import xlogy  # safe x*log(y), used in the binary entropy
from tqdm.auto import tqdm


# ----------------------------------------------------------------------------
# Configs and RNG
# ----------------------------------------------------------------------------

@dataclass
class SimConfig:
    """Settings for one Monte Carlo experiment."""
    F0: float
    n0: int
    n_trials: int = 200
    max_rounds: int = 30
    target_F: float = 0.99
    twirl: bool = True
    min_pairs: int = 2
    seed: int = 0

    def __post_init__(self):
        if not 0.0 <= self.F0 <= 1.0:
            raise ValueError(f"F0 must be in [0, 1], got {self.F0}")
        if self.n0 < 2:
            raise ValueError("n0 must be at least 2 (a round needs two pairs)")


@dataclass
class SweepConfig:
    """Lists of settings; run_sweep runs every (F0, n0) combination."""
    F0_values: list = field(default_factory=lambda: [0.55, 0.65, 0.75, 0.85, 0.95])
    n0_values: list = field(default_factory=lambda: [1_000, 10_000, 100_000])
    n_trials: int = 100
    max_rounds: int = 30
    target_F: float = 0.999
    twirl: bool = True


def make_rngs(seed: int, n: int):
    """Return n independent random generators from one master seed."""
    children = np.random.SeedSequence(seed).spawn(n)
    return [np.random.default_rng(s) for s in children]


# ----------------------------------------------------------------------------
# Theortical predictions
# ----------------------------------------------------------------------------

def p_pass(F):
    """Probability a source/target couple passes the test (denominator of PRL eq. 7)."""
    F = np.asarray(F, dtype=float)
    return F**2 + (2/3)*F*(1 - F) + (5/9)*(1 - F)**2


def F_next(F):
    """F', the fidelity of passed pairs, from the recurrence relation (PRL eq. 7)."""
    F = np.asarray(F, dtype=float)
    num = F**2 + (1/9)*(1 - F)**2
    return num / p_pass(F)


def bell_diag_step(p, twirl=False):
    """One recurrence round on a Bell-diagonal distribution (PRA eqs. 42 & 43).
    Returns (p', p_pass). Used to check the engine when twirl=False."""
    p00, p01, p10, p11 = p
    pp = p00**2 + p01**2 + p10**2 + p11**2 + 2*p00*p10 + 2*p01*p11
    new = np.array([(p00**2 + p10**2) / pp,
                    (p01**2 + p11**2) / pp,
                    2*p00*p10 / pp,
                    2*p01*p11 / pp])
    # Optional twirl: equalize the three non-00 weights, leaving phi+ invariant
    if twirl:
        rest = (1 - new[0]) / 3
        new = np.array([new[0], rest, rest, rest])
    return new, pp


def H2(x):
    """Binary entropy in bits."""
    x = np.asarray(x, dtype=float)
    return -(xlogy(x, x) + xlogy(1 - x, 1 - x)) / np.log(2)


def E_form(F):
    """Entanglement of formation of a Werner state of fidelity F (PRL eq. 9)."""
    F = np.asarray(F, dtype=float)
    f = np.clip(F, 0, 1)  # guards against rounding pushing f*(1-f) negative
    h = H2(0.5 + np.sqrt(f * (1 - f)))
    return np.where(f > 0.5, h, 0.0)


def theory_trajectory(F0, rounds):
    """Predicted fidelity, fraction of pairs kept, and total entanglement per
    original pair for rounds 0..rounds (Werner, twirled each round).
    Returns dict with arrays F, pair_frac, E_total."""
    F = np.empty(rounds + 1)
    N = np.empty(rounds + 1)
    F[0], N[0] = F0, 1.0
    for k in range(1, rounds + 1):
        # each round: half the pairs are consumed as targets, then only p_pass survive
        N[k] = N[k-1] * p_pass(F[k-1]) / 2
        F[k] = F_next(F[k-1])
    return dict(F=F, pair_frac=N, E_total=N * E_form(F))


# ----------------------------------------------------------------------------
# Label engine. Labels: 0=phi+ (00), 1=psi+ (01), 2=phi- (10), 3=psi- (11)
# ----------------------------------------------------------------------------

def sample_werner(F, n, rng):
    """Draw n Bell labels from a Werner state of fidelity F."""
    p = [F] + [(1 - F) / 3] * 3
    return rng.choice(4, size=n, p=p)


def bxor_labels(S, T):
    """Bilateral XOR on arrays of source labels S and target labels T.
    Source amplitude unchanged; target amplitude -> source ^ target;
    target phase unchanged; source phase -> source ^ target """
    sp, sa = S >> 1, S & 1        # source phase, source amplitude
    tp, ta = T >> 1, T & 1        # target phase, target amplitude
    S_new = ((sp ^ tp) << 1) | sa
    T_new = (tp << 1) | (sa ^ ta)
    return S_new, T_new


def twirl_labels(labels, rng):
    """Keep phi+ (0) fixed; give every other pair a random label in {1,2,3}."""
    out = labels.copy()
    nz = out != 0                                   # boolean mask of non-phi+ pairs
    out[nz] = rng.integers(1, 4, size=nz.sum())
    return out


def recurrence_round(labels, rng, twirl=True):
    """One round of recurrence. Returns (surviving_labels, number_of_couples)."""
    labels = rng.permutation(labels)       # shuffled copy; first half sources, second half targets
    m = len(labels) // 2                   # an odd leftover pair is discarded
    S, T = labels[:m], labels[m:2*m]
    S_new, T_new = bxor_labels(S, T)
    passed = (T_new & 1) == 0              # target amplitude bit 0 means parallel measurement, keep source
    out = S_new[passed]                    # keep sources whose target passed
    if twirl:
        out = twirl_labels(out, rng)
    return out, m


def label_fidelity(labels):
    """True fidelity: fraction of pairs in phi+ (label 0). NaN if no pairs remain."""
    return np.mean(labels == 0) if len(labels) else np.nan


# ----------------------------------------------------------------------------
# Trials and sweeps
# ----------------------------------------------------------------------------

def _row(trial, k, n_in, m, labels, cfg):
    """Package the state after round k as one table row."""
    n_out = len(labels)
    if n_out:
        # fully entangled fraction (PRA eq. 19): the largest Bell-state weight
        f = np.bincount(labels, minlength=4).max() / n_out
        E_pair = float(E_form(f))
    else:
        E_pair = np.nan
    return dict(
        F0=cfg.F0, n0=cfg.n0, trial=trial, round=k,
        n_in=n_in, n_formed=m, n_out=n_out,
        yield_cum=n_out / cfg.n0,
        F_true=label_fidelity(labels),
        p_pass_emp=(n_out / m) if m else np.nan,   # fraction of couples that passed
        E_pair=E_pair,
        E_total=(n_out * E_pair) if n_out else 0.0,
    )


def run_trial(cfg, rng, trial_id=0):
    """One Monte Carlo trial. Returns a list of per-round dictionaries."""
    labels = sample_werner(cfg.F0, cfg.n0, rng)
    rows = [_row(trial_id, 0, cfg.n0, 0, labels, cfg)]       # round 0 = starting state

    for k in range(1, cfg.max_rounds + 1):
        n_in = len(labels)
        labels, m = recurrence_round(labels, rng, cfg.twirl)
        rows.append(_row(trial_id, k, n_in, m, labels, cfg))
        # stop if too few pairs remain or the target fidelity has been reached
        if len(labels) < cfg.min_pairs or label_fidelity(labels) >= cfg.target_F:
            break
    return rows


def run_experiment(cfg):
    """Run cfg.n_trials independent trials. One DataFrame, one row per trial x round."""
    rngs = make_rngs(cfg.seed, cfg.n_trials)
    rows = []
    for i, rng in enumerate(rngs):
        rows.extend(run_trial(cfg, rng, trial_id=i))
    return pd.DataFrame(rows)


def run_sweep(sweep, base_seed=0):
    """Run every (F0, n0) combination and return one combined DataFrame."""
    combos = list(product(sweep.F0_values, sweep.n0_values))
    frames = []
    for j, (F0, n0) in enumerate(tqdm(combos, desc="sweep")):
        cfg = SimConfig(F0=F0, n0=n0, n_trials=sweep.n_trials,
                        max_rounds=sweep.max_rounds, target_F=sweep.target_F,
                        twirl=sweep.twirl, seed=base_seed + j)
        frames.append(run_experiment(cfg))
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------

def theory_table(F0_values, max_round):
    """Theory predictions for every (F0, round) from round 0 to max_round."""
    frames = []
    for F0 in sorted(set(F0_values)):
        t = theory_trajectory(F0, max_round)
        frames.append(pd.DataFrame({
            "F0": F0,
            "round": np.arange(max_round + 1),
            "F_theory": t["F"],
            "yield_theory": t["pair_frac"],          # fraction of n0 remaining
            "E_per_n0_theory": t["E_total"],         # ebits per original pair
        }))
    return pd.concat(frames, ignore_index=True)


def summarize_by_round(df, metrics=("F_true", "n_out", "yield_cum",
                                    "E_total", "p_pass_emp")):
    """Mean, std, and 5th/95th percentiles over trials, per (F0, n0, round)."""
    g = df.groupby(["F0", "n0", "round"])
    out = g.agg(n_active=("trial", "nunique"))        # trials contributing to each row

    for m in metrics:
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_std"] = g[m].std()
        out[f"{m}_p05"] = g[m].quantile(0.05)
        out[f"{m}_p95"] = g[m].quantile(0.95)

    return out.reset_index()


def attach_theory(summary):
    """Add theory and MC-vs-theory comparison columns to a per-round summary."""
    th = theory_table(summary["F0"].unique(), int(summary["round"].max()))
    out = summary.merge(th, on=["F0", "round"], how="left")

    # convert per-n0 fractions into absolute numbers for this n0
    out["n_out_theory"] = out["yield_theory"] * out["n0"]
    out["E_total_theory"] = out["E_per_n0_theory"] * out["n0"]

    # distance from theory, in units of statistical error
    out["F_resid"] = out["F_true_mean"] - out["F_theory"]
    out["F_sem"] = out["F_true_std"] / np.sqrt(out["n_active"])
    out["F_z"] = out["F_resid"] / out["F_sem"]
    return out


def consecutive_rounds(df):
    """Pair each (trial, round k) row with the same trial's round k+1 row."""
    nxt = df[["F0", "n0", "trial", "round",
              "F_true", "p_pass_emp", "n_out"]].copy()
    nxt["round"] = nxt["round"] - 1          # round k+1 now carries label k
    return df.merge(nxt, on=["F0", "n0", "trial", "round"],
                    suffixes=("", "_next"))


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def plot_F_vs_round(summ, min_pairs=100, ax=None):
    """MC mean fidelity (with 5-95% band) vs round, with Eq. 7 overlaid."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))

    for (F0, n0), d in summ.groupby(["F0", "n0"]):
        d = d[d["n_out_mean"] >= min_pairs]          # drop the tiny-sample tail rounds
        pts, = ax.plot(d["round"], d["F_true_mean"], "o", ms=4,
                       label=f"F0={F0}, n0={int(n0):,}")
        c = pts.get_color()
        ax.fill_between(d["round"], d["F_true_p05"], d["F_true_p95"],
                        color=c, alpha=0.25)
        ax.plot(d["round"], d["F_theory"], "-", color=c, lw=1)

    ax.plot([], [], "k-", lw=1, label="Eq. 7 (theory)")   # empty plot, just for the legend
    ax.set_xlabel("round")
    ax.set_ylabel("fidelity F")
    ax.set_title("Recurrence protocol: fidelity vs round")
    ax.legend(fontsize=8)
    return ax


def plot_F_residuals(summ, min_pairs=1000, ax=None):
    """MC mean minus theory, with +/-2 standard-error bars."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3.5))
    for (F0, n0), d in summ.groupby(["F0", "n0"]):
        d = d[d["n_out_mean"] >= min_pairs]
        ax.errorbar(d["round"], d["F_resid"], yerr=2 * d["F_sem"],
                    fmt="o-", ms=4, capsize=2, label=f"F0={F0}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("round")
    ax.set_ylabel("MC mean - theory")
    ax.legend(fontsize=8)
    return ax


def plot_pairs_remaining(summ, ax=None):
    """Mean pair count (5-95% band) vs round on a log axis, with theory and 2^-k bound."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))

    for (F0, n0), d in summ.groupby(["F0", "n0"]):
        d = d[d["n_out_mean"] > 0]                      # log axis can't show zero
        pts, = ax.plot(d["round"], d["n_out_mean"], "o", ms=4,
                       label=f"F0={F0}, n0={int(n0):,}")
        c = pts.get_color()
        ax.fill_between(d["round"], d["n_out_p05"].clip(lower=0.5),
                        d["n_out_p95"], color=c, alpha=0.25)
        ax.plot(d["round"], d["n_out_theory"], "-", color=c, lw=1)

    # hard upper bound: each round at least halves the pairs
    k = np.arange(int(summ["round"].max()) + 1)
    n0_max = summ["n0"].max()
    ax.plot(k, n0_max / 2.0**k, "k--", lw=0.8, label="n0 / 2^k (upper bound)")

    ax.set_yscale("log")
    ax.set_xlabel("Round")
    ax.set_ylabel("Pairs remaining")
    ax.set_title("Pairs Remaining vs Round")
    ax.legend(fontsize=8)
    return ax


def plot_total_entanglement(summ, min_pairs=100, ax=None):
    """Mean total entanglement per original pair vs round, with the starting ceiling."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))

    for (F0, n0), d in summ.groupby(["F0", "n0"]):
        d = d[d["n_out_mean"] >= min_pairs]
        y = d["E_total_mean"] / n0
        pts, = ax.plot(d["round"], y, "o", ms=4, label=f"F0={F0}, n0={int(n0):,}")
        c = pts.get_color()
        ax.fill_between(d["round"], d["E_total_p05"] / n0, d["E_total_p95"] / n0,
                        color=c, alpha=0.25)
        ax.plot(d["round"], d["E_per_n0_theory"], "-", color=c, lw=1)
        ax.axhline(float(E_form(F0)), color=c, ls=":", lw=1)   # ceiling n0*E(F0) / n0

    ax.plot([], [], "k:", label="starting entanglement (ceiling)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Entanglement per Original Pair (ebits)")
    ax.set_title("Retained Entanglement per Initial Pair vs Round")
    ax.legend(fontsize=8)
    return ax


def plot_fidelity_map(df, min_pairs=500, cobweb_F0=None, cobweb_steps=8, ax=None):
    """PRL/PRA Fig. 7 with Monte Carlo points and an optional cobweb."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 6))

    F = np.linspace(0.3, 1, 400)
    ax.plot(F, F, "k--", lw=0.8, label="F' = F")
    ax.plot(F, F_next(F), "C0-", label="F'(F), Eq. 7")
    ax.plot(F, p_pass(F) / 2, "C1-", label="p_pass(F) / 2")

    c = consecutive_rounds(df)
    c = c[(c["n_out"] >= min_pairs) & (c["n_out_next"] >= min_pairs)]
    ax.plot(c["F_true"], c["F_true_next"], ".", ms=2, alpha=0.3, color="C0",
            label="MC: F' per trial")
    ax.plot(c["F_true"], c["p_pass_emp_next"] / 2, ".", ms=2, alpha=0.3, color="C1",
            label="MC: p_pass / 2")

    if cobweb_F0 is not None:
        xs, ys, x = [cobweb_F0], [cobweb_F0], cobweb_F0
        for _ in range(cobweb_steps):
            xn = float(F_next(x))
            xs += [x, xn]
            ys += [xn, xn]
            x = xn
        ax.plot(xs, ys, "C2-", lw=1, label=f"cobweb from F0={cobweb_F0}")

    ax.set_xlabel("Input Fidelity F")
    ax.set_ylabel("New Fidelity F'")
    ax.set_xlim(0.3, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Reccurence Fidelity Relation")
    ax.legend(fontsize=8, loc="lower right")
    return ax