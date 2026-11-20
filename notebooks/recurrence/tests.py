from pathlib import Path
import sys
import pandas as pd

src_directory = next(
    (
        parent / "src"
        for parent in (Path.cwd(), *Path.cwd().parents)
        if (parent / "src" / "circuits.py").is_file()
    ),
    None,
)
if src_directory is None:
    raise FileNotFoundError("Could not locate src/circuits.py from the notebook working directory")

sys.path.insert(0, str(src_directory))


from recurrence import *

TABLE_II = {
    (0b00, 0b00): (0b00, 0b00), (0b00, 0b01): (0b00, 0b01),
    (0b00, 0b10): (0b10, 0b10), (0b00, 0b11): (0b10, 0b11),
    (0b01, 0b00): (0b01, 0b01), (0b01, 0b01): (0b01, 0b00),
    (0b01, 0b10): (0b11, 0b11), (0b01, 0b11): (0b11, 0b10),
    (0b10, 0b00): (0b10, 0b00), (0b10, 0b01): (0b10, 0b01),
    (0b10, 0b10): (0b00, 0b10), (0b10, 0b11): (0b00, 0b11),
    (0b11, 0b00): (0b11, 0b01), (0b11, 0b01): (0b11, 0b00),
    (0b11, 0b10): (0b01, 0b11), (0b11, 0b11): (0b01, 0b10),
}


def test_perfect_input():
    rng = np.random.default_rng(2)
    out, m = recurrence_round(sample_werner(1.0, 10_000, rng), rng)
    assert len(out) == m             # every couple passes
    assert np.all(out == 0)          # every survivor is phi +

def test_table_ii():
    for (s, t), (s_exp, t_exp) in TABLE_II.items():
        s_new, t_new = bxor_labels(np.array([s]), np.array([t]))
        assert (s_new[0], t_new[0]) == (s_exp, t_exp), f"Table II mismatch for {(s, t)}"


def test_one_round_matches_eq7():
    rng = np.random.default_rng(1)
    for F in [0.55, 0.7, 0.85, 0.95]:
        out, m = recurrence_round(sample_werner(F, 1_000_000, rng), rng, twirl=True)
        pp, Fn = float(p_pass(F)), float(F_next(F))
        sig_p = np.sqrt(pp * (1 - pp) / m)
        sig_F = np.sqrt(Fn * (1 - Fn) / len(out))
        assert abs(len(out) / m - pp) < 4 * sig_p, f"p_pass off at F={F}"
        assert abs(label_fidelity(out) - Fn) < 4 * sig_F, f"F_next off at F={F}"


def test_no_improvement_below_half():
    assert np.isclose(F_next(0.5), 0.5)
    for F in [0.3, 0.4, 0.45, 0.49]:
        assert F_next(F) < F, f"fidelity improved at F={F}"


def test_no_twirl_matches_bell_diag():
    rng = np.random.default_rng(3)
    p = np.array([0.6, 0.2, 0.15, 0.05])            # deliberately lopsided
    labels = rng.choice(4, size=1_000_000, p=p)
    out, m = recurrence_round(labels, rng, twirl=False)

    new_p, pp = bell_diag_step(p, twirl=False)
    emp = np.bincount(out, minlength=4) / len(out)

    sig_pass = np.sqrt(pp * (1 - pp) / m)
    assert abs(len(out) / m - pp) < 4 * sig_pass
    for i in range(4):
        sig = np.sqrt(new_p[i] * (1 - new_p[i]) / len(out))
        assert abs(emp[i] - new_p[i]) < 4 * sig, f"label {i} frequency off"


def test_entanglement_monotone():
    cfg = SimConfig(F0=0.75, n0=20_000, max_rounds=6, target_F=1.01)
    rngs = make_rngs(7, 30)
    df = pd.concat([pd.DataFrame(run_trial(cfg, r, i)) for i, r in enumerate(rngs)])

    mean_E = df.groupby("round")["E_total"].mean()
    assert (mean_E.diff().dropna() < 0).all(), "mean E_total increased"

    E_start = cfg.n0 * float(E_form(cfg.F0))
    assert abs(mean_E[0] - E_start) < 0.01 * E_start


def test_experiment_shape_and_reproducibility():
    cfg = SimConfig(F0=0.8, n0=2_000, n_trials=5, max_rounds=4, target_F=1.01, seed=11)
    a, b = run_experiment(cfg), run_experiment(cfg)

    assert a.equals(b), "same seed should give identical results"
    assert len(a) == 5 * (4 + 1)                      # 5 trials x (rounds 0..4)
    assert (a[a["round"] == 0]["n_out"] == 2_000).all()
    assert set(a["trial"]) == set(range(5))

def test_trials_differ():
    cfg = SimConfig(F0=0.8, n0=2_000, n_trials=5, max_rounds=3, target_F=1.01, seed=11)
    df = run_experiment(cfg)
    r3 = df[df["round"] == 3]["n_out"]
    assert r3.nunique() > 1, "trials look identical, RNG streams may be shared"


def test_theory_table_round_zero():
    th = theory_table([0.6, 0.8], 5)
    r0 = th[th["round"] == 0]
    assert np.allclose(r0["F_theory"], r0["F0"])
    assert np.allclose(r0["yield_theory"], 1.0)

def test_attach_theory_keeps_rows():
    df = run_experiment(SimConfig(F0=0.8, n0=2_000, n_trials=5, max_rounds=3,
                                  target_F=1.01, seed=5))
    s = summarize_by_round(df)
    assert len(attach_theory(s)) == len(s), "merge changed the number of rows"
    assert not attach_theory(s)["F_theory"].isna().any(), "some rows found no theory match"