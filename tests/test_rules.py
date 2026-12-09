import numpy as np
import pandas as pd
import pytest

from fedrule.rules import taylor_1993, balanced, with_floor
from fedrule.data import load_monthly
from fedrule import analysis as A


def test_taylor_at_target_equals_neutral_nominal():
    # inflation at 2%, no gap -> r* + pi* = 4%
    assert taylor_1993(2.0, 0.0) == pytest.approx(4.0)


def test_taylor_coefficients():
    # +1pt inflation -> +1.5; +1pt output gap -> +0.5 (Taylor) / +1.0 (balanced)
    assert taylor_1993(3.0, 0.0) - taylor_1993(2.0, 0.0) == pytest.approx(1.5)
    assert taylor_1993(2.0, 1.0) - taylor_1993(2.0, 0.0) == pytest.approx(0.5)
    assert balanced(2.0, 1.0) - balanced(2.0, 0.0) == pytest.approx(1.0)


def test_floor():
    assert np.allclose(with_floor(np.array([-3.0, 2.0])), [0.125, 2.0])


@pytest.fixture(scope="module")
def df():
    return A.add_rules(load_monthly())


def test_inflation_is_yoy(df):
    row = df.loc["2026-10-01"]
    prev = df.loc["2025-10-01", "pce"]
    assert row["infl"] == pytest.approx((row["pce"] / prev - 1) * 100)


def test_okun_gap_sign(df):
    # unemployment above the natural rate -> negative output gap
    s = df.dropna(subset=["u_gap"])
    assert ((s["u_gap"] > 0) == (s["y_gap"] < 0)).all()


def test_2022_was_far_below_rule(df):
    assert df.loc["2022", "dev"].min() < -9


def test_reaction_function_estimate(df):
    rf = A.reaction_function(df)
    assert 0 < rf["rho"] < 1
    lo, hi = rf["lr_pi_ci95"]
    assert lo < rf["lr_pi"] < hi
    # point estimate above 1, but not significantly so
    assert rf["lr_pi"] > 1 and rf["lr_pi_p_one_sided_vs_1"] > 0.05


def test_known_inversions_found(df):
    inv = A.inversion_episodes(df)
    starts = set(inv["start"])
    for s in ["2000-02", "2006-02", "2022-07"]:
        assert s in starts


def test_two_year_spread_predicts_direction(df):
    r = A.two_year_predicts_path(df)
    assert r["beta"] > 0 and r["direction_hit"] > 0.5


def test_two_year_spread_works_out_of_sample(df):
    r = A.two_year_out_of_sample(df)
    assert r["oos_r2"] > 0 and r["direction_hit_when_rates_moved"] > 0.5
