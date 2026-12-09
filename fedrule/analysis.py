"""Deviation episodes, reaction-function estimate and yield-curve tests."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .rules import taylor_1993, balanced, with_floor

# NBER recession start months (peaks) since 1976
NBER_PEAKS = ["1980-01-01", "1981-07-01", "1990-07-01", "2001-03-01", "2007-12-01", "2020-02-01"]
NBER_TROUGHS = ["1980-07-01", "1982-11-01", "1991-03-01", "2001-11-01", "2009-06-01", "2020-04-01"]

EPISODES = {
    "1990-2002": ("1990-01-01", "2002-12-01"),
    "2003-2005": ("2003-01-01", "2005-12-01"),
    "2006-2008": ("2006-01-01", "2008-12-01"),
    "2009-2015 (ZLB)": ("2009-01-01", "2015-12-01"),
    "2016-2019": ("2016-01-01", "2019-12-01"),
    "2020-2021": ("2020-01-01", "2021-12-01"),
    "2022": ("2022-01-01", "2022-12-01"),
    "2023-2026": ("2023-01-01", "2026-12-01"),
}


def add_rules(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["taylor"] = taylor_1993(out["infl"], out["y_gap"])
    out["balanced"] = balanced(out["infl"], out["y_gap"])
    out["taylor_floor"] = with_floor(out["taylor"])
    out["dev"] = out["ff"] - out["taylor"]          # negative = policy looser than the rule
    out["dev_floor"] = out["ff"] - out["taylor_floor"]
    return out


def episode_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (a, b) in EPISODES.items():
        s = df.loc[a:b].dropna(subset=["ff", "taylor"])
        if s.empty:
            continue
        rows.append({"episode": name, "months": len(s),
                     "avg_ff": s["ff"].mean(), "avg_taylor": s["taylor"].mean(),
                     "avg_dev": s["dev"].mean(), "avg_dev_floor": s["dev_floor"].mean(),
                     "min_dev": s["dev"].min(), "min_dev_date": s["dev"].idxmin().strftime("%Y-%m")})
    return pd.DataFrame(rows).set_index("episode")


def reaction_function(df: pd.DataFrame, start="1990-01-01", end="2008-09-01"):
    """Partial-adjustment rule on quarterly averages:
    i_t = c + rho*i_{t-1} + b_pi*pi_t + b_y*gap_t, long-run response = b / (1 - rho).
    Ends before the zero lower bound. Newey-West (4 lags) standard errors."""
    q = df.loc[start:end, ["ff", "infl", "y_gap"]].resample("QS").mean().dropna()
    q["ff_lag"] = q["ff"].shift(1)
    q = q.dropna()
    X = sm.add_constant(q[["ff_lag", "infl", "y_gap"]])
    res = sm.OLS(q["ff"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    rho = res.params["ff_lag"]
    lr_pi = res.params["infl"] / (1 - rho)
    lr_y = res.params["y_gap"] / (1 - rho)
    # delta-method SE for the long-run inflation response
    g = np.array([0.0, res.params["infl"] / (1 - rho) ** 2, 1 / (1 - rho), 0.0])
    se_lr_pi = float(np.sqrt(g @ res.cov_params().values @ g))
    from scipy.stats import norm
    p_gt_1 = float(1 - norm.cdf((lr_pi - 1) / se_lr_pi))
    return {"n_quarters": int(res.nobs), "lr_pi_p_one_sided_vs_1": p_gt_1,
            "lr_pi_ci95": (lr_pi - 1.96 * se_lr_pi, lr_pi + 1.96 * se_lr_pi), "rho": rho, "b_pi": res.params["infl"], "b_y": res.params["y_gap"],
            "lr_pi": lr_pi, "lr_pi_se": se_lr_pi, "lr_y": lr_y, "r2": res.rsquared,
            "half_life_q": float(np.log(0.5) / np.log(rho)), "result": res}


def inversion_episodes(df: pd.DataFrame, min_months=2):
    """Runs of >= min_months consecutive months with a negative 10y-2y monthly average."""
    s = df["slope"].dropna()
    neg = s < 0
    runs, start = [], None
    for dt, flag in neg.items():
        if flag and start is None:
            start = dt
        elif not flag and start is not None:
            runs.append((start, prev))
            start = None
        prev = dt
    if start is not None:
        runs.append((start, prev))
    runs = [(a, b) for a, b in runs if (b.year - a.year) * 12 + b.month - a.month + 1 >= min_months]
    # merge runs separated by less than 12 months (same episode)
    merged = []
    for a, b in runs:
        if merged and (a.year - merged[-1][1].year) * 12 + a.month - merged[-1][1].month < 12:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    rows = []
    peaks = pd.to_datetime(NBER_PEAKS)
    for a, b in merged:
        nxt = [p for p in peaks if p >= a]
        lead = None
        if nxt and (nxt[0].year - a.year) * 12 + nxt[0].month - a.month <= 36:
            lead = (nxt[0].year - a.year) * 12 + nxt[0].month - a.month
        rows.append({"start": a.strftime("%Y-%m"), "end": b.strftime("%Y-%m"),
                     "min_slope": s.loc[a:b].min(),
                     "next_recession": nxt[0].strftime("%Y-%m") if lead is not None else None,
                     "lead_months": lead})
    return pd.DataFrame(rows)


def two_year_predicts_path(df: pd.DataFrame, start="1990-01-01", horizon=12):
    """Does the 2y-minus-fed-funds spread predict the change in fed funds over the next `horizon` months?"""
    s = df.loc[start:, ["ff", "y2"]].dropna()
    s["spread"] = s["y2"] - s["ff"]
    s["fwd_change"] = s["ff"].shift(-horizon) - s["ff"]
    s = s.dropna()
    X = sm.add_constant(s[["spread"]])
    res = sm.OLS(s["fwd_change"], X).fit(cov_type="HAC", cov_kwds={"maxlags": horizon})
    hit = (np.sign(s["spread"]) == np.sign(s["fwd_change"])).mean()
    return {"n": int(res.nobs), "beta": res.params["spread"], "beta_se": res.bse["spread"],
            "r2": res.rsquared, "corr": s["spread"].corr(s["fwd_change"]), "direction_hit": hit}


def sahm_indicator(df: pd.DataFrame) -> pd.Series:
    """Sahm rule: 3-month average unemployment minus its low over the prior 12 months."""
    u3 = df["u"].rolling(3).mean()
    return u3 - u3.shift(1).rolling(12).min()


def two_year_out_of_sample(df: pd.DataFrame, split="2008-01-01", start="1990-01-01", horizon=12):
    """Fit the spread regression only on outcomes known before `split` (training window ends
    horizon+1 months earlier so no training outcome overlaps the test period), then forecast after it.
    OOS R^2 is measured against the training-sample mean change."""
    s = df.loc[start:, ["ff", "y2"]].dropna()
    s["spread"] = s["y2"] - s["ff"]
    s["fwd_change"] = s["ff"].shift(-horizon) - s["ff"]
    s = s.dropna()
    train = s[: pd.Timestamp(split) - pd.DateOffset(months=horizon + 1)]
    test = s[split:]
    res = sm.OLS(train["fwd_change"], sm.add_constant(train[["spread"]])).fit()
    pred = res.params["const"] + res.params["spread"] * test["spread"]
    oos_r2 = 1 - ((test["fwd_change"] - pred) ** 2).sum() / ((test["fwd_change"] - train["fwd_change"].mean()) ** 2).sum()
    moved = test["fwd_change"] != 0
    hit = (np.sign(test["spread"][moved]) == np.sign(test["fwd_change"][moved])).mean()
    return {"split": split, "train_n": len(train), "test_n": len(test), "beta_train": res.params["spread"],
            "oos_r2": oos_r2, "direction_hit_when_rates_moved": hit}
