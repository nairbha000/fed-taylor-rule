"""Run every analysis, write output/results.json and charts/*.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from fedrule.data import load_monthly
from fedrule import analysis as A
from fedrule.rules import taylor_1993

ROOT = Path(__file__).resolve().parent
(ROOT / "charts").mkdir(exist_ok=True)
(ROOT / "output").mkdir(exist_ok=True)

INK, MUTED, BLUE, ORANGE, GRID = "#1f2328", "#6e7781", "#2f6fb0", "#d9822b", "#e6e8eb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID})


def shade_recessions(ax, start="1990-01-01"):
    for p, t in zip(A.NBER_PEAKS, A.NBER_TROUGHS):
        if pd.Timestamp(t) >= pd.Timestamp(start):
            ax.axvspan(pd.Timestamp(p), pd.Timestamp(t), color=GRID, zorder=0)


def main():
    df = A.add_rules(load_monthly())
    s = df.loc["1990":].dropna(subset=["taylor"])
    ep = A.episode_table(df)
    rf = A.reaction_function(df)
    inv = A.inversion_episodes(df)
    path = A.two_year_predicts_path(df)
    oos = A.two_year_out_of_sample(df)
    sahm = A.sahm_indicator(df)
    last = s.iloc[-1]

    results = {
        "data_end": {"policy_inputs": s.index[-1].strftime("%Y-%m"),
                     "yields": df["y2"].dropna().index[-1].strftime("%Y-%m")},
        "latest": {"ff": last.ff, "core_pce_yoy": round(last.infl, 2), "u": last.u,
                   "u_star": round(last.u_star, 2), "taylor": round(last.taylor, 2),
                   "balanced": round(last.balanced, 2), "dev": round(last.dev, 2),
                   "taylor_by_r_star": {str(r): round(float(taylor_1993(last.infl, last.y_gap, r_star=r)), 2)
                                        for r in (0.5, 1.0, 2.0)}},
        "months_more_than_2pts_below_rule": int((s.dev < -2).sum()), "months_total": len(s),
        "episodes": ep.round(2).reset_index().to_dict(orient="records"),
        "reaction_function_1990_2008": {k: ([round(float(x), 3) for x in v] if isinstance(v, tuple) else round(float(v), 3))
                                        for k, v in rf.items() if k != "result"},
        "inversions": inv.round(2).to_dict(orient="records"),
        "two_year_predicts_12m_ff_change": {k: round(float(v), 3) for k, v in path.items()},
        "two_year_out_of_sample": {k: (v if isinstance(v, str) else round(float(v), 3)) for k, v in oos.items()},
        "sahm_max_after_2022_inversion": round(float(sahm["2022-07":].max()), 2),
        "unemployment_range_after_2022_inversion": [float(df.loc["2022-07":, "u"].min()),
                                                    float(df.loc["2022-07":, "u"].max())],
    }
    (ROOT / "output" / "results.json").write_text(json.dumps(results, indent=2, default=str))

    # 1. Fed funds vs rules
    fig, ax = plt.subplots(figsize=(10, 4.8))
    shade_recessions(ax)
    ax.plot(s.index, s.taylor, color=ORANGE, lw=2, label="Taylor (1993) rule")
    ax.plot(s.index, s.balanced, color=ORANGE, lw=1, ls="--", label="Balanced-approach rule")
    ax.plot(s.index, s.ff, color=BLUE, lw=2, label="Effective fed funds rate")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("Percent")
    ax.set_title("Fed funds rate vs. Taylor-type rules, 1990–2026 (r* = 2%, core PCE, CBO slack)", loc="left", color=INK)
    ax.set_ylim(-8, 12)
    ax.text(pd.Timestamp("2020-06-01"), -7.6, "2020 rule rates fall below −8 (off scale)", fontsize=8, color=MUTED)
    ax.legend(frameon=False, loc="lower left")
    ax.annotate("2022: 9.9 pts below\nthe Taylor rule", xy=(pd.Timestamp("2022-03-01"), 9.9),
                xytext=(pd.Timestamp("2012-06-01"), 9.0), color=INK, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    fig.tight_layout(); fig.savefig(ROOT / "charts" / "ff_vs_rules.png", dpi=150); plt.close(fig)

    # 2. Deviation
    fig, ax = plt.subplots(figsize=(10, 3.8))
    shade_recessions(ax)
    ax.bar(s.index, s.dev, width=25, color=[BLUE if v >= 0 else ORANGE for v in s.dev])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("Fed funds minus rule (pts)")
    ax.set_title("Policy stance vs. the Taylor rule (below zero = looser than the rule)", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(ROOT / "charts" / "deviation.png", dpi=150); plt.close(fig)

    # 3. Yield curve
    y = df.loc["1977":, "slope"].dropna()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    shade_recessions(ax, "1977-01-01")
    ax.plot(y.index, y, color=BLUE, lw=1.5)
    ax.fill_between(y.index, y, 0, where=y < 0, color=ORANGE, alpha=0.6, label="Inverted")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("10y minus 2y (pts)")
    ax.set_title("2s10s Treasury slope with NBER recessions shaded", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(ROOT / "charts" / "yield_curve.png", dpi=150); plt.close(fig)

    # 4. 2y-FF spread vs next-12m change
    p = df.loc["1990":, ["ff", "y2"]].dropna()
    p["spread"] = p.y2 - p.ff
    p["fwd"] = p.ff.shift(-12) - p.ff
    p = p.dropna()
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.scatter(p.spread, p.fwd, s=10, color=BLUE, alpha=0.5)
    xs = pd.Series([p.spread.min(), p.spread.max()])
    ax.plot(xs, path["beta"] * xs + (p.fwd.mean() - path["beta"] * p.spread.mean()), color=ORANGE, lw=2)
    ax.axhline(0, color=MUTED, lw=0.8); ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("2y yield minus fed funds (pts)")
    ax.set_ylabel("Change in fed funds, next 12 months (pts)")
    ax.set_title(f"The 2-year yield prices the policy path (R² {path['r2']:.2f})", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(ROOT / "charts" / "two_year_path.png", dpi=150); plt.close(fig)

    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
