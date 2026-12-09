"""Load FRED CSVs into one monthly panel."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def load_monthly(data_dir: Path = DATA) -> pd.DataFrame:
    """Monthly panel: fed funds, core PCE inflation (YoY %), unemployment, CBO natural rate,
    unemployment gap, and monthly-average 2y/10y Treasury yields."""
    m = pd.read_csv(data_dir / "monthly.csv", parse_dates=["observation_date"], index_col=0)
    q = pd.read_csv(data_dir / "quarterly.csv", parse_dates=["observation_date"], index_col=0)
    d = pd.read_csv(data_dir / "daily.csv", parse_dates=["observation_date"], index_col=0)

    df = m.rename(columns={"FEDFUNDS": "ff", "PCEPILFE": "pce", "UNRATE": "u"})
    df["infl"] = df["pce"].pct_change(12, fill_method=None) * 100
    # CBO natural rate is quarterly: each quarter's value applies to its three months
    nrou = q["NROU"].resample("MS").ffill()
    df["u_star"] = nrou.reindex(df.index).ffill(limit=2)
    df["u_gap"] = df["u"] - df["u_star"]
    # Okun's law: output gap of about -2x the unemployment gap
    df["y_gap"] = -2.0 * df["u_gap"]
    yld = d[["DGS2", "DGS10"]].apply(pd.to_numeric, errors="coerce").resample("MS").mean()
    df = df.join(yld.rename(columns={"DGS2": "y2", "DGS10": "y10"}), how="outer")
    df["slope"] = df["y10"] - df["y2"]
    return df
