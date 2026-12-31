"""Step 5. Forecast next month's number of complaints."""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import DATA, REPORTS
from tracking import log_run

warnings.filterwarnings("ignore")
TEST_MONTHS = 12


def load_series():
    v = pd.read_csv(DATA / "volume.csv", parse_dates=["month"])
    s = v.groupby("month")["complaints"].sum().asfreq("MS").loc["2018-01":"2026-07"]   # August 2026 is not complete
    # January 2025: one mass campaign about money transfers tripled the number for a single month.
    # Replace it with the middle of its neighbours, so that it does not bend the forecast.
    s.loc["2025-01-01"] = (s.loc["2024-12-01"] + s.loc["2025-02-01"]) / 2
    return s.astype(float)


# Every method gets the past and returns next month's value.
# The two statistical models work on logs, because the swings grow with the level.
def naive(past):
    return past.iloc[-1]


def seasonal_naive(past):
    return past.iloc[-12]


def moving_average(past):
    return past.iloc[-3:].mean()


def holt_winters(past, steps=1):
    fit = ExponentialSmoothing(np.log(past), trend="add", damped_trend=True, seasonal="add", seasonal_periods=12).fit()
    out = np.exp(fit.forecast(steps))
    return out.iloc[0] if steps == 1 else out


def sarima(past, steps=1):
    fit = SARIMAX(np.log(past), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    out = np.exp(fit.forecast(steps))
    return out.iloc[0] if steps == 1 else out


METHODS = {f.__name__: f for f in (naive, seasonal_naive, moving_average, holt_winters, sarima)}


def main():
    s = load_series()
    actual = s.iloc[-TEST_MONTHS:]
    # walk forward: for each test month, use only the months before it
    preds = pd.DataFrame({name: [f(s[:month].iloc[:-1]) for month in actual.index] for name, f in METHODS.items()},
                         index=actual.index)
    result = {}
    for name in METHODS:
        err = (preds[name] - actual).abs()
        result[name] = {"mae": round(err.mean()), "mape": round((err / actual).mean() * 100, 1)}
        log_run("forecast", name, {"method": name, "test_months": TEST_MONTHS}, result[name])
        print(f"{name:15s} MAE {result[name]['mae']:6d}   MAPE {result[name]['mape']}%")
    best = min(result, key=lambda n: result[n]["mae"])
    error = (preds[best] - actual).abs().max() / actual.mean()
    nxt = METHODS[best](s)
    summary = {"best": best, "next_month": "2026-08", "forecast": round(nxt),
               "low": round(nxt * (1 - error)), "high": round(nxt * (1 + error)), "scores": result}
    print("best:", best, "| forecast for August 2026:", summary["forecast"], f"({summary['low']} to {summary['high']})")
    (REPORTS / "forecast.json").write_text(json.dumps(summary, indent=2))
    out = pd.DataFrame({"actual": s, "forecast": preds[best]})
    out.index.name = "month"
    out.to_csv(REPORTS / "forecast.csv")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(s["2023":], color="#1d2733", label="actual")
    ax.plot(preds[best], "--", color="#d1495b", label=f"forecast one month ahead ({best})")
    ax.set_ylabel("complaints per month"); ax.set_title("Complaints keep growing, and the forecast follows"); ax.legend()
    fig.tight_layout(); fig.savefig(REPORTS / "forecast.png", dpi=150)


if __name__ == "__main__":
    main()
