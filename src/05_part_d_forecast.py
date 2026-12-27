import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = Path("data/raw")
PROC = Path("data/processed")
CHARTS = Path("outputs/charts")
CHARTS.mkdir(parents=True, exist_ok=True)

def part_d_score(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = yt > 0
    rel_err = np.abs(yp[mask] - yt[mask]) / yt[mask]
    return float(np.clip(1.0 - rel_err / 0.30, 0.0, 1.0).mean())

def build_panel():
    df = pd.read_parquet(PROC / "trips_clean.parquet", columns=["pickup_time", "zone_id", "bad_gps"])
    df["date"] = df["pickup_time"].dt.normalize()
    df["zone_id"] = df["zone_id"].astype("string")

    n_all_z = int(df["zone_id"].notna().sum())
    n_good_z = int((df["zone_id"].notna() & (~df["bad_gps"])).sum())
    print(f"Trips with zone_id: all={n_all_z:,}, non-bad_gps={n_good_z:,} (bad share={(1 - n_good_z / n_all_z) * 100:.2f}%)")

    valid = df.loc[df["zone_id"].notna() & df["date"].notna(), ["date", "zone_id"]]
    print(f"Trip date range: {valid['date'].min().date()} to {valid['date'].max().date()}")
    counts = valid.groupby(["date", "zone_id"]).size().rename("trips").reset_index()

    zones = sorted([z["zone_id"] for z in json.load(open(RAW / "zones.json", encoding="utf-8"))])
    all_dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    grid = pd.MultiIndex.from_product([all_dates, zones], names=["date", "zone_id"]).to_frame(index=False)
    panel = grid.merge(counts, on=["date", "zone_id"], how="left")
    panel["trips"] = panel["trips"].fillna(0.0).astype(np.float64)

    weather = pd.read_excel(RAW / "weather_events.xlsx", sheet_name="Weather")
    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
    panel = panel.merge(weather[["date", "temp_c", "rain_mm"]], on="date", how="left")

    events = pd.read_excel(RAW / "weather_events.xlsx", sheet_name="Events")
    events["date"] = pd.to_datetime(events["date"]).dt.normalize()
    events["zone_id"] = events["zone_id"].astype(str).str.strip()
    events["is_strike"] = (events["event_type"].str.lower() == "strike").astype(int)
    events["is_nonstrike"] = (events["event_type"].str.lower() != "strike").astype(int)
    ev_agg = events.groupby(["date", "zone_id"], as_index=False).agg(
        has_event=("event_type", "size"),
        is_strike=("is_strike", "max"),
        is_nonstrike=("is_nonstrike", "max"),
        attendance=("attendance", "sum"),
    )
    ev_agg["has_event"] = (ev_agg["has_event"] > 0).astype(int)
    panel = panel.merge(ev_agg, on=["date", "zone_id"], how="left")
    for c in ["has_event", "is_strike", "is_nonstrike", "attendance"]:
        panel[c] = panel[c].fillna(0.0)

    def add_cal(d):
        d = d.copy()
        d["dow"] = d["date"].dt.day_of_week
        d["month"] = d["date"].dt.month
        d["year"] = d["date"].dt.year
        d["day_idx"] = (d["date"] - pd.Timestamp("2022-01-01")).dt.days.astype(np.float64)
        doy = d["date"].dt.day_of_year.astype(np.float64)
        d["sin1"] = np.sin(2 * np.pi * doy / 365.25)
        d["cos1"] = np.cos(2 * np.pi * doy / 365.25)
        d["sin2"] = np.sin(4 * np.pi * doy / 365.25)
        d["cos2"] = np.cos(4 * np.pi * doy / 365.25)
        d["zw"] = d["zone_id"].astype(str) + "_" + d["dow"].astype(str)
        d["zm"] = d["zone_id"].astype(str) + "_" + d["month"].astype(str)
        d["log_att"] = np.log1p(d["attendance"]) if "attendance" in d.columns else 0.0
        d["is_rain"] = (d["rain_mm"] > 0).astype(np.float64) if "rain_mm" in d.columns else 0.0
        return d

    return add_cal(panel), zones, add_cal

panel, zones, add_cal = build_panel()

jan_rain = panel.loc[panel["month"] == 1, ["date", "rain_mm"]].drop_duplicates()["rain_mm"].mean()
print(f"Historical Jan mean rain_mm: {jan_rain:.3f}")
for yr in [2022, 2023, 2024]:
    tot = panel.loc[panel["year"] == yr, "trips"].sum()
    j1 = panel.loc[panel["date"] == f"{yr}-01-01", "trips"].sum()
    j2 = panel.loc[panel["date"] == f"{yr}-01-02", "trips"].sum()
    print(f"  Year {yr}: total_trips={tot:,.0f} | Jan1={j1:,.0f}, Jan2={j2:,.0f}")

def fit_predict_models(train_df: pd.DataFrame, future_dates: pd.DatetimeIndex, zones_list):
    max_date = train_df["date"].max()
    fut = pd.MultiIndex.from_product([future_dates, zones_list], names=["date", "zone_id"]).to_frame(index=False)

    target_month = int(future_dates[0].month)
    m_rain = train_df.loc[train_df["month"] == target_month, ["date", "rain_mm"]].drop_duplicates()["rain_mm"].mean()
    m_temp = train_df.loc[train_df["month"] == target_month, ["date", "temp_c"]].drop_duplicates()["temp_c"].mean()
    fut["rain_mm"] = float(m_rain if np.isfinite(m_rain) else 0.0)
    fut["temp_c"] = float(m_temp if np.isfinite(m_temp) else 22.0)
    fut["has_event"] = 0.0
    fut["is_strike"] = 0.0
    fut["is_nonstrike"] = 0.0
    fut["attendance"] = 0.0

    fut = add_cal(fut)
    fut["is_rain"] = float((train_df.loc[train_df["month"] == target_month, "rain_mm"] > 0).mean())

    preds = {}

    # M1: Recent 4 weeks zone x weekday mean
    t4 = train_df[train_df["date"] >= (max_date - pd.Timedelta(days=27))]
    p1 = t4.groupby(["zone_id", "dow"])["trips"].mean().rename("p")
    preds["M1_recent_4w_zw"] = fut.merge(p1, on=["zone_id", "dow"], how="left")["p"].fillna(t4["trips"].mean()).to_numpy()

    # M2: Recent 8 weeks zone x weekday mean
    t8 = train_df[train_df["date"] >= (max_date - pd.Timedelta(days=55))]
    p2 = t8.groupby(["zone_id", "dow"])["trips"].mean().rename("p")
    preds["M2_recent_8w_zw"] = fut.merge(p2, on=["zone_id", "dow"], how="left")["p"].fillna(t8["trips"].mean()).to_numpy()

    # M3: Recent 8 weeks excluding events and heavy rain (>10mm)
    t8c = t8[(t8["has_event"] == 0) & (t8["rain_mm"] <= 10)]
    p3 = t8c.groupby(["zone_id", "dow"])["trips"].mean().rename("p")
    m3_df = fut[["zone_id", "dow"]].merge(p3, on=["zone_id", "dow"], how="left").merge(p2.rename("p2"), on=["zone_id", "dow"], how="left")
    preds["M3_recent_8w_clean_zw"] = m3_df["p"].fillna(m3_df["p2"]).fillna(t8["trips"].mean()).to_numpy()

    # M4: Same month 1 year ago (zone x dow) scaled by recent 60-day YoY ratio
    prev_start = future_dates[0] - pd.DateOffset(years=1)
    prev_month_df = train_df[(train_df["year"] == prev_start.year) & (train_df["month"] == prev_start.month) & (train_df["has_event"] == 0)]
    ref_end = max_date
    ref_cur = train_df[(train_df["date"] >= ref_end - pd.Timedelta(days=59)) & (train_df["date"] <= ref_end) & (train_df["has_event"] == 0)]
    ref_ly = train_df[(train_df["date"] >= ref_end - pd.Timedelta(days=59) - pd.DateOffset(years=1)) & (train_df["date"] <= ref_end - pd.DateOffset(years=1)) & (train_df["has_event"] == 0)]
    if len(prev_month_df) > 0 and len(ref_ly) > 0:
        global_yoy = ref_cur["trips"].sum() / ref_ly["trips"].sum()
        z_cur = ref_cur.groupby("zone_id")["trips"].mean()
        z_ly = ref_ly.groupby("zone_id")["trips"].mean()
        z_yoy = (0.5 * (z_cur / z_ly).fillna(global_yoy) + 0.5 * global_yoy)
        base_m = prev_month_df.groupby(["zone_id", "dow"])["trips"].mean().rename("p").reset_index()
        base_m["p"] = base_m["p"] * base_m["zone_id"].map(z_yoy).fillna(global_yoy)
        preds["M4_yoy_month_zw"] = fut.merge(base_m, on=["zone_id", "dow"], how="left")["p"].fillna(pd.Series(preds["M3_recent_8w_clean_zw"], index=fut.index)).to_numpy()

    # M5: Ridge log-linear with month + zw + trend + weather + events
    cat_cols_m = ["zone_id", "dow", "month", "zw"]
    num_cols = ["day_idx", "rain_mm", "is_rain", "has_event", "is_strike", "is_nonstrike", "log_att"]
    y_train_log = np.log1p(train_df["trips"].to_numpy())

    pre5 = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols_m),
        ("num", StandardScaler(), num_cols),
    ])
    m5 = Pipeline([("pre", pre5), ("reg", Ridge(alpha=1.0))])
    m5.fit(train_df[cat_cols_m + num_cols], y_train_log)
    preds["M5_ridge_log_month"] = np.clip(np.expm1(m5.predict(fut[cat_cols_m + num_cols])), 0, None)

    # M6: Ridge log-linear with Fourier seasonality + zw + trend + weather + events
    cat_cols_f = ["zone_id", "dow", "zw"]
    num_cols_f = num_cols + ["sin1", "cos1", "sin2", "cos2"]
    pre6 = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols_f),
        ("num", StandardScaler(), num_cols_f),
    ])
    m6 = Pipeline([("pre", pre6), ("reg", Ridge(alpha=1.0))])
    m6.fit(train_df[cat_cols_f + num_cols_f], y_train_log)
    preds["M6_ridge_log_fourier"] = np.clip(np.expm1(m6.predict(fut[cat_cols_f + num_cols_f])), 0, None)

    # M7: Ridge log-linear with zone*month interaction
    cat_cols_zm = ["zone_id", "dow", "month", "zw", "zm"]
    pre7 = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols_zm),
        ("num", StandardScaler(), num_cols),
    ])
    m7 = Pipeline([("pre", pre7), ("reg", Ridge(alpha=5.0))])
    m7.fit(train_df[cat_cols_zm + num_cols], y_train_log)
    preds["M7_ridge_log_zm"] = np.clip(np.expm1(m7.predict(fut[cat_cols_zm + num_cols])), 0, None)

    if "M4_yoy_month_zw" in preds:
        preds["M8_blend_M4_M5"] = 0.5 * preds["M4_yoy_month_zw"] + 0.5 * preds["M5_ridge_log_month"]

    return fut[["date", "zone_id"]], preds

# Backtest 1: Jan 1-14, 2024
bt1_dates = pd.date_range("2024-01-01", "2024-01-14", freq="D")
tr1 = panel[panel["date"] < "2024-01-01"]
te1 = panel[panel["date"].isin(bt1_dates)].sort_values(["date", "zone_id"])
fut1, preds1 = fit_predict_models(tr1, bt1_dates, zones)
assert (fut1["date"].to_numpy() == te1["date"].to_numpy()).all()
assert (fut1["zone_id"].to_numpy() == te1["zone_id"].to_numpy()).all()

# Backtest 2: Dec 1-14, 2024
bt2_dates = pd.date_range("2024-12-01", "2024-12-14", freq="D")
tr2 = panel[panel["date"] < "2024-12-01"]
te2 = panel[panel["date"].isin(bt2_dates)].sort_values(["date", "zone_id"])
fut2, preds2 = fit_predict_models(tr2, bt2_dates, zones)

print("\n=== PART D BACKTEST SCORES (Competition Metric, higher is better, max=1.0) ===")
rows = []
for name in preds1:
    s1 = part_d_score(te1["trips"], preds1[name])
    s2 = part_d_score(te2["trips"], preds2[name])
    mape1 = float((np.abs(preds1[name] - te1["trips"].to_numpy()) / np.maximum(te1["trips"].to_numpy(), 1)).mean() * 100)
    rows.append((name, s1, mape1, s2, (s1 + s2) / 2))
rows_df = pd.DataFrame(rows, columns=["model", "jan2024_score", "jan2024_mape%", "dec2024_score", "avg_score"]).sort_values("jan2024_score", ascending=False)
print(rows_df.round(5).to_string(index=False))

best_model = str(rows_df.iloc[0]["model"])
print(f"\nSelected model (best on Jan 2024 mirror backtest): {best_model}")

target_dates = pd.date_range("2025-01-01", "2025-01-14", freq="D")
fut_final, preds_final = fit_predict_models(panel, target_dates, zones)
y_hat = np.round(preds_final[best_model], 2)

out = pd.DataFrame({
    "id": "F_" + fut_final["zone_id"].astype(str) + "_" + fut_final["date"].dt.strftime("%Y-%m-%d"),
    "value": y_hat,
})
out.to_csv(PROC / "part_d_forecast.csv", index=False)

print(f"\nJan 2025 forecast stats: rows={len(out)}, min={y_hat.min():.2f}, mean={y_hat.mean():.2f}, max={y_hat.max():.2f}, total={y_hat.sum():,.1f}")
daily_tot = panel.groupby("date")["trips"].sum()
fc_daily = fut_final.assign(pred=y_hat).groupby("date")["pred"].sum()
print("\nJan 2025 predicted citywide daily trips:")
print(fc_daily.round(1).to_string())

fig, ax = plt.subplots(figsize=(12, 4.5))
recent_hist = daily_tot[daily_tot.index >= "2024-09-01"]
ax.plot(recent_hist.index, recent_hist.values, label="Actual (Sep-Dec 2024)", linewidth=1.2)
ax.plot(fc_daily.index, fc_daily.values, label=f"Forecast ({best_model})", linewidth=2.0, marker="o", markersize=3)
ax.set_title("Citywide Daily Trips & Jan 1-14, 2025 Forecast")
ax.set_ylabel("Trips / Day")
ax.legend()
plt.tight_layout()
plt.savefig(CHARTS / "03_part_d_daily_trend_and_forecast.png", dpi=130)
plt.close(fig)

print("\nDONE 05_part_d_forecast.py")

