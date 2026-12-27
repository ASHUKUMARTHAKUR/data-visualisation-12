import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = Path("data/raw")
PROC = Path("data/processed")
CHARTS = Path("outputs/charts")
CHARTS.mkdir(parents=True, exist_ok=True)

print("Loading cleaned trips & auxiliary files...")
df = pd.read_parquet(PROC / "trips_clean.parquet")
with open(RAW / "zones.json", encoding="utf-8") as f:
    zones_raw = json.load(f)
zones_df = pd.json_normalize(zones_raw)
zone_to_district = dict(zip(zones_df["zone_id"], zones_df["district"]))

with open(RAW / "drivers.json", encoding="utf-8") as f:
    drivers_raw = json.load(f)
drivers_ratings = pd.json_normalize(
    drivers_raw,
    record_path="ratings",
    meta=["driver_id", ["vehicle", "type"], ["vehicle", "year"], "home_zone"],
)

weather = pd.read_excel(RAW / "weather_events.xlsx", sheet_name="Weather")
weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
events = pd.read_excel(RAW / "weather_events.xlsx", sheet_name="Events")
events["date"] = pd.to_datetime(events["date"]).dt.normalize()
events["zone_id"] = events["zone_id"].astype(str).str.strip()

surge = pd.read_csv(RAW / "surge_model.csv")

# Helper series (pairwise deletion, no imputation)
pickup_year = df["pickup_time"].dt.year
pickup_month = df["pickup_time"].dt.month
pickup_hour = df["pickup_time"].dt.hour
pickup_dow = df["pickup_time"].dt.dayofweek  # Mon=0 .. Sun=6
pickup_day_name = df["pickup_time"].dt.day_name()
pickup_date = df["pickup_time"].dt.normalize()
zone_str = df["zone_id"].astype("string")
district_s = zone_str.map(zone_to_district)

unmapped_z = zone_str.notna() & district_s.isna()
if unmapped_z.any():
    print(f"[WARN] {int(unmapped_z.sum()):,} trips have unmapped zone_id: {zone_str[unmapped_z].unique().tolist()[:5]}")

answers = {}

# Q01
answers["Q01"] = int(len(df))

# Q02
answers["Q02"] = int((pickup_year == 2023).sum())

# Q03: district with highest mean fare
dist_fare = df.loc[district_s.notna() & df["fare"].notna(), "fare"].groupby(district_s[district_s.notna() & df["fare"].notna()]).mean().sort_values(ascending=False)
print("\n[Check Q03] Mean fare by district:\n", dist_fare.round(4).to_string())
answers["Q03"] = str(dist_fare.index[0])

# Q04: district with most trips
dist_cnt = district_s.value_counts().sort_values(ascending=False)
print("\n[Check Q04] Trips by district:\n", dist_cnt.to_string())
answers["Q04"] = str(dist_cnt.index[0])

# Q05: mean fare of Card trips
answers["Q05"] = round(float(df.loc[df["payment_type"] == "Card", "fare"].mean()), 6)

# Q06: median distance_km
answers["Q06"] = round(float(df["distance_km"].median()), 6)

# Q07: sample std (ddof=1) of fare
answers["Q07"] = round(float(df["fare"].std(ddof=1)), 6)

# Q08: skewness of fare (pandas .skew())
answers["Q08"] = round(float(df["fare"].skew()), 6)

# Q09: fare outliers under 1.5 * IQR rule
fare_nn = df["fare"].dropna()
q1 = fare_nn.quantile(0.25)
q3 = fare_nn.quantile(0.75)
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
answers["Q09"] = int(((fare_nn < low) | (fare_nn > high)).sum())
print(f"\n[Check Q09] Q1={q1:.4f}, Q3={q3:.4f}, IQR={iqr:.4f}, fences=[{low:.4f}, {high:.4f}], outliers={answers['Q09']:,}")

# Q10: Pearson corr(fare, distance_km)
m10 = df["fare"].notna() & df["distance_km"].notna()
answers["Q10"] = round(float(df.loc[m10, "fare"].corr(df.loc[m10, "distance_km"], method="pearson")), 6)

# Q11: Spearman corr(fare, duration_calc_min)
m11 = df["fare"].notna() & df["duration_calc_min"].notna()
answers["Q11"] = round(float(df.loc[m11, "fare"].corr(df.loc[m11, "duration_calc_min"], method="spearman")), 6)

# Q12: Covariance(distance_km, duration_calc_min)
m12 = df["distance_km"].notna() & df["duration_calc_min"].notna()
answers["Q12"] = round(float(df.loc[m12, "distance_km"].cov(df.loc[m12, "duration_calc_min"])), 6)

# Q13 & Q14: OLS fare (y) on distance_km (x)
x = df.loc[m10, "distance_km"].to_numpy(dtype=np.float64)
y = df.loc[m10, "fare"].to_numpy(dtype=np.float64)
xm = x.mean()
ym = y.mean()
dx = x - xm
slope = float(np.dot(dx, y - ym) / np.dot(dx, dx))
intercept = float(ym - slope * xm)
answers["Q13"] = round(slope, 6)
answers["Q14"] = round(intercept, 6)

# Q15: weekdays (Mon-Fri), pickup hour (0-23) with most trips
wd_hour = pickup_hour[(pickup_dow < 5) & pickup_hour.notna()].astype(int).value_counts()
print("\n[Check Q15] Top 5 weekday hours:\n", wd_hour.head(5).to_string())
answers["Q15"] = int(wd_hour.index[0])

# Q16: weekday with most trips (full English name)
wd_cnt = pickup_day_name.value_counts()
print("\n[Check Q16] Trips by weekday:\n", wd_cnt.to_string())
answers["Q16"] = str(wd_cnt.index[0])

# Q17: in 2024, month (1-12) with most trips
m2024 = pickup_month[pickup_year == 2024].dropna().astype(int).value_counts()
print("\n[Check Q17] Top 5 months in 2024:\n", m2024.head(5).to_string())
answers["Q17"] = int(m2024.index[0])

# Q18 & Q19: mean trips per day on rain_mm > 10 and rain_mm == 0 (2022-2024 weather sheet days)
daily = pickup_date.value_counts().rename("trips").reset_index()
daily.columns = ["date", "trips"]
w_merged = weather.merge(daily, on="date", how="left")
w_merged["trips"] = w_merged["trips"].fillna(0.0)
rain_gt10 = w_merged.loc[w_merged["rain_mm"] > 10, "trips"]
rain_eq0 = w_merged.loc[w_merged["rain_mm"] == 0, "trips"]
print(f"\n[Check Q18/Q19] rain>10 days={len(rain_gt10)}, rain==0 days={len(rain_eq0)}, zero-trip days={int((w_merged['trips'] == 0).sum())}")
answers["Q18"] = round(float(rain_gt10.mean()), 6)
answers["Q19"] = round(float(rain_eq0.mean()), 6)

# Q20: trips starting in a zone on a date with an event in that same zone
dup_ev = int(events.duplicated(subset=["date", "zone_id"]).sum())
ev_keys = events[["date", "zone_id"]].drop_duplicates().assign(ev=1)
ev_keys_nostrike = events.loc[events["event_type"].str.lower() != "strike", ["date", "zone_id"]].drop_duplicates().assign(ev=1)
valid_tz = pickup_date.notna() & zone_str.notna()
tz_df = pd.DataFrame({"date": pickup_date[valid_tz], "zone_id": zone_str[valid_tz].astype(str)})
q20_all = int(len(tz_df.merge(ev_keys, on=["date", "zone_id"], how="inner")))
q20_nostrike = int(len(tz_df.merge(ev_keys_nostrike, on=["date", "zone_id"], how="inner")))
print(f"\n[Check Q20] duplicate (date,zone) in Events={dup_ev} | all events={q20_all:,} | excl Strike={q20_nostrike:,}")
answers["Q20"] = q20_all

# Q21 & Q22: drivers.json monthly ratings
print(f"\n[Check Q21/Q22] ratings rows={len(drivers_ratings):,}, null ratings={int(drivers_ratings['rating'].isna().sum())}")
answers["Q21"] = round(float(drivers_ratings["rating"].mean()), 6)
vtype_mean = drivers_ratings.groupby("vehicle.type")["rating"].mean().sort_values(ascending=False)
vtype_driver_mean = (
    drivers_ratings.groupby(["driver_id", "vehicle.type"])["rating"].mean()
    .groupby("vehicle.type").mean().sort_values(ascending=False)
)
print("[Check Q22] Mean monthly rating by vehicle.type:\n", vtype_mean.round(6).to_string())
print("[Check Q22] Mean-of-driver-means by vehicle.type:\n", vtype_driver_mean.round(6).to_string())
answers["Q22"] = str(vtype_mean.index[0])

# Q23: drivers with > 1000 trips
drv_cnt = df["driver_id"].value_counts()
answers["Q23"] = int((drv_cnt > 1000).sum())
print(f"\n[Check Q23] drivers >1000: {answers['Q23']:,}, ==1000: {int((drv_cnt == 1000).sum()):,}, max trips: {int(drv_cnt.max()):,}")

# Q24: median computed trip duration (minutes)
answers["Q24"] = round(float(df["duration_calc_min"].median()), 6)

# Q25: mean speed (km/h) where distance_km and duration present and duration > 0
m25 = df["distance_km"].notna() & df["duration_calc_min"].notna() & (df["duration_calc_min"] > 0)
speed = df.loc[m25, "distance_km"] / (df.loc[m25, "duration_calc_min"] / 60.0)
print(f"\n[Check Q25] n={int(m25.sum()):,}, speed min={speed.min():.4f}, median={speed.median():.4f}, max={speed.max():.4f}, mean={speed.mean():.6f}")
answers["Q25"] = round(float(speed.mean()), 6)

# Q26: fraction of known payment_type trips that are Wallet
pay_known = df["payment_type"].dropna()
answers["Q26"] = round(float((pay_known == "Wallet").mean()), 6)

# Q27: pickup hour (0-23) with highest mean fare
hf = df.loc[pickup_hour.notna() & df["fare"].notna(), "fare"].groupby(pickup_hour[pickup_hour.notna() & df["fare"].notna()].astype(int)).mean().sort_values(ascending=False)
print("\n[Check Q27] Top 5 pickup hours by mean fare:\n", hf.head(5).round(4).to_string())
answers["Q27"] = int(hf.index[0])

# Q28: percent growth in trips from 2023 to 2024
n2023 = int((pickup_year == 2023).sum())
n2024 = int((pickup_year == 2024).sum())
answers["Q28"] = round((n2024 - n2023) / n2023 * 100.0, 6)
print(f"\n[Check Q28] n2023={n2023:,}, n2024={n2024:,}, growth%={answers['Q28']:.6f}")

# Q29: bad GPS count
answers["Q29"] = int(df["bad_gps"].sum())

# Q30: zone_id with highest mean fare
zf = df.loc[zone_str.notna() & df["fare"].notna(), "fare"].groupby(zone_str[zone_str.notna() & df["fare"].notna()].astype(str)).mean().sort_values(ascending=False)
print("\n[Check Q30] Top 5 zones by mean fare:\n", zf.head(5).round(4).to_string())
answers["Q30"] = str(zf.index[0])

# Q31-Q40: surge_model.csv ONLY
yt = surge["is_surge"].to_numpy(dtype=int)
ys = surge["score"].to_numpy(dtype=float)
yp = (ys >= 0.5).astype(int)

tn = int(((yp == 0) & (yt == 0)).sum())
fp = int(((yp == 1) & (yt == 0)).sum())
fn = int(((yp == 0) & (yt == 1)).sum())
tp = int(((yp == 1) & (yt == 1)).sum())
recall = tp / (tp + fn)
precision = tp / (tp + fp)
f1 = 2 * precision * recall / (precision + recall)

answers["Q31"] = tn
answers["Q32"] = fp
answers["Q33"] = fn
answers["Q34"] = tp
answers["Q35"] = round(float(recall), 6)
answers["Q36"] = round(float(precision), 6)
answers["Q37"] = round(float(f1), 6)

# Q38: threshold in {0.01, ..., 0.99} minimizing 8*FN + 1*FP (ties -> smallest)
costs = []
for k in range(1, 100):
    t = round(k / 100.0, 2)
    pk = (ys >= t)
    fp_k = int(((pk == 1) & (yt == 0)).sum())
    fn_k = int(((pk == 0) & (yt == 1)).sum())
    costs.append((8 * fn_k + fp_k, t, fn_k, fp_k))
costs_sorted = sorted(costs, key=lambda r: (r[0], r[1]))
print("\n[Check Q38] Top 5 lowest-cost thresholds (cost, t, FN, FP):")
for row in costs_sorted[:5]:
    print(" ", row)
answers["Q38"] = costs_sorted[0][1]

# Q39: district with highest FNR at threshold 0.5
surge["district"] = surge["zone_id"].map(zone_to_district)
surge["pred"] = yp
if surge["district"].isna().any():
    print("[WARN] Unmapped zones in surge_model.csv:", int(surge["district"].isna().sum()))
grp = surge.groupby("district").apply(
    lambda g: pd.Series({
        "TP": int(((g["pred"] == 1) & (g["is_surge"] == 1)).sum()),
        "FN": int(((g["pred"] == 0) & (g["is_surge"] == 1)).sum()),
    }),
    include_groups=False,
)
grp["FNR"] = grp["FN"] / (grp["FN"] + grp["TP"])
grp = grp.sort_values("FNR", ascending=False)
print("\n[Check Q39] Surge FNR by district:\n", grp.round(6).to_string())
answers["Q39"] = str(grp.index[0])

# Q40: ROC AUC
answers["Q40"] = round(float(roc_auc_score(yt, ys)), 6)

# Save answers
out_rows = [{"id": f"Q{i:02d}", "value": answers[f"Q{i:02d}"]} for i in range(1, 41)]
ans_df = pd.DataFrame(out_rows)
ans_df.to_csv(PROC / "part_a_answers.csv", index=False)

print("\n=== PART A ANSWERS (Q01-Q40) ===")
print(ans_df.to_string(index=False))

# Surge diagnostic chart
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
cm = np.array([[tn, fp], [fn, tp]])
axes[0].imshow(cm, cmap="Blues")
axes[0].set_xticks([0, 1], ["Pred 0", "Pred 1"])
axes[0].set_yticks([0, 1], ["True 0", "True 1"])
axes[0].set_title("Surge Confusion Matrix (t=0.5)")
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black", fontsize=11)

axes[1].bar(grp.index, grp["FNR"])
axes[1].set_title("False-Negative Rate by District (t=0.5)")
axes[1].set_ylabel("FNR = FN / (FN + TP)")
axes[1].tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig(CHARTS / "02_surge_confusion_and_fnr.png", dpi=130)
plt.close(fig)

print("\nDONE 02_part_a_questions.py")
