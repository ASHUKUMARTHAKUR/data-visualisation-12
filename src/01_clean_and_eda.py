import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = Path("data/raw")
PROC = Path("data/processed")
CHARTS = Path("outputs/charts")
PROC.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)

MISSING_TOKENS = {"", "n/a", "?", "--", "na", "null", "none", "nan"}
PAYMENT_MAP = {
    "cash": "Cash", "csh": "Cash",
    "card": "Card", "crd": "Card", "credit card": "Card",
    "wallet": "Wallet", "wlt": "Wallet", "e-wallet": "Wallet",
}

def clean_missing_str(s: pd.Series) -> pd.Series:
    stripped = s.str.strip()
    is_miss = stripped.str.lower().isin(MISSING_TOKENS)
    return stripped.mask(is_miss, pd.NA)

def parse_mixed_timestamps(s: pd.Series, col_name: str) -> pd.Series:
    s_clean = s.str.strip()
    is_miss = s_clean.str.lower().isin(MISSING_TOKENS)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

    formats = [
        (r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$", "%Y-%m-%d %H:%M:%S"),
        (r"^\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}$", "%d/%m/%Y %H:%M"),
        (r"^[A-Za-z]{3} \d{1,2}, \d{4} \d{1,2}:\d{2} [AP]M$", "%b %d, %Y %I:%M %p"),
        (r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", "%Y-%m-%dT%H:%M:%SZ"),
    ]
    matched_any = pd.Series(False, index=s.index)
    for pattern, fmt in formats:
        m = (~matched_any) & (~is_miss) & s_clean.str.match(pattern, na=False)
        cnt = int(m.sum())
        if cnt > 0:
            parsed = pd.to_datetime(s_clean[m], format=fmt, errors="coerce").astype("datetime64[ns]")
            out.loc[m] = parsed
            matched_any = matched_any | m
            print(f"  {col_name} [{fmt}]: {cnt:,} rows (failed={int(parsed.isna().sum()):,})")

    rem = (~matched_any) & (~is_miss)
    if rem.any():
        print(f"  [WARN] {col_name}: {int(rem.sum()):,} unmatched rows. Samples: {s_clean[rem].unique()[:5].tolist()}")
        fb = pd.to_datetime(s_clean[rem], format="mixed", dayfirst=True, errors="coerce").astype("datetime64[ns]")
        out.loc[rem] = fb

    print(f"  {col_name} total NaT={int(out.isna().sum()):,} (raw missing={int(is_miss.sum()):,})")
    return out

print("1) Reading trips.csv as raw strings...")
df = pd.read_csv(RAW / "trips.csv", dtype=str, keep_default_na=False)
raw_rows = len(df)
print(f"  Raw rows: {raw_rows:,}")

print("2) Rule 1 - Dropping exact duplicate rows...")
df = df.drop_duplicates().reset_index(drop=True)
dedup_rows = len(df)
dup_dropped = raw_rows - dedup_rows
print(f"  After exact dedup: {dedup_rows:,} (dropped={dup_dropped:,})")

df["trip_id"] = df["trip_id"].str.strip()
unique_trip_ids = df["trip_id"].nunique()
print(f"  Unique trip_id after exact dedup: {unique_trip_ids:,} (diff={dedup_rows - unique_trip_ids:,})")

print("3) Rule 2 & 3 - Cleaning strings and payment_type...")
pay_raw_low = df["payment_type"].str.strip().str.lower()
pay_mapped = pay_raw_low.map(PAYMENT_MAP)
unmapped_pay = pay_raw_low[(~pay_raw_low.isin(MISSING_TOKENS)) & pay_mapped.isna()]
if len(unmapped_pay) > 0:
    print(f"  [WARN] Unmapped payment_type values: {unmapped_pay.value_counts().head(10).to_dict()}")
else:
    print("  payment_type: 0 unmapped non-missing values.")
df["payment_type"] = pay_mapped.astype("category")
print("  Cleaned payment_type counts:", df["payment_type"].value_counts(dropna=False).to_dict())

df["zone_id"] = clean_missing_str(df["zone_id"]).astype("category")
df["driver_id"] = clean_missing_str(df["driver_id"]).astype("category")
print(f"  zone_id unique (excl NaN): {df['zone_id'].nunique()} | null: {int(df['zone_id'].isna().sum()):,}")
print(f"  driver_id unique (excl NaN): {df['driver_id'].nunique()} | null: {int(df['driver_id'].isna().sum()):,}")

print("4) Converting numeric columns...")
num_cols = ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon", "distance_km", "duration_min", "fare"]
for c in num_cols:
    s_clean = clean_missing_str(df[c])
    num_s = pd.to_numeric(s_clean, errors="coerce").astype("float64")
    weird = s_clean.notna() & num_s.isna()
    if weird.any():
        print(f"  [WARN] {c}: {int(weird.sum()):,} non-numeric non-missing tokens: {s_clean[weird].value_counts().head(10).to_dict()}")
    df[c] = num_s

print("5) Rule 4 - Fare unit fix (< 20 -> multiply by 100)...")
fare_neg = int((df["fare"] < 0).sum())
fare_zero = int((df["fare"] == 0).sum())
fare_lt20 = int((df["fare"] < 20).sum())
fare_20_60 = int(((df["fare"] >= 20) & (df["fare"] < 60)).sum())
print(f"  Before fix: <0={fare_neg:,}, ==0={fare_zero:,}, <20={fare_lt20:,}, [20,60)={fare_20_60:,}, null={int(df['fare'].isna().sum()):,}")
if fare_lt20 > 0:
    print("  Sample fares < 20:", df.loc[df["fare"] < 20, "fare"].describe().round(3).to_dict())
mask_hundreds = df["fare"] < 20
df.loc[mask_hundreds, "fare"] = df.loc[mask_hundreds, "fare"] * 100.0
print(f"  After fix: min={df['fare'].min():.2f}, median={df['fare'].median():.2f}, max={df['fare'].max():.2f}")

print("6) Rule 5 - Parsing timestamps and computing duration...")
pickup_dt = parse_mixed_timestamps(df["pickup_time"], "pickup_time")
dropoff_dt = parse_mixed_timestamps(df["dropoff_time"], "dropoff_time")
df["pickup_time"] = pickup_dt
df["dropoff_time"] = dropoff_dt
df["duration_calc_min"] = (dropoff_dt - pickup_dt).dt.total_seconds() / 60.0
dur_le0 = int((df["duration_calc_min"] <= 0).sum())
print(f"  duration_calc_min: min={df['duration_calc_min'].min():.2f}, median={df['duration_calc_min'].median():.2f}, max={df['duration_calc_min'].max():.2f}, <=0 count={dur_le0:,}")
print(f"  pickup_time range: {df['pickup_time'].min()} to {df['pickup_time'].max()}")
print("  Year counts:", df["pickup_time"].dt.year.value_counts(dropna=False).sort_index().to_dict())

print("7) Rule 6 - Swapping coordinates where pickup_lat > 60...")
swapped = df["pickup_lat"] > 60
swapped_cnt = int(swapped.sum())
if swapped_cnt > 0:
    old_plat = df.loc[swapped, "pickup_lat"].copy()
    old_plon = df.loc[swapped, "pickup_lon"].copy()
    old_dlat = df.loc[swapped, "dropoff_lat"].copy()
    old_dlon = df.loc[swapped, "dropoff_lon"].copy()
    df.loc[swapped, "pickup_lat"] = old_plon
    df.loc[swapped, "pickup_lon"] = old_plat
    df.loc[swapped, "dropoff_lat"] = old_dlon
    df.loc[swapped, "dropoff_lon"] = old_dlat
print(f"  Swapped rows fixed: {swapped_cnt:,}")
print(f"  Remaining dropoff_lat > 60: {int((df['dropoff_lat'] > 60).sum()):,}")
print(f"  Remaining pickup_lon < 60: {int((df['pickup_lon'] < 60).sum()):,}")

print("8) Flagging bad GPS (after Rules 1-6)...")
coord_cols = ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon"]
coord_na = df[coord_cols].isna().any(axis=1)
out_pickup = (df["pickup_lat"] < 18.00) | (df["pickup_lat"] > 18.40) | (df["pickup_lon"] < 72.80) | (df["pickup_lon"] > 73.20)
out_dropoff = (df["dropoff_lat"] < 18.00) | (df["dropoff_lat"] > 18.40) | (df["dropoff_lon"] < 72.80) | (df["dropoff_lon"] > 73.20)
frozen = (df["pickup_lat"] == df["dropoff_lat"]) & (df["pickup_lon"] == df["dropoff_lon"])
bad_gps = out_pickup | out_dropoff | frozen
df["bad_gps"] = bad_gps.astype("bool")
print(f"  coord_na={int(coord_na.sum()):,}, out_pickup={int(out_pickup.sum()):,}, out_dropoff={int(out_dropoff.sum()):,}, frozen={int(frozen.sum()):,}")
print(f"  TOTAL bad_gps={int(bad_gps.sum()):,} ({bad_gps.mean() * 100:.3f}%)")

print("9) Saving cleaned dataset to data/processed/trips_clean.parquet ...")
out_path = PROC / "trips_clean.parquet"
df.to_parquet(out_path, index=False, engine="pyarrow")
print(f"  Saved {out_path} ({out_path.stat().st_size / (1024**2):.1f} MB)")

stats = {
    "raw_rows": raw_rows,
    "dedup_rows": dedup_rows,
    "dup_dropped": dup_dropped,
    "unique_trip_ids": unique_trip_ids,
    "swapped_fixed": swapped_cnt,
    "fare_lt20_fixed": fare_lt20,
    "fare_neg": fare_neg,
    "fare_zero": fare_zero,
    "dur_le0": dur_le0,
    "bad_gps_total": int(bad_gps.sum()),
    "bad_gps_pct": round(float(bad_gps.mean() * 100), 4),
}
(PROC / "cleaning_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

print("10) Saving quick EDA chart (fare vs distance_km, 50k sample)...")
samp = df[["distance_km", "fare"]].dropna().sample(n=min(50000, len(df)), random_state=42)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(samp["distance_km"], samp["fare"], s=2, alpha=0.15)
axes[0].set_title("Fare vs Distance (50k sample)")
axes[0].set_xlabel("distance_km")
axes[0].set_ylabel("fare (INR)")
axes[1].boxplot(samp["fare"], vert=True)
axes[1].set_title("Fare Boxplot (50k sample)")
axes[1].set_ylabel("fare (INR)")
plt.tight_layout()
plt.savefig(CHARTS / "01_eda_fare_vs_distance.png", dpi=130)
plt.close(fig)

gc.collect()
print("DONE 01_clean_and_eda.py")
