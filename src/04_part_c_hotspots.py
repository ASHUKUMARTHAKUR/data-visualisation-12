from pathlib import Path
import numpy as np
import pandas as pd

PROC = Path("data/processed")

df = pd.read_parquet(PROC / "trips_clean.parquet", columns=["pickup_lat", "pickup_lon", "bad_gps"])
good = df.loc[(~df["bad_gps"]) & df["pickup_lat"].notna() & df["pickup_lon"].notna()]
print(f"Non-bad trips used for Part C: {len(good):,}")

lat = good["pickup_lat"].to_numpy(dtype=np.float64)
lon = good["pickup_lon"].to_numpy(dtype=np.float64)

def top_cells(lat_arr, lon_arr, eps=0.0):
    lb = np.floor(lat_arr * 100.0 + eps).astype(np.int64)
    ob = np.floor(lon_arr * 100.0 + eps).astype(np.int64)
    assert ob.min() >= 0 and ob.max() < 10000, "Unexpected longitude bin"
    codes = lb * 10000 + ob
    vc = pd.Series(codes).value_counts().head(15)
    return [(f"{c // 10000}_{c % 10000}", int(cnt)) for c, cnt in vc.items()]

top_plain = top_cells(lat, lon, eps=0.0)
top_eps = top_cells(lat, lon, eps=1e-12)
print("Top-12 identical (eps=0 vs eps=1e-12)?", [x[0] for x in top_plain[:12]] == [x[0] for x in top_eps[:12]])

print("\nTop-15 pickup cells (eps=0):")
for rank, (cid, cnt) in enumerate(top_plain, 1):
    print(f"  {rank:2d}. {cid} -> {cnt:,}")

out = pd.DataFrame({
    "id": [f"H_{i:02d}" for i in range(1, 11)],
    "value": [top_plain[i][0] for i in range(10)],
})
out.to_csv(PROC / "part_c_hotspots.csv", index=False)
print("\nDONE 04_part_c_hotspots.py")
