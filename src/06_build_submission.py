from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
PROC = Path("data/processed")
SUB_DIR = Path("outputs/submission")
SUB_DIR.mkdir(parents=True, exist_ok=True)

samp = pd.read_csv(RAW / "sample_submission.csv", dtype={"id": str})
pa = pd.read_csv(PROC / "part_a_answers.csv", dtype=str)

pb = pd.read_csv(PROC / "part_b_predictions.csv", dtype=str)
pc = pd.read_csv(PROC / "part_c_hotspots.csv", dtype=str)
pd_fc = pd.read_csv(PROC / "part_d_forecast.csv", dtype=str)

all_preds = pd.concat([pa, pb, pc, pd_fc], ignore_index=True)
assert all_preds["id"].duplicated().sum() == 0, "Duplicate IDs found in combined predictions!"

pred_map = dict(zip(all_preds["id"], all_preds["value"]))
sub = pd.DataFrame({
    "id": samp["id"],
    "value": samp["id"].map(pred_map),
})

# Strict validation
assert len(sub) == len(samp) == 10330, f"Unexpected row count: {len(sub)}"
assert list(sub.columns) == ["id", "value"], f"Unexpected columns: {list(sub.columns)}"
assert (sub["id"].to_numpy() == samp["id"].to_numpy()).all(), "ID order mismatch!"
assert sub["value"].isna().sum() == 0, f"Missing values found: {int(sub['value'].isna().sum())}"
assert (sub["value"].astype(str).str.strip() != "").all(), "Blank strings found!"

h_vals = sub.loc[sub["id"].str.startswith("H_"), "value"]
assert len(h_vals) == 10 and h_vals.nunique() == 10, "H_01..H_10 must be 10 unique cells!"

b_vals = sub.loc[sub["id"].str.startswith("B_"), "value"].astype(int)
assert len(b_vals) == 10000 and set(b_vals.unique()).issubset({0, 1}), "Invalid B_ values!"

f_vals = sub.loc[sub["id"].str.startswith("F_"), "value"].astype(float)
assert len(f_vals) == 280 and (f_vals >= 0).all(), "Invalid F_ values!"

out_path = SUB_DIR / "submission.csv"
sub.to_csv(out_path, index=False)

print("=== FINAL SUBMISSION VALIDATION PASSED ===")
print(f"File: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
print(f"Rows: {len(sub):,} | Cols: {list(sub.columns)} | Nulls: {int(sub['value'].isna().sum())}")
print(f"Q rows: 40 | B flagged 1: {int(b_vals.sum()):,}/10,000 | H unique: {h_vals.nunique()}/10 | F rows: 280 (mean={f_vals.mean():.2f})")
print("\nPreview H_01..H_10:")
print(sub.loc[sub["id"].str.startswith("H_")].to_string(index=False))
print("\nPreview F first 5 rows:")
print(sub.loc[sub["id"].str.startswith("F_")].head(5).to_string(index=False))
print("\nDONE 06_build_submission.py")
