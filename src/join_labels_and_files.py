import pandas as pd
import os

LABELS_CSV = "data/meta.csv"          # from XML extraction (SOP_UID, label)
MAP_CSV    = "data/uid_to_file.csv"   # from mapping step
OUT_CSV    = "data/train_meta.csv"
PROC_DIR   = "data/processed"

print("🔗 Combining real labels with processed slices...")

labels = pd.read_csv(LABELS_CSV)
mapping = pd.read_csv(MAP_CSV)

# Join on SOP_UID
merged = pd.merge(labels, mapping, on="SOP_UID", how="inner")

# Keep only rows where the processed .npz file actually exists
merged["exists"] = merged["filename"].apply(lambda x: os.path.exists(os.path.join(PROC_DIR, x)))
merged = merged[merged["exists"]].drop(columns=["exists"])

# Keep only filename and label columns
final_df = merged[["filename", "label"]].drop_duplicates()

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
final_df.to_csv(OUT_CSV, index=False)

print(f"✅ Saved {len(final_df)} labeled slices to {OUT_CSV}")
print(final_df.head(10))
