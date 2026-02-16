import os
import pandas as pd
import xmltodict
from tqdm import tqdm

RAW_PATH = "data/raw/LIDC-IDRI"
META_PATH = "data/meta.csv"

records = []

print("🔍 Scanning all XML annotation files...")

# Loop over all XMLs in the LIDC dataset
for root, dirs, files in os.walk(RAW_PATH):
    for file in files:
        if file.endswith(".xml"):
            xml_path = os.path.join(root, file)
            try:
                with open(xml_path, "r") as f:
                    data = xmltodict.parse(f.read())
            except Exception as e:
                print(f"❌ Error reading {xml_path}: {e}")
                continue

            # XML structure: multiple readingSession blocks
            sessions = data.get("LidcReadMessage", {}).get("readingSession", [])
            if not isinstance(sessions, list):
                sessions = [sessions]

            for session in sessions:
                nodules = session.get("unblindedReadNodule")
                if not nodules:
                    continue
                if not isinstance(nodules, list):
                    nodules = [nodules]

                for nodule in nodules:
                    try:
                        # malignancy score
                        mal_score = int(nodule["characteristics"]["malignancy"])
                        label = 1 if mal_score >= 4 else 0

                        rois = nodule.get("roi", [])
                        if not isinstance(rois, list):
                            rois = [rois]

                        for roi in rois:
                            sop_uid = roi.get("imageSOP_UID")
                            if sop_uid:
                                records.append({
                                    "SOP_UID": sop_uid,
                                    "malignancy_score": mal_score,
                                    "label": label
                                })
                    except Exception:
                        continue

# Create DataFrame
df = pd.DataFrame(records)
df.drop_duplicates(subset=["SOP_UID"], inplace=True)

# Save
os.makedirs(os.path.dirname(META_PATH), exist_ok=True)
df.to_csv(META_PATH, index=False)

print(f"✅ Done! Extracted {len(df)} labeled slices.")
print(f"📁 Saved real labels to: {META_PATH}")
print(df.head(10))
