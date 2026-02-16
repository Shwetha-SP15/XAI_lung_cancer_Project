import os
import pandas as pd
import pydicom

RAW_PATH = "data/raw/LIDC-IDRI"
PROC_PATH = "data/processed"
OUT_CSV  = "data/uid_to_file.csv"

def expected_processed_name(patient_folder, dcm_filename):
    # patient_folder like 'LIDC-IDRI-0002' -> '0002'
    patient_id = patient_folder.replace("LIDC-IDRI-", "")
    # our preprocess used last 3 chars before extension as dicom_num
    base = os.path.splitext(dcm_filename)[0]
    dicom_num = base[-3:]  # e.g., "1-113" -> "113", "000012" -> "012"
    # we saved single-slice per DICOM as slice0 and used .npz (compressed)
    return f"{patient_id}_{dicom_num}_slice0.npz"

def main():
    rows = []
    for patient in os.listdir(RAW_PATH):
        ppath = os.path.join(RAW_PATH, patient)
        if not os.path.isdir(ppath): 
            continue
        for root, _, files in os.walk(ppath):
            for f in files:
                if not f.lower().endswith(".dcm"):
                    continue
                full = os.path.join(root, f)
                try:
                    ds = pydicom.dcmread(full, stop_before_pixels=True, force=True)
                    sop = str(ds.SOPInstanceUID)
                except Exception as e:
                    print("Skip (read error):", full, e)
                    continue
                fname = expected_processed_name(patient, f)
                proc_path = os.path.join(PROC_PATH, fname)
                if os.path.exists(proc_path):
                    rows.append({"SOP_UID": sop, "filename": fname})
                else:
                    # If not found, you can uncomment to debug:
                    # print("No processed file for:", patient, f, "->", fname)
                    pass
    df = pd.DataFrame(rows).drop_duplicates(subset=["SOP_UID"])
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} mappings to {OUT_CSV}")

if __name__ == "__main__":
    main()
