import os
import numpy as np
import SimpleITK as sitk
from skimage import exposure

# ==========================
# Paths (update only if needed)
# ==========================
RAW_PATH = r"data/raw/LIDC-IDRI"       # folder containing patient subfolders
PROC_PATH = r"data/processed"          # where processed slices will be saved

# Use compressed saving to reduce file size and prevent I/O errors
USE_COMPRESSED = True  # Set False if you want regular .npy files

# ==========================
# Functions
# ==========================
def load_ct(file_path):
    """Load a DICOM file and return as numpy array"""
    try:
        img = sitk.ReadImage(file_path)
        array = sitk.GetArrayFromImage(img)  # shape: [slices, height, width]
        return array
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def normalize(volume):
    """Normalize the CT scan intensity to [0,1] and clip to lung window"""
    volume = np.clip(volume, -1000, 400)
    volume = (volume - np.min(volume)) / (np.max(volume) - np.min(volume))
    return volume

def preprocess_ct(file_path, patient_id, dicom_num):
    """Load, normalize, enhance, and save a CT scan slice by slice"""
    volume = load_ct(file_path)
    if volume is None:
        return 0

    volume = normalize(volume)

    saved_slices = 0
    for i in range(volume.shape[0]):
        slice_img = exposure.equalize_adapthist(volume[i])
        slice_name = f"{patient_id}_{dicom_num}_slice{i}"
        save_path = os.path.join(PROC_PATH, slice_name)
        try:
            if USE_COMPRESSED:
                np.savez_compressed(save_path + ".npz", slice_img)
            else:
                np.save(save_path + ".npy", slice_img)
            saved_slices += 1
        except Exception as e:
            print(f"Error saving {slice_name}: {e}")

    return saved_slices

# ==========================
# Main script
# ==========================
if __name__ == "__main__":
    os.makedirs(PROC_PATH, exist_ok=True)
    patient_folders = [f for f in os.listdir(RAW_PATH) if os.path.isdir(os.path.join(RAW_PATH, f))]
    print(f"Found {len(patient_folders)} patients in {RAW_PATH}")

    for patient_folder in patient_folders:
        patient_id = patient_folder.replace("LIDC-IDRI-", "")
        patient_path = os.path.join(RAW_PATH, patient_folder)
        dicom_count = 0
        total_slices = 0

        for root, dirs, files in os.walk(patient_path):
            for f in files:
                if f.lower().endswith(".dcm"):
                    dicom_num = f.split('.')[0][-3:]  # last 3 digits of DICOM filename
                    full_path = os.path.join(root, f)
                    saved = preprocess_ct(full_path, patient_id, dicom_num)
                    dicom_count += 1
                    total_slices += saved

        print(f"Patient {patient_id}: Processed {dicom_count} DICOM files, saved {total_slices} slices")

    print("All preprocessing completed!")
