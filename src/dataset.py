import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import torch
from torchvision import transforms

class SliceDataset(Dataset):
    def __init__(self, meta_csv="data/meta.csv", proc_dir="data/processed", transform=None):
        self.proc_dir = proc_dir
        # If meta CSV missing, create a dummy meta with all zeros (for testing)
        if not os.path.exists(meta_csv):
            print(f"[WARN] {meta_csv} not found — creating dummy meta with all zeros for pipeline testing.")
            # list npz files
            files = [f for f in os.listdir(proc_dir) if f.endswith(".npz") or f.endswith(".npy")]
            df = pd.DataFrame({"filename": files, "label": 0})
            os.makedirs(os.path.dirname(meta_csv), exist_ok=True)
            df.to_csv(meta_csv, index=False)
        self.meta = pd.read_csv(meta_csv)
        # keep only existing files
        self.meta = self.meta[self.meta['filename'].apply(lambda x: os.path.exists(os.path.join(proc_dir, x)))]
        self.transform = transform if transform is not None else transforms.Compose([
            transforms.ToTensor(),  # will convert HxW into 1xHxW
        ])

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        row = self.meta.iloc[idx]
        fname = os.path.join(self.proc_dir, row['filename'])
        # load both .npz and .npy
        if fname.endswith(".npz"):
            arr = np.load(fname)
            # arr might be under 'arr_0' or custom key; try to find first array
            try:
                # prefer common key names
                if 'arr_0' in arr:
                    img = arr['arr_0']
                else:
                    # take first item
                    img = arr[list(arr.files)[0]]
            finally:
                arr.close()
        else:
            img = np.load(fname)
        # ensure float32 and normalized [0,1]
        img = img.astype("float32")
        # if image is 2D: HxW, else if 3D collapse? (should be 2D slices)
        if img.ndim == 3:
            # rare case: saved full volume — take middle slice
            img = img[img.shape[0]//2]
        # convert to tensor 1xHxW
        tensor = torch.from_numpy(img).unsqueeze(0)  # shape 1,H,W
        if self.transform:
            tensor = self.transform(tensor)  # transform expects HxW or tensor; ToTensor already done
        label = torch.tensor(float(row['label']), dtype=torch.float32)
        return tensor, label, row['filename']
