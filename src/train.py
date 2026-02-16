import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm
import cv2

# -------------------------------
# Paths
# -------------------------------
META_CSV = "data/train_meta.csv"
PROC_DIR = "data/processed"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "lung_cancer_resnet18.pth")

# -------------------------------
# Device setup
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Using device: {device}")

# -------------------------------
# Custom dataset
# -------------------------------
class LungDataset(Dataset):
    def __init__(self, csv_path, data_dir, transform=None):
        self.data = pd.read_csv(csv_path)
        self.data_dir = data_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        file_path = os.path.join(self.data_dir, row['filename'])
        try:
            npz_file = np.load(file_path)
            img = npz_file['arr_0'] if 'arr_0' in npz_file else npz_file
        except Exception as e:
            print(f"⚠️ Error loading {file_path}: {e}")
            img = np.zeros((224, 224), dtype=np.uint8)

        # Resize and normalize
        img = cv2.resize(img, (224, 224))
        img = np.stack([img] * 3, axis=-1)  # 3 channels
        if self.transform:
            img = self.transform(img)
        label = int(row['label'])
        return img, label

# -------------------------------
# Transformations
# -------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# -------------------------------
# Dataset and DataLoader
# -------------------------------
dataset = LungDataset(META_CSV, PROC_DIR, transform)
train_loader = DataLoader(dataset, batch_size=16, shuffle=True)

# -------------------------------
# Model setup (ResNet18)
# -------------------------------
model = models.resnet18(weights="IMAGENET1K_V1")
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# -------------------------------
# Training loop
# -------------------------------
epochs = 10
print("🚀 Starting training...\n")

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        imgs, labels = imgs.to(device, dtype=torch.float), labels.to(device)
        optimizer.zero_grad()

        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}")

# -------------------------------
# Save model
# -------------------------------
os.makedirs(MODEL_DIR, exist_ok=True)
torch.save(model.state_dict(), MODEL_PATH)
print(f"\n✅ Training complete! Model saved to {MODEL_PATH}")
