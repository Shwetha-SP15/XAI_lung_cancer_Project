import os
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms
import matplotlib.pyplot as plt
import cv2

# Paths
MODEL_PATH = "models/lung_cancer_resnet18.pth"
PROC_DIR = "data/processed"
OUTPUT_DIR = "results/explain"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Using device: {device}")

# Load model
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval().to(device)

# Target layer for Grad-CAM
target_layer = model.layer4[-1]

# Grad-CAM hook storage
gradients = None
activations = None

def save_gradient(grad):
    global gradients
    gradients = grad

def forward_hook(module, input, output):
    global activations
    activations = output

# Register hooks
target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(lambda module, grad_input, grad_output: save_gradient(grad_output[0]))

# Transform
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def generate_gradcam(image_path, output_name="gradcam_result.png"):
    # Load image (.npz slice)
    try:
        data = np.load(image_path)
        img = data['arr_0'] if 'arr_0' in data else data
    except:
        img = np.load(image_path)

    img_resized = cv2.resize(img, (224, 224)).astype(np.float32)
    img_rgb = np.stack([img_resized] * 3, axis=-1)

    input_tensor = transform(img_rgb).unsqueeze(0).to(device).float()

    # Forward pass
    output = model(input_tensor)
    pred_class = output.argmax(dim=1).item()

    # Backward for Grad-CAM
    model.zero_grad()
    class_score = output[0, pred_class]
    class_score.backward()

    # Compute Grad-CAM heatmap
    global gradients, activations
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    activations = activations[0]
    for i in range(activations.shape[0]):
        activations[i, :, :] *= pooled_gradients[i]
    heatmap = torch.mean(activations, dim=0).cpu().detach().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)

    # Resize heatmap to image
    heatmap = cv2.resize(heatmap, (img_resized.shape[1], img_resized.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = heatmap_color * 0.5 + cv2.cvtColor(img_resized, cv2.COLOR_GRAY2BGR)

    # Save result
    out_path = os.path.join(OUTPUT_DIR, output_name)
    cv2.imwrite(out_path, np.uint8(overlay))
    print(f"✅ Saved Grad-CAM visualization: {out_path}")

# Pick a few random processed slices to explain
samples = [f for f in os.listdir(PROC_DIR) if f.endswith(".npz")]


for s in samples:
    generate_gradcam(os.path.join(PROC_DIR, s), f"{os.path.splitext(s)[0]}_gradcam.png")

print("\n🎯 Grad-CAM visualization complete! Check 'results/explain' folder.")
