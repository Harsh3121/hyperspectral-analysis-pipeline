import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

# --- 1. Load Cleaned 200-Band Cube & Ground Truth ---
cube = np.load('indian_pines_clean.npy')

gt_dict = loadmat('Indian_pines_gt.mat')
gt_key = [k for k in gt_dict.keys() if not k.startswith('__')][0]
gt = gt_dict[gt_key]

# --- 2. Extract Key Bands (0-indexed; bands 0-102 are unchanged after bad-band cut) ---
# Approx wavelengths in AVIRIS: Red (~667 nm) = band 28, Red-Edge (~715 nm) = band 33, NIR (~860 nm) = band 49
red      = cube[:, :, 28]
red_edge = cube[:, :, 33]
nir      = cube[:, :, 49]

# Small epsilon (1e-6) avoids division by zero
eps = 1e-6
ndvi = (nir - red) / (nir + red + eps)
ndre = (nir - red_edge) / (nir + red_edge + eps)

# --- 3. Print Mean Health Metrics per Crop Class ---
class_names = {
    2:  "Corn-notill",
    6:  "Grass-trees",
    11: "Soybean-mintill",
    14: "Woods"
}

print(f"{'Class Name':<18} | {'Mean NDVI':>10} | {'Mean NDRE':>10}")
print("-" * 44)
for cls_id, name in class_names.items():
    mask = (gt == cls_id)
    print(f"{name:<18} | {ndvi[mask].mean():>10.3f} | {ndre[mask].mean():>10.3f}")

# --- 4. Plot NDVI & NDRE Maps Side-by-Side ---
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

im1 = axes[0].imshow(ndvi, cmap='RdYlGn', vmin=-0.1, vmax=0.7)
axes[0].set_title("NDVI Map (Overall Vegetation Density)")
axes[0].axis('off')
plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

im2 = axes[1].imshow(ndre, cmap='RdYlGn', vmin=-0.1, vmax=0.5)
axes[1].set_title("NDRE Map (Red-Edge Chlorophyll Health)")
axes[1].axis('off')
plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()
