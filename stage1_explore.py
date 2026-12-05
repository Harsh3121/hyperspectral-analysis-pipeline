import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

# --- 1. Load the Hyperspectral Cube & Ground Truth ---
# Auto-detect the data key inside the .mat file (ignores __header__, etc.)
cube_dict = loadmat('Indian_pines.mat')
cube_key = [k for k in cube_dict.keys() if not k.startswith('__')][0]
cube = cube_dict[cube_key].astype(np.float32)

gt_dict = loadmat('Indian_pines_gt.mat')
gt_key = [k for k in gt_dict.keys() if not k.startswith('__')][0]
gt = gt_dict[gt_key]

print(f"Data Cube Shape (Height, Width, Bands): {cube.shape}")
print(f"Ground Truth Shape: {gt.shape}")
print(f"Unique Classes (0 = background): {np.unique(gt)}")

# --- 2. Build a False-Color RGB Image (NIR, Red, Green -> Bands 50, 27, 17) ---
rgb = cube[:, :, [50, 27, 17]]

# Percentile stretch (2% to 98%) so the image looks bright and clear
p2, p98 = np.percentile(rgb, (2, 98))
rgb_norm = np.clip((rgb - p2) / (p98 - p2), 0, 1)

# --- 3. Plot False-Color Image & Ground Truth Map ---
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

axes[0].imshow(rgb_norm)
axes[0].set_title("False-Color Composite (Bands 50, 27, 17)\n(Red = Healthy Vegetation)")
axes[0].axis('off')

im = axes[1].imshow(gt, cmap='nipy_spectral')
axes[1].set_title("Ground Truth Crop Map (16 Classes)")
axes[1].axis('off')
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()

# --- 4. Plot Mean Spectral Signatures of 4 Different Classes ---
class_names = {
    2: "Corn-notill",
    6: "Grass-trees",
    11: "Soybean-mintill",
    14: "Woods"
}

bands = np.arange(1, cube.shape[2] + 1)
plt.figure(figsize=(10, 5))

for cls_id, name in class_names.items():
    # Extract all pixels belonging to this class and take the mean spectrum
    pixels = cube[gt == cls_id]
    mean_spectrum = np.mean(pixels, axis=0)
    plt.plot(bands, mean_spectrum, lw=1.8, label=name)

# Highlight the noisy water absorption bands
plt.axvspan(104, 108, color='gray', alpha=0.25, label='Water Absorption (Noisy)')
plt.axvspan(150, 163, color='gray', alpha=0.25)

plt.title("Mean Spectral Signatures Across 220 Bands (AVIRIS Indian Pines)")
plt.xlabel("Spectral Band Number (400 nm -> 2500 nm)")
plt.ylabel("Digital Number (Scaled Radiance)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
