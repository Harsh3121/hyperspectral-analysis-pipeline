import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import savgol_filter

# --- 1. Load Raw 220-Band Cube & Ground Truth ---
cube_dict = loadmat('Indian_pines.mat')
cube_key = [k for k in cube_dict.keys() if not k.startswith('__')][0]
cube_raw = cube_dict[cube_key].astype(np.float32)

gt_dict = loadmat('Indian_pines_gt.mat')
gt_key = [k for k in gt_dict.keys() if not k.startswith('__')][0]
gt = gt_dict[gt_key]

# --- 2. Remove Water Absorption (Bad) Bands ---
# 1-indexed bad bands: 104-108, 150-163, 220 -> convert to 0-indexed
bad_bands = list(range(103, 108)) + list(range(149, 163)) + [219]
good_bands = [i for i in range(cube_raw.shape[2]) if i not in bad_bands]

cube_no_bad = cube_raw[:, :, good_bands]
print(f"Raw Cube Shape:     {cube_raw.shape}")
print(f"After Bad-Band Cut: {cube_no_bad.shape} (Removed {len(bad_bands)} noisy bands)")

# --- 3. Apply Savitzky-Golay Spectral Smoothing ---
# Smooths along the spectral axis (axis=2) using a 7-band window, polynomial order 2
cube_clean = savgol_filter(cube_no_bad, window_length=7, polyorder=2, axis=2)

# Save the cleaned cube for Stage 3 & Stage 4
np.save('indian_pines_clean.npy', cube_clean)
print("Saved cleaned cube to 'indian_pines_clean.npy'")

# --- 4. Plot Before vs. After for a Single Pixel (Class 14: Woods) ---
# Pick one actual pixel belonging to Woods to see real per-pixel noise reduction
y_idx, x_idx = np.argwhere(gt == 14)[10]

raw_pixel = cube_raw[y_idx, x_idx, :]
clean_pixel = cube_clean[y_idx, x_idx, :]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Left: Raw 220-band noisy spectrum
axes[0].plot(np.arange(1, 221), raw_pixel, color='crimson', lw=1.2, label='Raw Pixel (220 bands)')
axes[0].axvspan(104, 108, color='gray', alpha=0.25, label='Removed Bad Bands')
axes[0].axvspan(150, 163, color='gray', alpha=0.25)
axes[0].set_title(f"Before: Raw Spectrum (Pixel [{y_idx}, {x_idx}])")
axes[0].set_xlabel("Original Band Index")
axes[0].set_ylabel("Digital Number")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# Right: Cleaned & Smoothed 200-band spectrum
axes[1].plot(np.arange(1, 201), cube_no_bad[y_idx, x_idx, :], color='silver', lw=1.2, label='After Bad-Band Removal')
axes[1].plot(np.arange(1, 201), clean_pixel, color='navy', lw=1.8, label='After Savitzky-Golay Smoothing')
axes[1].set_title(f"After: Cleaned & Smoothed (200 Good Bands)")
axes[1].set_xlabel("Clean Band Index")
axes[1].set_ylabel("Digital Number")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.show()
