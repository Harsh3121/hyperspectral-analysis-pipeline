import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report

# --- 1. Load Cleaned 200-Band Cube & Ground Truth ---
cube = np.load('indian_pines_clean.npy')
gt_dict = loadmat('Indian_pines_gt.mat')
gt_key = [k for k in gt_dict.keys() if not k.startswith('__')][0]
gt = gt_dict[gt_key]

H, W, B = cube.shape

# --- 2. Flatten Cube & Apply PCA (200 bands -> 30 principal components) ---
X_all = cube.reshape(-1, B)
pca = PCA(n_components=30, random_state=42)
X_pca = pca.fit_transform(X_all)
print(f"PCA Retained Variance (30 components): {pca.explained_variance_ratio_.sum()*100:.2f}%")

# --- 3. Select Only Labeled Pixels (gt > 0) for Training & Testing ---
y_all = gt.reshape(-1)
labeled_mask = y_all > 0

X_labeled = X_pca[labeled_mask]
y_labeled = y_all[labeled_mask]

# 30% train, 70% test (stratified so rare crops are included)
X_train, X_test, y_train, y_test = train_test_split(
    X_labeled, y_labeled, test_size=0.70, random_state=42, stratify=y_labeled
)

# --- 4. Train Random Forest Classifier ---
clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

# --- 5. Evaluate Performance ---
y_pred_test = clf.predict(X_test)
oa = accuracy_score(y_test, y_pred_test) * 100
kappa = cohen_kappa_score(y_test, y_pred_test)

print(f"\nOverall Accuracy (OA): {oa:.2f}%")
print(f"Cohen's Kappa Score:   {kappa:.4f}")
print("\nPer-Class Classification Report:")
print(classification_report(y_test, y_pred_test, zero_division=0))

# --- 6. Predict Full Map & Compare with Ground Truth ---
pred_map = np.zeros_like(y_all)
pred_map[labeled_mask] = clf.predict(X_labeled)
pred_map = pred_map.reshape(H, W)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

axes[0].imshow(gt, cmap='nipy_spectral')
axes[0].set_title("Ground Truth Crop Map")
axes[0].axis('off')

im = axes[1].imshow(pred_map, cmap='nipy_spectral')
axes[1].set_title(f"Predicted Crop Map (PCA + RF)\nOverall Accuracy: {oa:.1f}% | Kappa: {kappa:.3f}")
axes[1].axis('off')
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()
