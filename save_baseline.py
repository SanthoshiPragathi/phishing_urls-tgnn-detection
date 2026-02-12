import torch
import numpy as np

# Load features from Step 1
features = torch.load('url_features.pt').numpy()

# Select a feature column (e.g., first feature) for drift monitoring
baseline_feature_values = features[:, 0]

# Save baseline feature values for drift detection
np.save('baseline_feature_values.npy', baseline_feature_values)
print("Baseline feature values saved.")
