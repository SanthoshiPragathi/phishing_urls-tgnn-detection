import torch
import numpy as np

# Load new batch features from feature extraction
features = torch.load('url_features.pt').numpy()

# Select the same feature column used in baseline (e.g., first feature)
current_feature_values = features[:, 0]

# Save for drift detection comparison
np.save('current_feature_values.npy', current_feature_values)
print("Current feature values saved.")
