import numpy as np
from scipy.stats import entropy

# Load baseline and current features
baseline_feature_values = np.load('baseline_feature_values.npy')
current_feature_values = np.load('current_feature_values.npy')

# Define histogram range for consistency
min_val = min(baseline_feature_values.min(), current_feature_values.min())
max_val = max(baseline_feature_values.max(), current_feature_values.max())

# Create histograms
baseline_hist = np.histogram(baseline_feature_values, bins=30, range=(min_val, max_val), density=True)[0]
current_hist = np.histogram(current_feature_values, bins=30, range=(min_val, max_val), density=True)[0]

# KL divergence calculation
def kl_divergence(p, q):
    p = p + 1e-10
    q = q + 1e-10
    return entropy(p, q)

kl_score = kl_divergence(baseline_hist, current_hist)
drift_threshold = 0.1

if kl_score > drift_threshold:
    print("Drift detected! Consider retraining or alerting.")
else:
    print("No significant drift detected.")
