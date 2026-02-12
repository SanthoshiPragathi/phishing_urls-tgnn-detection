import networkx as nx
import torch
import numpy as np
import os
import pickle

# Load graph saved from step 2 using pickle
graph_path = 'phishing_url_graph.gpickle'

if os.path.exists(graph_path):
    with open(graph_path, 'rb') as f:
        G = pickle.load(f)
else:
    raise FileNotFoundError("Graph not found. Run prepare_data.py first.")

# Get list of URL nodes
url_nodes = [n for n, attr in G.nodes(data=True) if attr['node_type'] == 'url']
print(f"Number of URL nodes: {len(url_nodes)}")

# Identify numeric feature keys, excluding metadata keys and 'status' column
exclude_keys = ['node_type', 'status']
numeric_features = [k for k in G.nodes[url_nodes[0]].keys() if k not in exclude_keys]
print(f"Using numeric features: {numeric_features}")

# Extract numeric features into numpy array safely
feature_list = []
for node in url_nodes:
    attr = G.nodes[node]
    features = []
    for feat in numeric_features:
        val = attr.get(feat, 0)
        try:
            val = float(val)
        except Exception:
            val = 0.0  # default to 0.0 if conversion fails
        features.append(val)
    feature_list.append(features)

feature_array = np.array(feature_list)
feature_tensor = torch.tensor(feature_array, dtype=torch.float)
print(f"Feature tensor shape: {feature_tensor.shape}")

# Save feature tensor and URL nodes safely with UTF-8 encoding
torch.save(feature_tensor, 'url_features.pt')
with open('url_nodes.txt', 'w', encoding='utf-8', errors='ignore') as f:
    for url in url_nodes:
        f.write(url + '\n')

print("Numeric features saved as 'url_features.pt' and 'url_nodes.txt'.")
