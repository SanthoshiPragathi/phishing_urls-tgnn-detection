import torch
from torch import nn, optim
import networkx as nx
import pickle
import numpy as np
from torch_geometric.data import Data
from torch_geometric_temporal.nn.recurrent import TGCN
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load graph
with open('phishing_url_graph.gpickle', 'rb') as f:
    G = pickle.load(f)

# Load URLs and domains
all_nodes = list(G.nodes())
url_nodes = [n for n in all_nodes if G.nodes[n]['node_type'] == 'url']

# Mapping of nodes to indices
node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}

# Numeric features columns to use (for URL nodes)
exclude_keys = ['node_type', 'status']
numeric_features = [k for k in G.nodes[url_nodes[0]].keys() if k not in exclude_keys]

# Build feature list for all nodes: URLs get features, domains zero vector
feature_list = []
for node in all_nodes:
    if node in url_nodes:
        attr = G.nodes[node]
        feat = []
        for col in numeric_features:
            val = attr.get(col, 0)
            try:
                val = float(val)
            except:
                val = 0.0
            feat.append(val)
        feature_list.append(feat)
    else:
        # Domains padded with zeros
        feature_list.append([0.0]*len(numeric_features))

features = torch.tensor(np.array(feature_list), dtype=torch.float)

# Labels: URLs get label, domains label -1 to ignore
labels = []
for node in all_nodes:
    if node in url_nodes:
        label_str = G.nodes[node].get('status', 'legitimate')
        label = 1 if label_str == 'phishing' else 0
    else:
        label = -1
    labels.append(label)
labels = torch.tensor(labels, dtype=torch.long)

# Build edge_index with edges in original graph
edges = []
for u, v in G.edges():
    if u in node_to_idx and v in node_to_idx:
        edges.append((node_to_idx[u], node_to_idx[v]))

edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

# Build PyG Data object
data = Data(x=features, edge_index=edge_index, y=labels)

# Train/val split on URL nodes only
url_indices = [node_to_idx[node] for node in url_nodes]
train_idx, val_idx = train_test_split(url_indices, test_size=0.2, random_state=42)
train_idx = torch.tensor(train_idx)
val_idx = torch.tensor(val_idx)

# Define TGCN model
class PhishingTGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, out_channels=2):
        super().__init__()
        self.tgcn = TGCN(in_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, edge_weight=None):
        h = self.tgcn(x, edge_index, edge_weight)
        return self.lin(h)

# Instantiate model, optimizer, loss
model = PhishingTGCN(in_channels=features.shape[1])
optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

edge_weight = torch.ones(edge_index.shape[1])

# Train loop
epochs = 20

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index, edge_weight)
    loss = criterion(out[train_idx], data.y[train_idx])
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = out[val_idx].max(1)[1]
        acc = accuracy_score(data.y[val_idx].cpu(), preds.cpu())
    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, Val Acc: {acc:.4f}")

print("Training complete.")
