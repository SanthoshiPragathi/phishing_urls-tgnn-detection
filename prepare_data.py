import pandas as pd
import networkx as nx
import re
import pickle

# Step 1: Load the dataset
data = pd.read_csv('dataset_phishing.csv')  # Ensure this file exists in your folder

# Print overview
print("Columns:", data.columns)
print("First 5 rows:\n", data.head())

# Step 2: Clean URLs to remove markdown-style wrappers if any
def clean_url(text):
    match = re.search(r'\((http[s]?://[^\)]+)\)', str(text))
    if match:
        return match.group(1)
    else:
        return str(text).strip()

data['clean_url'] = data['url'].apply(clean_url)

# Step 3: Extract domain from cleaned URLs
def extract_domain(url):
    try:
        domain = url.split("//")[-1].split("/")[0]
    except Exception:
        domain = url
    return domain

data['domain'] = data['clean_url'].apply(extract_domain)

# Step 4: Build graph where nodes = domains + URLs, edges = domain <-> URL
G = nx.Graph()

for idx, row in data.iterrows():
    url = row['clean_url']
    domain = row['domain']

    # Add domain node
    if not G.has_node(domain):
        G.add_node(domain, node_type='domain')

    # Prepare feature dict (excluding 'url', 'clean_url', 'domain' columns)
    exclude_cols = ['url', 'clean_url', 'domain']
    features = {col: row[col] for col in data.columns if col not in exclude_cols}

    # Add URL node with features as attributes
    G.add_node(url, node_type='url', **features)

    # Add edge domain <-> URL
    G.add_edge(domain, url)

print(f"Graph constructed with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

# Step 5: Save graph using pickle
with open('phishing_url_graph.gpickle', 'wb') as f:
    pickle.dump(G, f)

print("Graph saved to 'phishing_url_graph.gpickle'.")
print(data.columns)
