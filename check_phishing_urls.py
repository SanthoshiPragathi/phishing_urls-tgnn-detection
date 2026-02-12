import pickle

# Load your graph
with open('phishing_url_graph.gpickle', 'rb') as f:
    G = pickle.load(f)

# Find URLs labeled as non-phishing (legitimate)
non_phishing_urls = [node for node, attr in G.nodes(data=True) if attr.get('node_type') == 'url' and attr.get('status') != 'phishing']

print(f"Found {len(non_phishing_urls)} non-phishing URLs.")
for url in non_phishing_urls[0:20]:  # print first 20 non-phishing URLs
    print(url)

