# Phishing URL Detection using Temporal Graph Neural Networks (TGNN)
## Overview
Graph-based phishing detection system that models dynamic URL-domain interactions as evolving temporal graphs using Temporal Graph Neural Networks (TGNN).
Unlike traditional static classifiers, this system captures coordinated phishing campaigns by analyzing evolving temporal relationships between URLs and domains.
---
## Technical Architecture
- **Data:** Heterogeneous temporal graph (5K+ nodes: URLs, domains)
- **Features:** 15+ URL structural features + network centrality metrics.
- **Model:** TGNN (PyTorch Geometric Temporal) with cross-entropy loss.
- **Monitoring:** Concept drift detection with automatic retraining.
---
## System Architecture Diagram
```mermaid
graph LR
    A[URLs + Domains<br/>phishing_url_graph.gpickle] -->|NetworkX| B[Graph Builder<br/>Heterogeneous Temporal Graph]
    B -->|15+ Features<br/>Centrality Metrics| C[Feature Engineering<br/>NumPy/Pandas]
    C -->|PyTorch Data Object| D[TGNN Model Training<br/>Temporal GNN]
    D -->|Cross-Entropy Loss| E[Predictions<br/>Phishing Scores]
    E --> F[Drift Monitor<br/>Performance Tracking]
    F -->|Drift Detected| D
    F -->|No Drift| G[Production Serving]
    
    style A fill:#e1f5fe
    style D fill:#c8e6c9
    style F fill:#fff3e0
```
## System Components
| Component           | Purpose                                                      | Tech Stack                 |
| ------------------- | ------------------------------------------------------------ | -------------------------- |
| Graph Construction  | Heterogeneous temporal graph from phishing_url_graph.gpickle | NetworkX                   |
| Feature Engineering | URL structural + graph centrality features                   | NumPy, Pandas              |
| TGNN Model          | Temporal GNN capturing attack evolution                      | PyTorch Geometric Temporal |
| Training Pipeline   | Adam optimizer, train/val split, cross-entropy loss          | PyTorch, Scikit-learn      |
| Drift Detection     | Production monitoring & model retraining                     | Custom drift metrics       |
---
## Key Technical Innovations
- **Temporal Modeling:** TGNN captures phishing campaign evolution vs static snapshots.
- **Network Context:** Multi-hop relationship analysis detects coordinated attacks.
- **Production Ready:** Full MLOps pipeline with drift monitoring & retraining.
- **Scalable Architecture:** Graph structure naturally handles millions of URLs.
---
## Expected Performance
- Training: 20 epochs, Adam optimizer (lr=0.01).
- Validation Accuracy: ~92% (varies by data split).
- Drift Detection: Triggers retraining on >5% accuracy drop.
---
## Tech Stack
- Machine Learning: PyTorch, PyTorch Geometric, torch-geometric-temporal
- Graph Neural Networks: TGNN (Temporal Graph Convolutional Networks)  
- Graph Processing: NetworkX
- Data Science: NumPy, Pandas, Scikit-learn
- Model Monitoring: Concept Drift Detection
- Environment: Python, Virtual Environments
- File Formats: GraphPickle (.gpickle), PyTorch Data objects
---
## How to run all files
```bash
# 1. Test imports (must pass first)
python test_import.py
# 2. Check phishing URLs
python check_phishing_urls.py
# 3. Extract & save features
python extract_features.py
# 4. Save baseline dataset
python save_baseline_data.py
# 5. Save baseline features
python save_baseline_features.py
# 6. Train model (MAIN)
python tgnn_model.py
# 7. Dataset phishing drift detection
python dataset_phishing.py
# 8. Run drift detection (Production monitoring)
python drift_detection.py
```
---
## Why This Outperforms Traditional Methods
| Traditional URL Classifiers | TGNN Approach               |
| --------------------------- | --------------------------- |
| Static blacklists           | Dynamic temporal patterns   |
| Isolated URL analysis       | Network-wide context        |
| Regex + features            | Graph convolutions          |
| Zero-day blind              | Emerging campaign detection |
---
## Results 
- Detected coordinated phishing campaigns across domain clusters.
- 92%+ validation accuracy on temporal phishing patterns.
- Automatic retraining on concept drift detection.
- Scales to millions of URLs via sparse graph operations.
**Production-ready MLOps pipeline combining advanced GNN research with cybersecurity threat detection.**
