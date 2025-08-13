# Twitter Sentiment Analysis with Heterogeneous GNN

This repository contains Jupyter notebooks for processing Twitter data, extracting features using BERT and RoBERTa models, and building/training a heterogeneous Graph Neural Network (GNN) for sentiment analysis and clustering.

The primary focus is on analyzing tweets or social media data in the same format by incorporating text embeddings, sentiment scores, and keyword-based restructuring in the graph.

The codebase leverages **PyTorch**, **Torch Geometric**, **Transformers** (for BERT/RoBERTa), and **scikit-learn** for clustering and metrics. It processes JSON tweet data into a heterogeneous graph structure with nodes for tweets and comments, connected via edges representing relationships (e.g., replies, keyword co-occurrences).

---

## 📂 Key Components

### Notebooks
- **RestructuredGNNwithKeywordsFinal.ipynb**  
  Processes smaller datasets.  
  Generates BERT embeddings, computes RoBERTa sentiment scores, performs KMeans clustering, extracts keywords via CountVectorizer, and builds a `HeteroData` graph with tweet and comment nodes, enhanced by keyword-based edges.

- **ModelTraining.ipynb**  
  Trains a GNN on larger datasets (e.g., 3334 tweets from `india.json`).  
  Focuses on the full training loop, optimizers, loss functions, and evaluation metrics using heterogeneous convolutions (`HeteroConv` with `GATConv`/`SAGEConv`).

---

## ⚙️ Core Features
- **Data Loading**: Reads tweet JSON files with `text`, `user`, `hashtags`, `mentions`, and timestamps.  
- **Embeddings**: Uses `cardiffnlp/twitter-roberta-base-sentiment` to create 768-dimensional BERT embeddings.  
- **Sentiment Analysis**: Generates sentiment scores (0 = negative, 50 = neutral, 100 = positive) via RoBERTa-based models.  
- **Clustering**: Groups similar tweets using KMeans on embeddings.  
- **Graph Construction**: Builds `HeteroData` graphs with node types (`tweets`, `comments`) and edge types (`tweet-comment`,tweet-tweet).  
- **GNN Model**: Trains heterogeneous GNN with attention or SAGE convolutions for sentiment prediction.  
- **Visualization**: Uses NetworkX and Matplotlib/Seaborn.

---

## 🛠 Installation

Clone the repository:
```bash
git clone https://github.com/your-username/twitter-gnn-sentiment.git
cd twitter-gnn-sentiment
Install dependencies:

bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch_geometric transformers openai numpy pandas scikit-learn networkx matplotlib seaborn tqdm
Note: For OpenAI keyword augmentation, set your API key:

▶ Usage
Data Preparation
Place tweet JSON files (zomato_twitter.json, india.json, etc.) in the root directory.

Running Notebooks
RestructuredGNNwithKeywordsFinal.ipynb – small datasets, clustering + keyword-based restructuring.

ModelTraining.ipynb – large datasets, full training loop.

🔄 Example Workflow
Load JSON data

Generate BERT embeddings + RoBERTa sentiment scores

(Restructured only) Cluster tweets & extract keywords

Build HeteroData graph

Train / run inference with GNN

Visualize results

🚀 Restructured Enhancements
Adds keyword integration via CountVectorizer

Enhances connectivity with keyword-based edges for better sentiment propagation

⚠ Limitations
Assumes CUDA (falls back to CPU)

Handles truncated texts via chunking

OpenAI API usage may incur costs
