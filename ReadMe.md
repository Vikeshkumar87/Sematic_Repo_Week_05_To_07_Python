# Semantic Search — Bi-Encoder vs Cross-Encoder

A Python script that demonstrates and compares two semantic search methods on the [sealuzh/app_reviews](https://huggingface.co/datasets/sealuzh/app_reviews) dataset from Hugging Face.

---

## Overview

Given a natural language query, the script retrieves the most relevant app reviews using two different retrieval strategies and then compares their accuracy.

| Method | Description |
|--------|-------------|
| **Method 1** | Bi-Encoder only — fast semantic search using cosine similarity |
| **Method 2** | Bi-Encoder + Cross-Encoder re-ranking — slower but more precise |

---

## How It Works

### Method 1 — Bi-Encoder Only
1. Encodes all documents and the query using `all-MiniLM-L6-v2`
2. Ranks results by **cosine similarity**
3. Returns top-K results

### Method 2 — Bi-Encoder + Cross-Encoder Re-ranking
1. Bi-encoder retrieves the top `RETRIEVE_K` (50) candidates quickly
2. **Cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-ranks those candidates with higher precision
3. Returns top-K re-ranked results

### Accuracy Comparison
- **Average Score** — mean relevance score per method
- **Jaccard Similarity** — fraction of overlapping top-K results between the two methods (0 = no overlap, 1 = identical)

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `TOP_K` | `5` | Number of top results to return |
| `RETRIEVE_K` | `50` | Candidates fetched before cross-encoder re-ranking |
| `DATASET_SAMPLE` | `500` | Number of reviews loaded from the dataset |
| `QUERY` | `"app crashes frequently and loses all my data"` | Search query |

---

## Requirements

- Python 3.12+
- Virtual environment (`.venv`)

### Install dependencies

```bash
# Create and activate the virtual environment
& "C:\Users\<user>\.local\bin\python3.12.exe" -m venv .venv
.venv\Scripts\Activate.ps1

# Install packages
pip install -r requirements.txt
```

### `requirements.txt`

```
numpy
datasets
sentence-transformers
scikit-learn
```

---

## Usage

```bash
.venv\Scripts\Activate.ps1
python Assigment_Task1_Encoder.py
```

### Sample Output

```
Loading app_reviews dataset ...
Loaded 500 reviews.

Query: "app crashes frequently and loses all my data"

Method 1: Open-source Bi-Encoder (no cross-encoder) ...

=================================================================
  Method 1 — Open-source Bi-Encoder only
=================================================================
  1. [Score:  0.6123]  The app keeps crashing and I lost all my progress...

Method 2: Open-source Bi-Encoder + Cross-Encoder ...

=================================================================
  Method 2 — Open-source Bi-Encoder + Cross-Encoder
=================================================================
  1. [Score:  9.8741]  The app keeps crashing and I lost all my progress...

=================================================================
  ACCURACY COMPARISON SUMMARY  (Methods 1 & 2)
=================================================================
  Method                                           Avg Score
  ----------------------------------------------------------
  Method 1 — OS Bi-Encoder only                      0.5800
  Method 2 — OS Bi-Encoder + Cross-Encoder            8.1200

  Result Overlap (Jaccard) between methods
  ----------------------------------------------------------
  M1 vs M2  (no-CE vs with-CE — impact of re-ranking)      0.40
```

---

## Models Used

| Role | Model |
|------|-------|
| Bi-Encoder | `sentence-transformers/all-MiniLM-L6-v2` |
| Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

> Both models are downloaded automatically from Hugging Face on first run.

---

## Project Structure

```
.
├── Assigment_Task1_Encoder.py   # Main script
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── .venv/                       # Virtual environment (not committed)
```