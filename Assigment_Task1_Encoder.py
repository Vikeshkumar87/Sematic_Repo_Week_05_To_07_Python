#
import argparse
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, CrossEncoder
# SentenceTransformer is for bi-encoder encoding, CrossEncoder is for re-ranking

from sklearn.metrics.pairwise import cosine_similarity
# for computing cosine similarity between vectors

# ─── Configuration ────────────────────────────────────────────────────────────────────────────
TOP_K          = 5       # top results to return per method
RETRIEVE_K     = 50      # candidates fetched before cross-encoder re-ranking
DATASET_SAMPLE = 500     # keep small to control cost & speed

parser = argparse.ArgumentParser()
parser.add_argument("--query", default="app crashes frequently and loses all my data")
args = parser.parse_args()
QUERY = args.query

# ─── 1. Load app_reviews dataset from Hugging Face ────────────────────────────────────────────
print("Loading app_reviews dataset ...")
dataset = load_dataset("sealuzh/app_reviews", split="train") 
# load the "app_reviews" dataset from Hugging Face, using the "train" split

reviews = [row["review"] for row in dataset.select(range(DATASET_SAMPLE))]
# select the first DATASET_SAMPLE rows from the dataset and extract the "review" field into a list.

print(f"Loaded {len(reviews)} reviews.\n")
BI_MODEL    = SentenceTransformer("all-MiniLM-L6-v2")
CROSS_MODEL = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# ─── Helper: pretty-print results ──────────────────────────────────────────────────────────────────────────────────
def print_results(title, results):
    print(f"\n{'='*65}") # print a line of 65 equal signs for formatting
    print(f"  {title}")
    print(f"{'='*65}") # print another line of 65 equal signs for formatting

    for rank, (score, text) in enumerate(results, 1):
        preview = text[:120].replace("\n", " ") 
        # take the first 120 characters of the text and replace newlines with spaces for a clean preview
        print(f"  {rank}. [Score: {score:>7.4f}]  {preview}...")
        # print the rank, score (formatted to 4 decimal places), and the preview of the text

# ═══════════════════════════════════════════════════════════════════════════════
# METHOD 1 – Open-source Bi-Encoder ONLY  (no cross-encoder), Open sourece encoder without cross encoder re-ranking.
# Sematic search using only a bi-encoder (no cross-encoder re-ranking). Fast but less precise.
# ═══════════════════════════════════════════════════════════════════════════════
def method1_opensource_biencoder(query, docs, top_k=TOP_K, model=BI_MODEL):
    """
    Encodes all docs and the query with a bi-encoder, then ranks by
    cosine similarity. Fast but less precise than re-ranking.
    """
    doc_embs    = model.encode(docs, show_progress_bar=True, convert_to_numpy=True)
    # encode all the documents into embeddings (vectors) using the bi-encoder model, with a progress bar and convert the output to numpy arrays
    q_emb       = model.encode([query], convert_to_numpy=True) 
    # encode the query into an embedding (vector) using the bi-encoder model, and convert the output to a numpy array
    scores      = cosine_similarity(q_emb, doc_embs)[0] 
    # compute the cosine similarity between the query embedding and all document embeddings, resulting in a score for each document
    top_indices = np.argsort(scores)[::-1][:top_k] 
    # get the indices of the top_k highest scores, sorted in descending order
    return [(float(scores[i]), docs[i]) for i in top_indices]
    # return a list of tuples containing the score and corresponding document for the top_k results

# ═══════════════════════════════════════════════════════════════════════════════
# METHOD 2 – Open-source Bi-Encoder + Cross-Encoder re-ranking
# ═══════════════════════════════════════════════════════════════════════════════
def method2_opensource_crossencoder(query, docs, top_k=TOP_K, retrieve_k=RETRIEVE_K, bi_model=BI_MODEL, cross_model=CROSS_MODEL):
    """
    Step 1: bi-encoder retrieves top-retrieve_k candidates quickly.
    Step 2: cross-encoder re-ranks those candidates more precisely.
    """
    # Bi-encoder retrieval
    doc_embs   = bi_model.encode(docs, show_progress_bar=True, convert_to_numpy=True)
    q_emb      = bi_model.encode([query], convert_to_numpy=True)
    bi_scores  = cosine_similarity(q_emb, doc_embs)[0]
    cand_idx   = np.argsort(bi_scores)[::-1][:retrieve_k]
    # indices of top retrieve_k candidates :: sorted by bi-encoder scores and ::-1 for descending order
    candidates = [docs[i] for i in cand_idx] # get the candidate documents based on the indices

    # Cross-encoder re-ranking
    pairs        = [[query, c] for c in candidates]
    cross_scores = cross_model.predict(pairs)
    reranked_idx = np.argsort(cross_scores)[::-1][:top_k]
    return [(float(cross_scores[i]), candidates[i]) for i in reranked_idx]

# ═══════════════════════════════════════════════════════════════════════════════
# Accuracy Comparison helpers
# ═══════════════════════════════════════════════════════════════════════════════
def jaccard(results_a, results_b):
    """Fraction of top-K results shared between two methods (0 = none, 1 = all)."""
    set_a = {text for _, text in results_a}
    set_b = {text for _, text in results_b}
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)

def avg_score(results):
    return np.mean([s for s, _ in results])

# ─── Run Methods 1 & 2 ─────────────────────────────────────────────────────────────────────────────────────────────
print(f'Query: "{QUERY}"\n')

print("Method 1: Open-source Bi-Encoder (no cross-encoder) ...")
r1 = method1_opensource_biencoder(QUERY, reviews)
print_results("Method 1 — Open-source Bi-Encoder only", r1)

print("\nMethod 2: Open-source Bi-Encoder + Cross-Encoder ...")
r2 = method2_opensource_crossencoder(QUERY, reviews)
print_results("Method 2 — Open-source Bi-Encoder + Cross-Encoder", r2)

# ─── Accuracy / Difference Summary ────────────────────────────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print("  ACCURACY COMPARISON SUMMARY  (Methods 1 & 2)")
print(f"{'='*65}")
print(f"  {'Method':<48} {'Avg Score':>10}")
print(f"  {'-'*58}")
for name, res in [
    ("Method 1 — OS Bi-Encoder only",            r1),
    ("Method 2 — OS Bi-Encoder + Cross-Encoder", r2),
]:
    print(f"  {name:<48} {avg_score(res):>10.4f}")

print(f"\n  {'Result Overlap (Jaccard) between methods'}")
print(f"  {'-'*58}")
print(f"  {'M1 vs M2  (no-CE vs with-CE — impact of re-ranking)':<48} {jaccard(r1, r2):>10.2f}")

print("\nDone.")
