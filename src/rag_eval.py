# rag_eval.py

import json
from pathlib import Path
from statistics import mean

from app.embeddings import EmbeddingModel
from app.vectorstore import ChromaVectorStore
from app.analyzer import analyze_text
from app.predictor import generate_questions_from_topics
from app.config import CHROMA_DB_DIR

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
GT_FILE = EVAL_DIR / "gt_retrieval.json"

def load_ground_truth():
    with open(GT_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def extract_ids(result):
    if isinstance(result, dict) and "ids" in result:
        if isinstance(result["ids"], list) and len(result["ids"]) > 0:
            if isinstance(result["ids"][0], list):
                return result["ids"][0]
            return result["ids"]
    return []

def precision_at_k(retrieved, relevant, k):
    if not retrieved:
        return 0.0
    return sum(1 for r in retrieved[:k] if r in relevant) / k

def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0
    return sum(1 for r in retrieved[:k] if r in relevant) / len(relevant)

def mrr(retrieved, relevant):
    for i, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1 / i
    return 0.0

def overlap(a, b):
    A = set(a.lower().split())
    B = set(b.lower().split())
    if not B:
        return 0.0
    return len(A & B) / len(B)

def run_rag_eval(top_k=5):
    print("\nRunning RAG Evaluation...\n")

    gt = load_ground_truth()
    embed = EmbeddingModel()
    vstore = ChromaVectorStore(db_path=CHROMA_DB_DIR)

    all_p, all_r, all_m, all_ctx, all_ans = [], [], [], [], []

    for paper_id, queries in gt.items():
        print(f"\n--- Paper: {paper_id} ---")

        for item in queries:
            query = item["query"]
            relevant_ids = item["relevant_ids"]

            results = vstore.search(query, top_k=top_k)
            retrieved_ids = extract_ids(results)

            P = precision_at_k(retrieved_ids, relevant_ids, top_k)
            R = recall_at_k(retrieved_ids, relevant_ids, top_k)
            M = mrr(retrieved_ids, relevant_ids)

            all_p.append(P)
            all_r.append(R)
            all_m.append(M)

            print(f"\nQuery: {query}")
            print(f"Retrieved: {retrieved_ids}")
            print(f"Relevant: {relevant_ids}")
            print(f"Precision@{top_k}: {P:.3f}  Recall@{top_k}: {R:.3f}  MRR: {M:.3f}")

            if "documents" in results:
                context_text = " ".join(results["documents"][0])
                ctx = overlap(context_text, " ".join(relevant_ids))
                ans = overlap(context_text, query)

                all_ctx.append(ctx)
                all_ans.append(ans)

                print(f"Context score: {ctx:.3f}")
                print(f"Answer score: {ans:.3f}")

    print("\n===== FINAL RAG SCORES =====")
    print(f"Avg Precision: {mean(all_p):.3f}")
    print(f"Avg Recall:    {mean(all_r):.3f}")
    print(f"Avg MRR:       {mean(all_m):.3f}")
    print(f"Context Score: {mean(all_ctx):.3f}")
    print(f"Answer Score:  {mean(all_ans):.3f}")

if __name__ == "__main__":
    run_rag_eval()
