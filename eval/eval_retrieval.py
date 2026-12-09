import argparse
import json
from pathlib import Path

from eval.metrics import (average_precision, hit_at_k, recall_at_k,
                          reciprocal_rank, relevant_flags)
from retrieval.basic import get_retriever

QUERIES = Path(__file__).parent / "queries.json"

def evaluate(retriever,queries,k):
    results = []
    for q in queries:
        question = q["question"]
        relevant_files = q["relevant_files"]
        retrieved_docs = retriever.invoke(question)[:k]
        retrieved_files = [d.metadata["file"] for d in retrieved_docs]
        flags = relevant_flags(retrieved_files,relevant_files)
        id=q["id"]
        results.append({
            "id": id,
            "retrieved_files": retrieved_files,
            "question": question,
            "flags": flags,
            "hit_at_k": hit_at_k(flags),
            "recall_at_k": recall_at_k(flags,len(relevant_files)),
            "reciprocal_rank": reciprocal_rank(flags),
            "average_precision": average_precision(flags,len(relevant_files)),
        })
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    k = parser.parse_args().k

    queries = [q for q in json.loads(QUERIES.read_text()) if q["relevant_files"]]  
    rows = evaluate(get_retriever(k), queries, k)          # build retriever ONCE

    n = len(rows)
    avg = lambda key: sum(r[key] for r in rows) / n
    print(f"Retriever eval on {n} questions (k={k})")
    print(f"hit@{k}:    {avg('hit_at_k'):.3f}")
    print(f"MRR:      {avg('reciprocal_rank'):.3f}")
    print(f"recall@{k}: {avg('recall_at_k'):.3f}")
    print(f"MAP:      {avg('average_precision'):.3f}")

    misses = [r for r in rows if r["hit_at_k"] == 0]
    print(f"\nMisses ({len(misses)}):")
    for r in misses:
        print(f"  {r['id']}: {r['question']}\n      got: {r['retrieved_files']}")


if __name__ == "__main__":
    main()