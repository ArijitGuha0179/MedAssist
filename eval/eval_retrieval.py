import argparse
import json
from pathlib import Path

from eval.metrics import (average_precision, hit_at_k, recall_at_k,
                          reciprocal_rank, relevant_flags)
from retrieval.basic import get_retriever
from retrieval.query_translation import get_multi_query_retriever,rag_fusion_search,answer_with_decomposition,get_hyde_retriever
from langchain_core.runnables import RunnableLambda
from retrieval.rerank import rerank_retriever
from retrieval.hybrid import get_hybrid_retriever
from retrieval.multi_representation import get_multi_rep_retriever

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
    parser.add_argument("--retriever", choices=["basic", "multi_query", "rag_fusion", "decomposition", "hyde", "rerank", "hybrid", "multi_rep", "multi_rep_filter"], default="basic")
    args = parser.parse_args()
    k = args.k
    retriever_type = args.retriever
    
    queries = [q for q in json.loads(QUERIES.read_text()) if q["relevant_files"]]  
    if retriever_type == "basic":
        retriever = get_retriever(k)
    elif retriever_type == "multi_query":
        retriever = get_multi_query_retriever(k)
    elif retriever_type == "decomposition":
        retriever = RunnableLambda(lambda q: answer_with_decomposition(q, k))
    elif retriever_type == "hyde":
        retriever = get_hyde_retriever(k)
    elif retriever_type == "hybrid":
        retriever = get_hybrid_retriever(k=k, n_queries=10)
    elif retriever_type == "rerank":
        retriever = rerank_retriever(k=k)
    elif retriever_type == "multi_rep":
        retriever = get_multi_rep_retriever()
    elif retriever_type == "multi_rep_filter":
        # the department filter depends on the question, so build the retriever for each question
        retriever = RunnableLambda(lambda q: get_multi_rep_retriever(q).invoke(q))
    else:
        mq_retriever = get_multi_query_retriever(k)
        retriever=RunnableLambda(lambda question: rag_fusion_search(question, mq_retriever, k))
    rows = evaluate(retriever, queries, k)          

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