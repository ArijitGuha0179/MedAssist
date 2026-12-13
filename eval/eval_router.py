import argparse, json, time
from pathlib import Path

from routing.router import get_router
from routing.semantic_router import SemanticRouter

QUERIES = Path(__file__).parent / "queries.json"
# Accuracy is the number of questions routed correctly divided by the total number of questions.
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--router", choices=["logical", "semantic"], default="semantic")
    p.add_argument("--sleep", type=float, default=0.0)   # ~2.0 for logical (Groq rate limit)
    args = p.parse_args()

    if args.router == "logical":
        router = get_router()
        predict = lambda q: router.invoke({"question": q}).datasource
    else:
        predict = SemanticRouter().route

    queries = json.loads(QUERIES.read_text())
    correct = 0
    total_time = 0.0               # routing time only: excludes router setup and the sleeps
    for q in queries:
        start = time.perf_counter()
        try:
            pred = predict(q["question"])
        except Exception:          # a failed LLM call counts as wrong
            pred = None
        total_time += time.perf_counter() - start
        correct += pred == q["expected_route"]
        time.sleep(args.sleep)

    n = len(queries)
    print(f"{args.router} router accuracy: {correct}/{n} = {correct/n:.3f}")
    print(f"{args.router} router runtime: {total_time:.2f}s total, "
          f"{1000 * total_time / n:.1f} ms per question")

if __name__ == "__main__":
    main()