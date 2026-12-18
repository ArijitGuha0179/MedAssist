
import argparse, json, time
from collections import Counter
from pathlib import Path
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agents.info_agent import build_info_agent
from config import get_small_llm

HERE = Path(__file__).parent
LLM_NODES = {"plan", "grade_documents", "transform_query", "generate", "fallback"}   # one LLM call each

def expected_route(q):        # what the planner should pick (no label in queries.json, so derived here)
    if q["id"] == "q29":
        return "departments"
    return "multi" if q["id"] in {"q61", "q62", "q63", "q64", "q65"} else "single"

class Verdict(BaseModel):
    """Is the assistant's answer correct compared with the expected answer?"""
    reason: str = Field(description="one short sentence")
    verdict: Literal["correct", "partial", "wrong"] = Field(
        description="correct: gives all the expected facts (extra correct detail is fine); "
                    "partial: some expected facts missing; wrong: contradicts them or doesn't answer")

JUDGE = (ChatPromptTemplate.from_messages([
    ("system", "You grade a hospital help-desk answer against the expected answer. "
               "Judge only the facts, not the wording or the citations."),
    ("human", "QUESTION: {question}\nEXPECTED: {expected}\nANSWER: {answer}"),
]) | get_small_llm().with_structured_output(Verdict)).with_retry(stop_after_attempt=3)   # 20b sometimes returns no tool call (Groq 400)

def judge(question, expected, answer):
    try:
        return JUDGE.invoke({"question": question, "expected": expected, "answer": answer})
    except Exception as e:                         # still failing after 3 tries: don't lose the whole run
        return Verdict.model_construct(verdict="unscored", reason=f"judge failed: {type(e).__name__}")

def run_one(agent, question):
    path, out = [], {}
    for update in agent.stream({"question": question}, stream_mode="updates"):
        for node, upd in update.items():
            path.append(node)
            out.update(upd or {})
    return path, out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="only these question ids")
    ap.add_argument("--sleep", type=float, default=2.0)     # Groq free-tier rate limit
    args = ap.parse_args()

    qs = [q for q in json.loads((HERE / "queries.json").read_text()) if q["expected_route"] == "info"]
    if args.ids:
        qs = [q for q in qs if q["id"] in args.ids]
    agent, rows = build_info_agent(), []
    for q in qs:
        print(f"\n{q['id']}: {q['question']}")
        t = time.perf_counter()
        path, out = run_one(agent, q["question"])
        secs = time.perf_counter() - t
        v = judge(q["question"], q["expected_answer"], out.get("answer", ""))
        row = {"id": q["id"], "question": q["question"], "expected": q["expected_answer"],
               "answer": out.get("answer", ""), "route": out.get("route"), "expected_route": expected_route(q),
               "path": path, "llm_calls": sum(n in LLM_NODES for n in path),
               "skipped_grader": "generate" in path and "grade_documents" not in path,
               "rewrites": path.count("transform_query"), "verdict": v.verdict, "reason": v.reason,
               "seconds": round(secs, 1)}
        rows.append(row)
        print(f"  route={row['route']} calls={row['llm_calls']} verdict={v.verdict} ({v.reason})")
        time.sleep(args.sleep)

    n = len(rows)
    verdicts = Counter(r["verdict"] for r in rows)
    rescued = [r["id"] for r in rows if r["rewrites"] and "generate" in r["path"] and r["verdict"] != "wrong"]
    print("\n==== summary ====")
    print(f"questions: {n}")
    print(f"verdicts: {dict(verdicts)}  accuracy (correct): {verdicts['correct']}/{n}")
    print(f"planner: {sum(r['route'] == r['expected_route'] for r in rows)}/{n} routes as expected "
          f"{[(r['id'], r['route']) for r in rows if r['route'] != r['expected_route']]}")
    print(f"grader skipped (confidence > 0.5): {sum(r['skipped_grader'] for r in rows)}/{n}")
    print(f"rewrite ran: {sum(bool(r['rewrites']) for r in rows)}  rescued by a rewrite: {rescued}")
    print(f"LLM calls per question (agent only, judge excluded): {sum(r['llm_calls'] for r in rows) / max(n, 1):.2f}")
    (HERE / "info_agent_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print("details: eval/info_agent_results.json")

if __name__ == "__main__":
    main()
