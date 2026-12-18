from functools import lru_cache
from typing import Literal, TypedDict
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from config import get_llm, get_small_llm


TOP_N = 20          # hybrid search returns 20 candidates
KEEP = 4            # the reranker keeps the best 4
THRESHOLD = 0.5     # raw cross-encoder score (from the eval: only 1 of 25 off-topic chunks is above it)
MAX_RETRIES = 2

class CragState(TypedDict):
    question: str            # the current search query (changes when rewritten)
    original_question: str   # the patient's words: score, grade and answer against THIS
    documents: list[Document]
    scores: list[float]      # cross-encoder scores of `documents`, best first
    answer: str
    retries: int
    route: str               #  "single" | "multi" | "departments"
    sub_questions: list[str] # multi only: the parts, each searched separately
    confidence: float        # best rerank score (multi: the weakest part's best); route_after_rerank uses it

class InfoInput(TypedDict):    # what the supervisor  passes in
    question: str

class InfoOutput(TypedDict):   # what it gets back; documents, scores and retries stay inside the subgraph
    answer: str
    route: str
# lru_cache is used to avoid reloading the retriever and cross-encoder models on every call, which can be expensive.
@lru_cache(maxsize=1)
def _retriever():
    from retrieval.hybrid import get_hybrid_retriever
    return get_hybrid_retriever(k=TOP_N, n_queries=TOP_N)

@lru_cache(maxsize=1)
def _cross_encoder():
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder
    return HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                                   model_kwargs={"device": "cpu"})
@lru_cache(maxsize=1)
def _departments() -> str:
    import sqlite3
    from config import DB_PATH
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as c:
        return ", ".join(r[0] for r in c.execute("SELECT DISTINCT department FROM doctors ORDER BY 1"))

HOSPITAL_FACTS = ("Complete list of City Care departments (there are no others): {departments}. "
                  "If the patient asks about a department or specialty that is not in this list, "
                  "say clearly that the hospital does not have it, and list the departments it does have.")

def retrieve(state):
    return {"documents": _retriever().invoke(state["question"])}
## Re-ranker to calculate cross-encoder scores and keep the best few documents. The cross-encoder is a model that takes a pair of texts (question and document) and outputs a relevance score.
def rerank(state):
    docs = state["documents"]
    scores = _cross_encoder().score([(state["original_question"], d.page_content) for d in docs])
    ranked = sorted(zip(scores, docs), key=lambda p: p[0], reverse=True)[:KEEP]
    print(f"  rerank: best={ranked[0][0]:.2f}")
    return {"documents": [d for _, d in ranked],
            "scores": [float(s) for s, _ in ranked],    # float(): the scores come back as numpy numbers
            "confidence": float(ranked[0][0])}
## Planner to decide how to answer the question: single, multi or departments. Multi questions are split into 2-3 sub-questions, each answerable on its own. The planner uses a small LLM to decide the route and generate sub-questions if needed. 
class Plan(BaseModel):
    """How to answer a hospital information question."""
    route: Literal["single", "multi", "departments"] = Field(description="the answering strategy")
    sub_questions: list[str] = Field(default_factory=list,
                                     description="only for multi: 2-3 self-contained sub-questions")

PLAN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Decide how to answer a patient's question about City Care Government Hospital.\n"
               "- departments: asks whether the hospital has a department or specialty, or for the list of departments.\n"
               "- multi: asks two or more SEPARATE things (e.g. 'cardiology timings, and is parking free?'). "
               "Split it into 2-3 sub-questions, each answerable on its own.\n"
               "- single: everything else, including long questions that ask one thing."),
    ("human", "{question}"),
])
planner = PLAN_PROMPT | get_small_llm().with_structured_output(Plan)

def plan(state):
    q = state["question"]
    p = planner.invoke({"question": q})
    subs = p.sub_questions[:3] if p.route == "multi" and len(p.sub_questions) > 1 else []
    route = "departments" if p.route == "departments" else ("multi" if subs else "single")
    print(f"  plan: {route} {subs}")
    return {"route": route, "sub_questions": subs, "original_question": q, "retries": 0}

def route_after_plan(state) -> Literal["retrieve", "retrieve_multi", "fallback"]:
    return {"single": "retrieve", "multi": "retrieve_multi", "departments": "fallback"}[state["route"]]

KEEP_PER_PART = 2       # 3 parts × 2 = at most 6 chunks for the generator

def retrieve_multi(state):
    docs, bests, seen = [], [], set()
    for sq in state["sub_questions"]:
        cands = _retriever().invoke(sq)
        scores = _cross_encoder().score([(sq, d.page_content) for d in cands])
        ranked = sorted(zip(scores, cands), key=lambda p: p[0], reverse=True)[:KEEP_PER_PART]
        bests.append(float(ranked[0][0]))
        for _, d in ranked:
            if d.page_content not in seen:          # two parts can retrieve the same chunk
                seen.add(d.page_content); docs.append(d)
    print(f"  multi: best per part = {[round(b, 2) for b in bests]}")
    return {"documents": docs, "confidence": min(bests)}   # the weakest part decides

## LLM Grader



class Grades(BaseModel):
    """Which chunks help answer the question?"""
    relevant_ids: list[int] = Field(description="ids of the chunks that contain information answering the question")

GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You check which hospital document chunks help answer a patient's question. "
               "Return the ids of chunks that contain information that answers it, even partly. "
               "Same topic is not enough. Return an empty list if none help. Do not answer the question."),
    ("human", "Question: {question}\n\nChunks:\n{chunks}"),
])
grader = GRADE_PROMPT | get_small_llm().with_structured_output(Grades)   # gpt-oss-20b: own quota

def grade_documents(state):
    docs = state["documents"]
    chunks = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs))
    g = grader.invoke({"question": state["original_question"], "chunks": chunks})   # ONE call for all chunks
    kept = [docs[i] for i in sorted(set(g.relevant_ids)) if 0 <= i < len(docs)]
    print(f"  grader: {len(kept)}/{len(docs)} relevant")
    return {"documents": kept}

from langchain_core.output_parsers import StrOutputParser
from rag.chain import prompt as rag_prompt, format_docs

REWRITE_PROMPT = ChatPromptTemplate.from_template(
    "Rewrite this patient question so it finds the right City Care Hospital document. "
    "Use the words a hospital document would use (e.g. 'heart' -> 'Cardiology', "
    "'see my father' -> 'visiting hours'). The search '{previous}' found nothing useful, "
    "so use different words. Return only the new question.\n\nQuestion: {question}")
rewriter = REWRITE_PROMPT | get_small_llm() | StrOutputParser()
answerer = rag_prompt | get_llm() | StrOutputParser()
# Rewrite query
def transform_query(state):
    new_q = rewriter.invoke({"question": state["original_question"], "previous": state["question"]})
    print(f"  rewrite {state['retries'] + 1}: {new_q}")
    return {"question": new_q.strip(), "retries": state["retries"] + 1}
# Generate answer
def generate(state):
    return {"answer": answerer.invoke({"context": format_docs(state["documents"]),
                                       "question": state["original_question"]})}
# Fallback- coudn't find anything useful
FALLBACK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", HOSPITAL_FACTS + " If the question is not about departments, say you couldn't find it "
               "in the hospital's information and give the enquiry desk number 033-4000-1000. "
               "Never give medical advice."),
    ("human", "{question}"),
])
fallback_chain = FALLBACK_PROMPT | get_small_llm() | StrOutputParser()

def fallback(state):
    return {"answer": fallback_chain.invoke({"departments": _departments(),
                                             "question": state["original_question"]})}
# Route b/w generate and LLM grader based on cross-encoder scores and number of relevant documents found. If the reranker finds a document with a score above the threshold, we go straight to generating an answer. If not, we check if the grader found any relevant documents. If it did, we generate an answer. If not, we rewrite the query and try again, up to MAX_RETRIES times. After that, we fallback to a default message.
def route_after_rerank(state) -> Literal["generate", "grade_documents"]:   # used after rerank AND retrieve_multi
    return "generate" if state["confidence"] > THRESHOLD else "grade_documents"
# route after grading b/w generate, transform_query and fallback. If the grader found at least one relevant document, we generate an answer. If not, we check if we have retries left. If we do, we rewrite the query and try again. If not, we fallback to a default message.
def route_after_grade(state) -> Literal["generate", "transform_query", "fallback"]:
    if state["documents"]:
        return "generate"                     # the grader found at least one relevant chunk
    return "transform_query" if state["retries"] < MAX_RETRIES else "fallback"
# building the langGraph
def build_info_agent():
    g = StateGraph(CragState, input_schema=InfoInput, output_schema=InfoOutput)
    for node in (plan, retrieve, retrieve_multi, rerank, grade_documents, transform_query, generate, fallback):
        g.add_node(node.__name__, node)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route_after_plan)       # Day 21: single / multi / departments
    g.add_edge("retrieve", "rerank")
    g.add_conditional_edges("rerank", route_after_rerank)
    g.add_conditional_edges("retrieve_multi", route_after_rerank)
    g.add_conditional_edges("grade_documents", route_after_grade)
    g.add_edge("transform_query", "retrieve")      # the retry loop
    g.add_edge("generate", END)
    g.add_edge("fallback", END)
    return g.compile()

def run(agent, q: str) -> str:
    path, answer = [], ""
    for update in agent.stream({"question": q}, stream_mode="updates"):   # plan fills in the rest
        for node, out in update.items():
            path.append(node)
            answer = out.get("answer", answer)
    print("  path:", " → ".join(path))
    return answer

if __name__ == "__main__":
    agent = build_info_agent()
    open("agents/info_agent.mmd", "w").write(agent.get_graph().draw_mermaid())
    for q in ["What documents do I need for admission?",            # single, skips the grader
              "When can I see my father in the ICU?",                # grader, then generate
              "timing for the heart people?",                        # maybe a rewrite
              "Do you have a cancer (oncology) department?",         # q29: departments → fallback
              "Is there a gym or swimming pool in the hospital?",    # q30: fallback
              "What are the cardiology OPD timings, and is parking free?"]:   # q61: multi
        print("Q:", q, "\nA:", run(agent, q), "\n")