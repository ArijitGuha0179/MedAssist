from datetime import date
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.errors import GraphRecursionError

from config import get_llm
from tools.hospital_tools import search_docs, find_doctor, check_slots, medicine_stock,bed_vacancy, lab_report_status

TOOLS = [search_docs, find_doctor, check_slots, medicine_stock, bed_vacancy, lab_report_status]
SYSTEM = SystemMessage(f"""You are MediAssist for City Care Government Hospital, Kolkata. All services are free.
Use the tools for any fact about doctors, slots, medicines or hospital rules; never invent them.
For a date like "tomorrow", work out YYYY-MM-DD from today. If a tool finds nothing, say so.
Today is {date.today():%A, %Y-%m-%d}.""")

llm= get_llm()
llm_with_tools = llm.bind_tools(TOOLS)

def agent(state: MessagesState):
    reply = llm_with_tools.invoke([SYSTEM] + state["messages"])
    return {"messages": [reply]}          

def build_graph():
    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)   # → "tools" or END
    g.add_edge("tools", "agent")                         # the loop
    return g.compile()

MAX_TOOL_STEPS = len(TOOLS)

def run(graph, question: str) -> str:
    config = {"recursion_limit": 2 * MAX_TOOL_STEPS + 1}
    last = None
    try:
        for update in graph.stream({"messages": [("user", question)]}, config,
                                   stream_mode="updates"):
            for node, out in update.items():          # one line per node run = your step log
                for m in out["messages"]:
                    print(f"[{node}]", getattr(m, "tool_calls", None) or m.content[:200])   # ToolMessage has no tool_calls
                    last = m
    except GraphRecursionError:
        return "Sorry, I couldn't finish that. Please contact the help desk."
    return last.content

if __name__ == "__main__":
    graph = build_graph()
    open("agents/react_graph.mmd", "w").write(graph.get_graph().draw_mermaid())
    questions = [
        "Is paracetamol available?",                                         # medicine_stock
        "My knee hurts, which doctor sees patients on Wednesday?",           # find_doctor
        "Any free slot with Dr. Arindam Sen on 2026-12-18?",                 # check_slots
        "I have chest pain, find me a cardiologist and a free slot tomorrow",  # find_doctor -> check_slots
        "What are the visiting hours?",                                      # search_docs
        "Are any ICU beds free?",                                            # bed_vacancy
        "Is my lab report ready? My OPD number is 12345.",                   # lab_report_status
        "Hello!",                                                            # no tool
    ]
    for q in questions:
        print(q, "→", run(graph, q))