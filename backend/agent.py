"""
agent.py — The agentic core, built with LangGraph.

This maps directly to the JD's top requirement: "Design and develop
agentic AI solutions using modern frameworks (e.g., LangChain,
LangGraph, ...)".

Graph shape:

    [router] -> decides: does this need document context, a web
                search, or is it a direct question?
       |
       +--> [retrieve_node]  (pulls chunks from rag.py, grounds answer)
       +--> [search_node]    (calls a web search tool)
       +--> [direct_node]    (answers directly, no tools)
       |
       v
    [answer]

Start simple with this router pattern — it's easy to explain in an
interview and easy to extend into a "real" multi-agent system later
(e.g. splitting router/retriever/summarizer into separate LLM-backed
agents that hand off to each other).
"""

import os
from typing import TypedDict, Literal
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from duckduckgo_search import DDGS

from .rag import retrieve
from .guardrails import build_grounded_prompt, check_output

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
llm = ChatOpenAI(model=MODEL_NAME, temperature=0.2)


class AgentState(TypedDict):
    question: str
    route: str
    context: list[str]
    answer: str


# ---- Tools ----

def web_search_tool(query: str, max_results: int = 3) -> str:
    """Real tool call #1: live web search."""
    with DDGS() as ddgs:
        hits = list(ddgs.text(query, max_results=max_results))
    if not hits:
        return "No web results found."
    return "\n".join(f"- {h['title']}: {h['body']}" for h in hits)


def summarize_tool(text: str) -> str:
    """Real tool call #2: summarize arbitrary text with the LLM."""
    prompt = f"Summarize the following in 3 bullet points:\n\n{text}"
    return llm.invoke(prompt).content


# ---- Graph nodes ----

def router_node(state: AgentState) -> AgentState:
    q = state["question"].lower()
    if any(w in q for w in ["latest", "today", "current", "news", "recent"]):
        state["route"] = "search"
    elif any(w in q for w in ["document", "doc", "uploaded", "file", "notes"]):
        state["route"] = "retrieve"
    else:
        state["route"] = "retrieve"  # default: try the knowledge base first
    return state


def retrieve_node(state: AgentState) -> AgentState:
    chunks = retrieve(state["question"])
    state["context"] = [c["content"] for c in chunks]
    prompt = build_grounded_prompt(state["question"], state["context"])
    state["answer"] = llm.invoke(prompt).content
    return state


def search_node(state: AgentState) -> AgentState:
    results = web_search_tool(state["question"])
    prompt = f"Based on these search results, answer the question concisely.\n\n{results}\n\nQuestion: {state['question']}"
    state["answer"] = llm.invoke(prompt).content
    return state


def route_selector(state: AgentState) -> Literal["retrieve", "search"]:
    return state["route"]


def finalize_node(state: AgentState) -> AgentState:
    state["answer"] = check_output(state["answer"])
    return state


# ---- Build the graph ----

def build_agent():
    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("search", search_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges("router", route_selector, {
        "retrieve": "retrieve",
        "search": "search",
    })
    graph.add_edge("retrieve", "finalize")
    graph.add_edge("search", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()


_agent = None


def run_agent(question: str) -> dict:
    global _agent
    if _agent is None:
        _agent = build_agent()
    result = _agent.invoke({"question": question, "route": "", "context": [], "answer": ""})
    return {"answer": result["answer"], "context_used": result.get("context", [])}
