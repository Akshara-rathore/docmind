# DocMind — Multi-Agent RAG Research Assistant

A pure-Python agentic AI system: upload documents, ask questions, and
get answers grounded in your own content — with the agent able to
fall back to a live web search when the question needs current
information.

## Architecture

```
frontend/app.py  (Streamlit UI)
        |
        v
backend/main.py  (FastAPI: /upload, /ask)
        |
        +--> backend/rag.py        (chunk -> embed -> Chroma vector store)
        +--> backend/agent.py      (LangGraph router + tools: web search, summarizer)
        +--> backend/guardrails.py (input validation, grounded-answer prompting)
        +--> backend/db.py         (SQLite: documents + chat history)
```

**Flow for a question:**
1. Input is validated (`guardrails.py`)
2. The LangGraph router (`agent.py`) decides: does this need the
   document knowledge base, or a live web search?
3. The chosen node retrieves context and asks the LLM to answer
   *only* from that context (hallucination guardrail)
4. Answer + question are logged to SQLite for session history

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your OPENAI_API_KEY
```

## Run

Terminal 1 — backend:
```bash
uvicorn backend.main:app --reload
```

Terminal 2 — frontend:
```bash
streamlit run frontend/app.py
```

Open the Streamlit URL, upload a PDF/TXT in the sidebar, then ask
questions in the chat box.

## What each piece demonstrates

| JD requirement                          | Where it lives                     |
|------------------------------------------|-------------------------------------|
| Agentic frameworks (LangGraph)            | `backend/agent.py`                  |
| RAG + vector DB (Chroma)                  | `backend/rag.py`                    |
| Tool / function calling                   | `web_search_tool`, `summarize_tool` in `agent.py` |
| Guardrails / responsible AI               | `backend/guardrails.py`             |
| FastAPI / REST APIs                       | `backend/main.py`                   |
| SQL / basic data engineering              | `backend/db.py`                     |
| System design (multi-service)             | Streamlit UI ↔ FastAPI ↔ Chroma ↔ SQLite |

## Next steps / ideas to extend

- Swap the single router for true multi-agent handoff (a
  "retriever agent" and "critic agent" that talk to each other)
- Add a moderation API call in `guardrails.check_output`
- Add streaming responses (FastAPI `StreamingResponse` + Streamlit
  `st.write_stream`)
- Deploy backend on Render/Railway, frontend on Streamlit Cloud
- Swap OpenAI for a free-tier model (Groq, Ollama locally) to keep
  running costs at zero

## Tech stack

Python · FastAPI · LangChain · LangGraph · ChromaDB · SQLite ·
SQLAlchemy · Streamlit
