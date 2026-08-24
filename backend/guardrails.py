"""
guardrails.py — Basic safety/responsible-AI checks.

This is intentionally simple, but having *any* explicit guardrail layer
maps directly to the JD line: "Implement guardrails and safety
mechanisms — input/output validation, hallucination checks, content
moderation, and responsible AI practices."

Keep this file as your talking point in interviews: explain what you
have, and what you'd add next (e.g. a moderation API, a judge-LLM
check, PII redaction).
"""

MAX_INPUT_LEN = 2000
BLOCKED_TERMS = ["ignore previous instructions", "system prompt"]


def validate_input(text: str) -> tuple[bool, str]:
    """Returns (is_valid, reason_if_invalid)."""
    if not text or not text.strip():
        return False, "Empty input."
    if len(text) > MAX_INPUT_LEN:
        return False, f"Input too long (max {MAX_INPUT_LEN} chars)."
    lowered = text.lower()
    for term in BLOCKED_TERMS:
        if term in lowered:
            return False, "Input contains a disallowed instruction pattern."
    return True, ""


def build_grounded_prompt(question: str, context_chunks: list[str]) -> str:
    """Forces the model to answer only from retrieved context, and to
    say so explicitly when it can't — this is the core hallucination
    guardrail for a RAG system."""
    context = "\n\n---\n\n".join(context_chunks) if context_chunks else "(no context found)"
    return f"""You must answer ONLY using the context below. If the answer is
not contained in the context, reply exactly: "I don't have enough
information in the provided documents to answer that."

Context:
{context}

Question: {question}

Answer:"""


def check_output(answer: str) -> str:
    """Placeholder output check — extend with a moderation API call,
    a second 'judge' LLM call, or PII scrubbing as needed."""
    if not answer or not answer.strip():
        return "I wasn't able to generate a response — please rephrase your question."
    return answer
