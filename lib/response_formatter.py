FALLBACK_MESSAGE = (
    "The approved customer success documents do not contain enough information "
    "to answer that question. Review the relevant policy or contact a supervisor "
    "before acting on this request."
)


def format_sources(context_chunks):
    """Return unique, traceable source metadata."""

    sources = []
    seen = set()

    for chunk in context_chunks:
        if not isinstance(chunk, dict):
            continue

        chunk_id = chunk.get("id")
        source_id = chunk.get("source_id") or chunk_id

        if not source_id:
            continue

        key = (source_id, chunk_id)

        if key in seen:
            continue

        seen.add(key)

        sources.append({
            "id": source_id,
            "title": chunk.get("title"),
            "category": chunk.get("category"),
            "section": chunk.get("section"),
            "chunk_id": chunk_id
        })

    return sources


def format_success_response(answer, sources):
    """Build a successful RAG response."""

    return {
        "answer": answer.strip(),
        "sources": list(sources)
    }


def format_fallback_response(question=None):
    """Return a safe answer when no usable context exists."""

    return {
        "answer": FALLBACK_MESSAGE,
        "sources": []
    }


def format_error_response(error, message):
    """Build a consistent API error response."""

    return {
        "error": error,
        "message": message
    }
