CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "customer_success_knowledge"
DEFAULT_TOP_K = 3


class RetrievalError(Exception):
    """Raised when the retrieval service is unavailable."""


def get_chroma_collection(
    path=CHROMA_PATH,
    collection_name=COLLECTION_NAME
):
    """Open the persistent Chroma collection."""

    import chromadb

    client = chromadb.PersistentClient(path=path)

    return client.get_or_create_collection(collection_name)


def _first_group(results, key):
    """Extract the first query's results safely."""

    groups = results.get(key)

    if not isinstance(groups, (list, tuple)) or not groups:
        return []

    group = groups[0]

    if not isinstance(group, (list, tuple)):
        return []

    return group


def _value_at(values, index, default=None):
    """Read an optional result without losing index alignment."""

    return values[index] if index < len(values) else default


def format_chroma_results(results):
    """Normalize nested Chroma results into context chunks."""

    if not isinstance(results, dict):
        return []

    ids = _first_group(results, "ids")
    documents = _first_group(results, "documents")
    metadatas = _first_group(results, "metadatas")
    distances = _first_group(results, "distances")

    chunks = []

    for index, text in enumerate(documents):
        if not isinstance(text, str) or not text.strip():
            continue

        metadata = _value_at(metadatas, index, {})

        if not isinstance(metadata, dict):
            metadata = {}

        chunks.append({
            "id": _value_at(ids, index),
            "text": text.strip(),
            "source_id": metadata.get("source_id"),
            "title": metadata.get("title"),
            "category": metadata.get("category"),
            "section": metadata.get("section"),
            "distance": _value_at(distances, index)
        })

    return chunks


def retrieve_context(
    question,
    collection=None,
    top_k=DEFAULT_TOP_K
):
    """Retrieve the most relevant context for a question."""

    if not isinstance(question, str) or not question.strip():
        return []

    question = question.strip()

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer.")

    try:
        if collection is None:
            collection = get_chroma_collection()

        # Avoid querying more records than the collection contains.
        count_method = getattr(collection, "count", None)

        if callable(count_method):
            count = count_method()

            if count == 0:
                return []

            top_k = min(top_k, count)

        results = collection.query(
            query_texts=[question],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

    except Exception as exc:
        raise RetrievalError(
            "The knowledge retrieval service is unavailable."
        ) from exc

    return format_chroma_results(results)
