"""Embedding helpers for the SUMMARIX AI retrieval index."""

import os
import math
import re

from google.genai import types

from ai_summarizer import client as gemini_client


EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2").strip()
EMBEDDING_BATCH_SIZE = 4


def cosine_similarity(left, right):
    """Return cosine similarity for two non-empty numeric vectors."""
    if not left or not right or len(left) != len(right):
        return -1.0

    try:
        left_values = [float(value) for value in left]
        right_values = [float(value) for value in right]
    except (TypeError, ValueError):
        return -1.0

    left_norm = math.sqrt(sum(value * value for value in left_values))
    right_norm = math.sqrt(sum(value * value for value in right_values))
    if left_norm == 0 or right_norm == 0:
        return -1.0

    dot_product = sum(
        left_value * right_value
        for left_value, right_value in zip(left_values, right_values)
    )
    similarity = dot_product / (left_norm * right_norm)
    return similarity if math.isfinite(similarity) else -1.0


def _embed_batch(texts):
    """Return one Gemini embedding for each input text."""
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=text)],
        )
        for text in texts
    ]
    response = gemini_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=contents,
    )
    embeddings = getattr(response, "embeddings", None) or []
    vectors = [list(item.values or []) for item in embeddings]
    if len(vectors) != len(texts) or any(not vector for vector in vectors):
        raise RuntimeError("Gemini returned an incomplete document embedding.")
    return vectors


def embed_document_chunks(document_name, chunks):
    """Attach an embedding to each source-labeled document chunk."""
    prepared = []
    for chunk in chunks or []:
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue
        prepared.append({
            **chunk,
            "embedding_text": (
                f"title: {document_name or 'none'} | text: {text}"
            ),
        })

    for start in range(0, len(prepared), EMBEDDING_BATCH_SIZE):
        batch = prepared[start:start + EMBEDDING_BATCH_SIZE]
        vectors = _embed_batch([item["embedding_text"] for item in batch])
        for item, vector in zip(batch, vectors):
            item["embedding"] = vector
            item.pop("embedding_text", None)
    return prepared


def embed_question(question):
    """Embed a question using Gemini's question-answering retrieval format."""
    query = f"task: question answering | query: {str(question).strip()}"
    vectors = _embed_batch([query])
    return vectors[0]


def _iter_valid_chunks(documents):
    """Yield valid non-empty chunk dicts from a list of documents."""
    for document in documents or []:
        if not isinstance(document, dict):
            continue
        for chunk in document.get("chunks", []) or []:
            if not isinstance(chunk, dict):
                continue
            if not str(chunk.get("text", "")).strip():
                continue
            yield chunk


def _rank_semantic_chunks(question_vector, chunks, limit=None, minimum_similarity=None):
    """Rank chunks using an already-computed question embedding vector."""
    ranked = []
    if not question_vector:
        return ranked

    for chunk in chunks:
        chunk_vector = chunk.get("embedding")
        if not chunk_vector or len(question_vector) != len(chunk_vector):
            continue
        score = cosine_similarity(question_vector, chunk_vector)
        if math.isfinite(score) and (
            minimum_similarity is None or score >= minimum_similarity
        ):
            ranked.append((score, chunk))

    ranked.sort(key=lambda item: item[0], reverse=True)
    if limit is not None:
        return ranked[:max(1, int(limit))]
    return ranked


def retrieve_relevant_chunks(
    question,
    documents,
    limit=4,
    minimum_similarity=None,
):
    """Rank document chunks semantically by cosine similarity."""
    question = str(question or "").strip()
    if not question:
        return []

    chunks = [
        chunk
        for chunk in _iter_valid_chunks(documents)
        if chunk.get("embedding")
    ]
    if not chunks:
        return []

    try:
        result_limit = max(1, int(limit))
    except (TypeError, ValueError):
        result_limit = 4

    try:
        similarity_floor = (
            None
            if minimum_similarity is None
            else float(minimum_similarity)
        )
    except (TypeError, ValueError):
        similarity_floor = None

    question_vector = embed_question(question)
    ranked = _rank_semantic_chunks(
        question_vector,
        chunks,
        limit=result_limit,
        minimum_similarity=similarity_floor,
    )
    return [chunk for _score, chunk in ranked]


_KEYWORD_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "what", "when",
    "where", "which", "who", "whom", "why", "how", "are", "was", "were",
    "is", "am", "are", "not", "but", "about", "explain", "describe", "tell",
    "give", "please", "detail", "detailed", "simple", "simply", "document",
    "documents", "file", "according", "based", "does", "did", "can", "could",
    "would", "should", "will", "its", "they", "them", "their", "there",
    "have", "has", "had", "been", "being", "your", "you", "our", "into",
    "using", "used", "use", "make", "write", "create", "show", "list",
    "language", "kannada", "hindi", "english", "telugu", "tamil", "translate",
    "meaning", "mean", "code", "program",
}


def _keyword_overlap(question, text):
    question_terms = {
        term for term in re.findall(r"[a-zA-Z0-9]{3,}", question.lower())
        if len(term) >= 3 and term not in _KEYWORD_STOP_WORDS
    }
    text_terms = set(re.findall(r"[a-zA-Z0-9]{3,}", text.lower()))
    if not question_terms:
        return 0.0
    return len(question_terms & text_terms) / len(question_terms)


def retrieve_hybrid_chunks(question, documents, limit=4, minimum_similarity=0.20):
    """Combine semantic cosine ranking with exact/keyword overlap (single embed call)."""
    question = str(question or "").strip()
    if not question:
        return []

    try:
        result_limit = max(1, int(limit))
    except (TypeError, ValueError):
        result_limit = 4

    all_chunks = list(_iter_valid_chunks(documents))
    if not all_chunks:
        return []

    embedded_chunks = [chunk for chunk in all_chunks if chunk.get("embedding")]
    question_vector = None
    semantic_ranked = []

    if embedded_chunks:
        question_vector = embed_question(question)
        semantic_ranked = _rank_semantic_chunks(
            question_vector,
            embedded_chunks,
            limit=max(result_limit * 3, 12),
            minimum_similarity=None,
        )

    merged = {}
    total_semantic = max(len(semantic_ranked), 1)
    for rank, (cosine, chunk) in enumerate(semantic_ranked):
        identity = id(chunk)
        semantic_score = 1.0 - (rank / total_semantic)
        merged[identity] = {
            "chunk": chunk,
            "semantic": semantic_score,
            "cosine": cosine,
            "keyword": _keyword_overlap(question, str(chunk.get("text", ""))),
        }

    for chunk in all_chunks:
        identity = id(chunk)
        keyword_score = _keyword_overlap(question, str(chunk.get("text", "")))
        if keyword_score <= 0:
            continue
        if identity in merged:
            merged[identity]["keyword"] = keyword_score
            continue
        chunk_vector = chunk.get("embedding")
        cosine = (
            cosine_similarity(question_vector, chunk_vector)
            if question_vector and chunk_vector and len(question_vector) == len(chunk_vector)
            else -1.0
        )
        merged[identity] = {
            "chunk": chunk,
            "semantic": 0.0,
            "cosine": cosine,
            "keyword": keyword_score,
        }

    ranked = []
    for entry in merged.values():
        score = (0.45 * entry["semantic"]) + (0.55 * entry["keyword"])
        if entry["semantic"] > 0:
            score += 0.05
        ranked.append((score, entry["cosine"], entry["chunk"]))

    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = []
    for score, cosine, chunk in ranked[:max(result_limit * 3, 12)]:
        if cosine >= minimum_similarity or score >= 0.55:
            enriched = dict(chunk)
            enriched["_retrieval_score"] = round(max(cosine, score), 4)
            selected.append(enriched)

    return selected[:result_limit]

