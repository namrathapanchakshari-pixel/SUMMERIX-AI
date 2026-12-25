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
    ranked = []

    for document in documents or []:
        if not isinstance(document, dict):
            continue
        for chunk in document.get("chunks", []) or []:
            if not isinstance(chunk, dict):
                continue
            if not str(chunk.get("text", "")).strip():
                continue
            chunk_vector = chunk.get("embedding")
            if not chunk_vector:
                continue
            if len(question_vector) != len(chunk_vector):
                continue
            score = cosine_similarity(question_vector, chunk_vector)
            if math.isfinite(score) and (
                similarity_floor is None or score >= similarity_floor
            ):
                ranked.append((score, chunk))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _score, chunk in ranked[:result_limit]]


def _keyword_overlap(question, text):
    question_terms = {
        term for term in re.findall(r"[a-zA-Z0-9]{3,}", question.lower())
        if len(term) >= 3
    }
    text_terms = set(re.findall(r"[a-zA-Z0-9]{3,}", text.lower()))
    if not question_terms:
        return 0.0
    return len(question_terms & text_terms) / len(question_terms)


def retrieve_hybrid_chunks(question, documents, limit=4, minimum_similarity=0.20):
    """Combine semantic cosine ranking with exact/keyword overlap."""
    semantic_chunks = retrieve_relevant_chunks(
        question,
        documents,
        limit=max(limit * 3, 12),
        minimum_similarity=None,
    )
    merged = {}

    for rank, chunk in enumerate(semantic_chunks):
        identity = id(chunk)
        semantic_score = 1.0 - (rank / max(len(semantic_chunks), 1))
        merged[identity] = {
            "chunk": chunk,
            "semantic": semantic_score,
            "keyword": _keyword_overlap(question, str(chunk.get("text", ""))),
        }

    for document in documents or []:
        for chunk in (document.get("chunks", []) or []):
            identity = id(chunk)
            keyword_score = _keyword_overlap(question, str(chunk.get("text", "")))
            if keyword_score <= 0:
                continue
            entry = merged.setdefault(
                identity,
                {"chunk": chunk, "semantic": 0.0, "keyword": 0.0},
            )
            entry["keyword"] = keyword_score

    ranked = []
    for entry in merged.values():
        score = (0.45 * entry["semantic"]) + (0.55 * entry["keyword"])
        if entry["semantic"] > 0:
            score += 0.05
        ranked.append((score, entry["chunk"]))

    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = []
    for score, chunk in ranked[:max(limit * 3, 12)]:
        # Re-run cosine to expose a reliable relevance floor to callers.
        question_vector = embed_question(question)
        chunk_vector = chunk.get("embedding")
        cosine = (
            cosine_similarity(question_vector, chunk_vector)
            if chunk_vector and len(question_vector) == len(chunk_vector)
            else -1.0
        )
        if cosine >= minimum_similarity or score >= 0.55:
            enriched = dict(chunk)
            enriched["_retrieval_score"] = round(max(cosine, score), 4)
            selected.append(enriched)

    return selected[:max(1, int(limit))]

