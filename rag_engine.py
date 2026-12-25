"""Embedding helpers for the SUMMARIX AI retrieval index."""

import os
import math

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

