
"""
SUMMARIX AI - CHATBOT ENGINE
Optimized for response efficiency.

Features:
- General AI chat
- Document-aware chat
- Study mode
- Quiz generation
- Flashcards
- Revision plans
- Beginner explanations
- YouTube recommendations
"""

import os
import re
import time
from urllib.parse import quote_plus

import requests
from dotenv import load_dotenv


# ============================================================
# ENVIRONMENT CONFIGURATION
# ============================================================

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")

load_dotenv(ENV_PATH, override=True)

# Import only after loading environment variables
from ai_summarizer import (
    ask_gemini,
    normalize_markdown_bullets,
    TIMEOUT_SECONDS,
)
from rag_engine import retrieve_hybrid_chunks, retrieve_relevant_chunks


# ============================================================
# SETTINGS
# ============================================================

CHAT_MAX_TOKENS = 1800
COPILOT_TIMEOUT_SECONDS = min(TIMEOUT_SECONDS, 25)

STUDY_MAX_TOKENS = {
    "quiz": 1400,
    "flashcards": 1200,
    "revision": 1200,
    "explain": 900
}

CHAT_HISTORY_LIMIT = 6
CHAT_HISTORY_CHARS = 1000
DOCUMENT_CONTEXT_LIMIT = 4
DOCUMENT_CHUNK_CHARS = 1500

_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "what",
    "when", "where", "which", "who", "whom", "why", "how", "are",
    "was", "were", "is", "am", "a", "an", "of", "in", "on", "at",
    "to", "by", "about", "explain", "describe", "tell", "give",
    "please", "document", "according", "based", "does", "do", "did",
    "can", "could", "would", "should", "it", "its", "they", "them",
    "their", "there", "have", "has", "had", "be", "been", "being",
    "me", "my", "your", "you", "we", "our",
}


# ============================================================
# HELPERS
# ============================================================

def _clean_text(value):
    if value is None:
        return ""

    return str(value).strip()


def _terms(value):
    return {
        word for word in re.findall(r"[a-zA-Z0-9]{3,}", str(value).lower())
        if word not in _STOP_WORDS
    }


# ============================================================
# DOCUMENT RELEVANCE
# ============================================================

def relevant_context(
    question,
    documents,
    limit=DOCUMENT_CONTEXT_LIMIT,
    allow_fallback=True,
    minimum_similarity=0.20,
):

    question = _clean_text(question)

    if not question or not documents:
        return []

    try:
        semantic_chunks = retrieve_hybrid_chunks(
            question,
            documents,
            limit=limit,
            minimum_similarity=minimum_similarity,
        )
        if semantic_chunks:
            return semantic_chunks
    except Exception as error:
        print(
            f"[SUMMARIX AI] Semantic retrieval unavailable: {error}",
            flush=True,
        )

    if not allow_fallback:
        return []

    # Fall back to keyword overlap when embeddings are unavailable or retrieval fails.
    keywords = _terms(question)

    if not keywords:
        return []

    ranked = []

    for document in documents or []:

        if not isinstance(document, dict):
            continue

        for chunk in document.get("chunks", []):

            if not isinstance(chunk, dict):
                continue

            content = _clean_text(chunk.get("text", ""))

            if not content:
                continue

            chunk_terms = _terms(content)

            score = len(keywords.intersection(chunk_terms))

            if score > 0:
                ranked.append((score, chunk))

    ranked.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        item[1]
        for item in ranked[:max(1, int(limit))]
    ]


def _source_block(
    question,
    documents,
    limit=DOCUMENT_CONTEXT_LIMIT,
    allow_fallback=True,
    minimum_similarity=0.20,
):

    chunks = relevant_context(
        question,
        documents,
        limit=limit,
        allow_fallback=allow_fallback,
        minimum_similarity=minimum_similarity,
    )

    if not chunks:
        return "", []

    blocks = []
    sources = []

    for chunk in chunks:

        source = _clean_text(
            chunk.get("source", "Document")
        )

        location = _clean_text(
            chunk.get("location", "Unknown location")
        )

        content = _clean_text(
            chunk.get("text", "")
        )

        if not content:
            continue

        label = f"{source} - {location}"

        sources.append(label)

        blocks.append(
            f"SOURCE: {label}\n"
            f"{content[:DOCUMENT_CHUNK_CHARS]}"
        )

    return (
        "\n\n---\n\n".join(blocks),
        list(dict.fromkeys(sources))
    )


# ============================================================
# CONVERSATION HISTORY
# ============================================================

def _build_history(
    messages,
    max_messages=CHAT_HISTORY_LIMIT,
    max_chars=CHAT_HISTORY_CHARS
):

    valid = []

    for message in messages or []:

        if not isinstance(message, dict):
            continue

        content = _clean_text(
            message.get("content", "")
        )

        role = message.get("role", "user")

        if content:
            valid.append(
                (role, content[:max_chars])
            )

    return "\n".join(
        f"{'Assistant' if role == 'assistant' else 'User'}: {content}"
        for role, content in valid[-max_messages:]
    )


def _latest_user_message(messages):

    for message in reversed(messages or []):

        if not isinstance(message, dict):
            continue

        if message.get("role") == "user":

            content = _clean_text(
                message.get("content", "")
            )

            if content:
                return content

    return ""


# ============================================================
# CHAT PROMPT
# ============================================================

def _is_casual_message(text):
    cleaned = re.sub(r"[^a-z0-9\s]", "", _clean_text(text).lower()).strip()
    if not cleaned:
        return False
    casual_phrases = {
        "hi", "hii", "hiii", "hey", "heyy", "hello", "hola", "namaste",
        "good morning", "good afternoon", "good evening", "good night",
        "how are you", "whats up", "what is up", "sup", "yo",
        "thanks", "thank you", "thx", "ok", "okay", "bye", "goodbye",
        "who are you", "what can you do", "help",
    }
    return cleaned in casual_phrases


def _build_chat_prompt(
    messages,
    mode,
    context,
    preferences
):

    preferences = (
        preferences
        if isinstance(preferences, dict)
        else {}
    )

    language = (
        _clean_text(preferences.get("language"))
        or "English"
    )

    detail = (
        _clean_text(preferences.get("detail"))
        or "balanced"
    )
    answer_mode = _clean_text(preferences.get("answer_mode")).lower()
    if answer_mode == "summary":
        answer_mode_rule = "Answer as a concise structured summary with 3-5 key points."
    elif answer_mode == "exam":
        answer_mode_rule = "Use exam-friendly structure: key concept, explanation, and a short practice question."
    else:
        answer_mode_rule = "Explain the concept clearly for a student; define key terms briefly."

    if mode == "document":

        mode_rule = (
            "Answer primarily using the supplied document "
            "excerpts. Never invent document information. "
            "If information is unavailable, clearly say so."
        )

    elif mode == "auto":

        mode_rule = (
            "Act like Gemini: answer greetings, casual messages, coding requests, "
            "science/math questions, translations, and any general question naturally, "
            "accurately, and completely. If relevant document excerpts are supplied below, "
            "prioritize them and cite their sources. If the supplied excerpts are unrelated "
            "to the user's question, IGNORE those excerpts completely, do NOT mention or cite "
            "them, and answer the user's question directly using your own knowledge."
        )

    elif mode == "study":

        mode_rule = (
            "Explain concepts clearly using simple academic "
            "language. Use examples where useful."
        )

    else:

        mode_rule = (
            "Answer normally. Use supplied document excerpts "
            "when they are relevant."
        )

    if detail.lower() in ("short", "concise"):

        detail_rule = "Keep answers short and focused."

    elif detail.lower() in ("detailed", "long"):

        detail_rule = "Provide detailed explanations."

    else:

        detail_rule = "Provide balanced explanations."

    citations_enabled = str(
        (preferences or {}).get("rag_citations", "true")
    ).lower() == "true"
    citation_rule = (
        "When using document excerpts, cite using:\n"
        "[Source: filename - page/section]\n"
        "Only use source labels actually supplied."
        if citations_enabled
        else "Do not invent citations. If source labels are useful, mention "
             "the document name only without fabricated page or section details."
    )

    history = _build_history(messages)

    return f"""
You are SUMMARIX AI, a helpful, clear, conversational AI assistant inspired by Gemini.

Style & Formatting:
- Respond naturally, directly, and helpfully like a great modern AI assistant.
- Use clean Markdown when it improves readability: **bold** key terms, short headings (###), bullet lists (`- `), numbered lists, tables for comparisons, and fenced code blocks (```lang) for code.
- For casual greetings or simple questions, respond warmly and concisely without over-formatting.
- Maintain conversation context across turns and avoid repeating yourself.
- Never invent document facts or claim to have read documents that were not supplied.

LANGUAGE: {language}

DETAIL LEVEL: {detail}
{detail_rule}

ANSWER MODE:
{answer_mode_rule}

MODE:
{mode_rule}

CITATIONS:
{citation_rule}

CONVERSATION HISTORY:
{history or "No previous conversation."}

DOCUMENT EXCERPTS:
{context or "No document excerpts selected."}

USER QUESTION:
{_latest_user_message(messages)}

Provide the answer now:
"""


# ============================================================
# MAIN CHAT FUNCTION
# ============================================================

def chat_reply(
    messages,
    mode="general",
    documents=None,
    preferences=None
):

    messages = [
        message
        for message in (messages or [])
        if isinstance(message, dict)
    ][-10:]

    latest = _latest_user_message(messages)

    if not latest:
        raise ValueError("Please enter a message.")

    mode = _clean_text(mode).lower()

    # Query Engine is the document-grounded mode exposed by the workspace UI.
    if mode == "query":
        mode = "document"

    if mode not in ("auto", "general", "document", "study"):
        mode = "auto"

    try:
        rag_limit = max(1, min(int((preferences or {}).get("rag_top_k", DOCUMENT_CONTEXT_LIMIT)), 8))
    except (TypeError, ValueError):
        rag_limit = DOCUMENT_CONTEXT_LIMIT

    rag_fallback = str((preferences or {}).get("rag_fallback", "true")).lower() == "true"

    # Skip RAG retrieval for pure greetings/casual messages so they reply fast & naturally.
    should_retrieve = bool(documents) and not (
        mode in ("auto", "general") and _is_casual_message(latest)
    )
    if should_retrieve:
        context, sources = _source_block(
            latest,
            documents or [],
            limit=rag_limit,
            allow_fallback=rag_fallback,
            minimum_similarity=0.45 if mode in ("auto", "general") else 0.20,
        )
    else:
        context, sources = "", []

    if mode == "document" and documents and not context:
        return (
            "I could not find relevant material for that question in the selected documents. "
            "Try rephrasing it or ask for one of the topics covered in the document.",
            [],
        )

    prompt = _build_chat_prompt(
        messages=messages,
        mode=mode,
        context=context,
        preferences=preferences
    )

    try:
        answer = _clean_text(
            ask_gemini(
                prompt,
                max_output_tokens=CHAT_MAX_TOKENS,
                timeout_seconds=COPILOT_TIMEOUT_SECONDS,
                preserve_markdown=True,
            )
        )
    except Exception as error:
        passages = relevant_context(latest, documents or [], limit=3)
        if not passages:
            raise
        excerpts = "\n\n".join(
            f"[{_clean_text(item.get('source', 'Document'))} — "
            f"{_clean_text(item.get('location', 'section'))}]\n"
            f"{_clean_text(item.get('text', ''))[:900]}"
            for item in passages
        )
        answer = (
            "Gemini is currently unavailable, so this is a local passage "
            "match rather than an AI-generated explanation.\n\n"
            f"{excerpts}"
        )
        print(f"[SUMMARIX AI] Copilot used local passages: {error}", flush=True)

    if not answer:
        raise RuntimeError(
            "Gemini returned an empty response. Please try again."
        )

    return answer, sources


# ============================================================
# STUDY MODE
# ============================================================

def study_reply(
    action,
    topic,
    documents=None,
    preferences=None
):

    action = _clean_text(action).lower()

    topic = (
        _clean_text(topic)
        or "the selected document"
    )

    if action not in (
        "quiz",
        "flashcards",
        "revision",
        "explain"
    ):
        action = "quiz"

    context, sources = _source_block(
        topic,
        documents or [],
        limit=DOCUMENT_CONTEXT_LIMIT
    )

    preferences = (
        preferences
        if isinstance(preferences, dict)
        else {}
    )

    language = (
        _clean_text(preferences.get("language"))
        or "English"
    )

    tasks = {

        "quiz": (
            "Create 8 multiple-choice questions with four "
            "options each labelled A, B, C and D. "
            "Include a final answer key."
        ),

        "flashcards": (
            "Create 12 concise flashcards using this format:\n"
            "Front: question\n"
            "Back: answer"
        ),

        "revision": (
            "Create a realistic 7-day revision plan. "
            "Include topic, learning target, active recall "
            "activity and short review task for every day."
        ),

        "explain": (
            "Explain the topic to a beginner using:\n"
            "1. Simple explanation\n"
            "2. Important points\n"
            "3. Practical example\n"
            "4. Three self-check questions"
        )
    }

    prompt = f"""
You are SUMMARIX AI Study Coach.

LANGUAGE: {language}

TOPIC: {topic}

TASK:
{tasks[action]}

RULES:
- Use simple and clear educational language.
- Use document excerpts when available.
- Do not invent document facts.
- Cite document sources only when supplied.

DOCUMENT EXCERPTS:
{context or "No document source selected."}

Generate the requested result:
"""

    try:
        answer = _clean_text(
            ask_gemini(
                prompt,
                max_output_tokens=STUDY_MAX_TOKENS[action],
                timeout_seconds=COPILOT_TIMEOUT_SECONDS,
            )
        )
    except Exception as error:
        passages = relevant_context(topic, documents or [], limit=4)
        if not passages:
            raise
        excerpts = "\n\n".join(
            f"[{_clean_text(item.get('source', 'Document'))} — "
            f"{_clean_text(item.get('location', 'section'))}]\n"
            f"{_clean_text(item.get('text', ''))[:900]}"
            for item in passages
        )
        answer = (
            "Gemini is currently unavailable, so the study tool is showing "
            "relevant document passages instead of generated study content.\n\n"
            f"{excerpts}"
        )
        print(f"[SUMMARIX AI] Study tool used local passages: {error}", flush=True)

    if not answer:
        raise RuntimeError(
            "The study response was empty. Please try again."
        )

    return normalize_markdown_bullets(answer), sources


# ============================================================
# YOUTUBE SEARCH
# ============================================================

_VIDEO_CACHE = {}

_VIDEO_CACHE_SECONDS = 600


def search_videos(query, max_results=5):

    query = _clean_text(query)

    if not query:
        return []

    try:
        max_results = max(
            1,
            min(int(max_results), 10)
        )
    except (TypeError, ValueError):
        max_results = 5

    cache_key = (
        query.lower(),
        max_results
    )

    cached = _VIDEO_CACHE.get(cache_key)

    if cached and (
        time.time() - cached[0]
        < _VIDEO_CACHE_SECONDS
    ):
        return cached[1]

    fallback = [
        {
            "title": f"Search YouTube for: {query}",
            "channel": "YouTube",
            "thumbnail": "",
            "url": (
                "https://www.youtube.com/results?search_query="
                + quote_plus(query)
            ),
            "search_only": True,
            "notice": "Could not load individual videos from the YouTube API. Showing YouTube search results instead."
        }
    ]

    api_key = _clean_text(
        os.getenv("YOUTUBE_API_KEY", "")
    )

    if not api_key:
        fallback[0]["notice"] = (
            "YOUTUBE_API_KEY was not loaded. Showing YouTube search results instead."
        )
        return fallback

    try:

        response = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": max_results,
                "key": api_key
            },
            timeout=6
        )

        response.raise_for_status()

        videos = []

        for item in response.json().get("items", []):

            if not isinstance(item, dict):
                continue

            video_id = (
                item.get("id", {}).get("videoId")
            )

            if not video_id:
                continue

            snippet = item.get("snippet", {})

            thumbnails = snippet.get(
                "thumbnails", {}
            )

            thumbnail = (
                thumbnails.get("medium")
                or thumbnails.get("high")
                or thumbnails.get("default")
                or {}
            )

            videos.append({
                "title": snippet.get(
                    "title",
                    "YouTube video"
                ),
                "channel": snippet.get(
                    "channelTitle",
                    "YouTube"
                ),
                "thumbnail": thumbnail.get(
                    "url",
                    ""
                ),
                "url": (
                    "https://www.youtube.com/watch?v="
                    + video_id
                )
            })

        if videos:

            _VIDEO_CACHE[cache_key] = (
                time.time(),
                videos
            )

            return videos

        fallback[0]["notice"] = (
            "The YouTube API returned no video results. Showing YouTube search results instead."
        )
        return fallback

    except (requests.RequestException, ValueError) as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        reason = f" (HTTP {status})" if status else ""
        fallback[0]["notice"] = (
            "YouTube API request failed" + reason +
            ". Check that YouTube Data API v3 is enabled and the key's API restrictions and quota are valid. Showing YouTube search results instead."
        )
        print("YouTube Search Error:", type(error).__name__, reason, flush=True)
        return fallback


# ============================================================
# COMPATIBILITY FUNCTIONS
# ============================================================

def ask_chatbot(messages):
    """
    Compatibility function used by existing SUMMARIX AI code.
    """

    answer, _sources = chat_reply(
        messages=messages,
        mode="general",
        documents=[],
        preferences={}
    )

    return answer


def chat_with_gemini(messages):

    return ask_chatbot(messages)


def get_video_recommendations(query):

    return search_videos(query)


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("SUMMARIX AI - Chatbot Engine Test")

    print(
        "Configured model:",
        os.getenv(
            "GEMINI_DOCUMENT_MODEL",
            "Not configured"
        )
    )

    try:

        answer = ask_chatbot([
            {
                "role": "user",
                "content": "What can SUMMARIX AI do?"
            }
        ])

        print("\nResponse:\n")
        print(answer)

    except Exception as error:

        print(
            "\nChatbot test failed:",
            str(error)
        )
