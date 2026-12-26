
import io
import json
import csv
import os
import re
import sqlite3
import uuid

from functools import lru_cache, wraps
from datetime import datetime, timedelta

from dotenv import load_dotenv

# =========================================================
# LOAD ENVIRONMENT VARIABLES FIRST
# =========================================================
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
load_dotenv(ENV_PATH, override=True)

# =========================================================
# FLASK IMPORTS
# =========================================================
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename
from authlib.integrations.flask_client import OAuth

# Import Gemini modules only AFTER loading .env
from ai_summarizer import (
    process_document_tool,
    answer_document_question,
    answer_result_question,
    summarize_text,
    paraphrase_text,
    extract_key_points,
    generate_important_questions,
)

from chatbot_ai import chat_reply, search_videos, study_reply
from document_processor import extract_document, extract_text
from rag_engine import (
    EMBEDDING_MODEL,
    embed_document_chunks,
    retrieve_relevant_chunks,
)

# =========================================================
# CONFIGURATION
# =========================================================
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
STATE_FOLDER = os.path.join(BASE_DIR, "runtime_state")
DATABASE_PATH = os.path.join(STATE_FOLDER, "summarix.db")
SAVED_RESULTS_FOLDER = os.path.join(BASE_DIR, "saved_results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATE_FOLDER, exist_ok=True)
os.makedirs(SAVED_RESULTS_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".xls",
    ".txt", ".csv", ".md", ".json",
}
RESULTS = {}
DOCUMENTS = {}

app = Flask(__name__)
# Render terminates HTTPS at its reverse proxy. Trust the single proxy hop so
# external URLs (including Google's OAuth callback) keep the public HTTPS URL.
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
app.secret_key = os.getenv("FLASK_SECRET_KEY")
if not app.secret_key:
    app.logger.warning(
        "FLASK_SECRET_KEY is not configured. Set a secure value in .env."
    )
    app.secret_key = "development-only-change-this-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = (
    os.getenv("COOKIE_SECURE", "false").lower() == "true"
)
# Google OAuth
oauth = OAuth(app)
google = oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url=(
       "https://accounts.google.com/.well-known/openid-configuration"
    ),
    client_kwargs={"scope": "openid email profile"},
)
def google_oauth_is_configured():
    return bool(
        os.getenv("GOOGLE_CLIENT_ID")
        and os.getenv("GOOGLE_CLIENT_SECRET")
    )
# =========================================================
# DATABASE
# =========================================================
def get_database():
    connection = sqlite3.connect(DATABASE_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection
DEFAULT_USER_SETTINGS = {
    "theme": "system",
    "accent_color": "purple",
    "font_size": "medium",
    "layout_density": "comfortable",
    "reduced_motion": 0,
    "default_tool": "summary",
    "summary_length": "medium",
    "answer_style": "balanced",
    "output_format": "paragraph",
    "rag_top_k": "4",
    "rag_citations": "true",
    "rag_fallback": "true",
}
def initialize_database():
    """Create application tables and migrate older database schemas."""
    with get_database() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id INTEGER,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                filename TEXT NOT NULL,
                uploaded_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                source TEXT NOT NULL,
                location TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding_json TEXT,
                embedding_model TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(document_id, chunk_index)
            );
            CREATE INDEX IF NOT EXISTS idx_document_chunks_user_document
                ON document_chunks(user_id, document_id);
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                action TEXT NOT NULL,
                details TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS saved_results (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                filename TEXT NOT NULL,
                tool TEXT NOT NULL,
                file_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS user_settings (
                user_id INTEGER PRIMARY KEY,
                theme TEXT NOT NULL DEFAULT 'system',
                accent_color TEXT NOT NULL DEFAULT 'purple',
                font_size TEXT NOT NULL DEFAULT 'medium',
                layout_density TEXT NOT NULL DEFAULT 'comfortable',
                reduced_motion INTEGER NOT NULL DEFAULT 0,
                default_tool TEXT NOT NULL DEFAULT 'summary',
                summary_length TEXT NOT NULL DEFAULT 'medium',
                answer_style TEXT NOT NULL DEFAULT 'balanced',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
            """
        )
        # Migrate older users tables without deleting existing records.
        user_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(users)")
        }
        if "password_hash" not in user_columns:
            connection.execute(
                "ALTER TABLE users ADD COLUMN password_hash TEXT"
            )
        # Migrate older conversations tables.
        conversation_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(conversations)"
            )
        }
        if "user_id" not in conversation_columns:
            connection.execute(
                "ALTER TABLE conversations ADD COLUMN user_id INTEGER"
            )
def ensure_user_settings_table():
    with get_database() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS user_settings (
                user_id INTEGER PRIMARY KEY,
                theme TEXT NOT NULL DEFAULT 'system',
                accent_color TEXT NOT NULL DEFAULT 'purple',
                font_size TEXT NOT NULL DEFAULT 'medium',
                layout_density TEXT NOT NULL DEFAULT 'comfortable',
                reduced_motion INTEGER NOT NULL DEFAULT 0,
                default_tool TEXT NOT NULL DEFAULT 'summary',
                summary_length TEXT NOT NULL DEFAULT 'medium',
                answer_style TEXT NOT NULL DEFAULT 'balanced',
                output_format TEXT NOT NULL DEFAULT 'paragraph',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        columns = {row['name'] for row in connection.execute('PRAGMA table_info(user_settings)')}
        if 'output_format' not in columns:
            connection.execute("ALTER TABLE user_settings ADD COLUMN output_format TEXT NOT NULL DEFAULT 'paragraph'")
        rag_columns = {
            "rag_top_k": "INTEGER NOT NULL DEFAULT 4",
            "rag_citations": "INTEGER NOT NULL DEFAULT 1",
            "rag_fallback": "INTEGER NOT NULL DEFAULT 1",
        }
        for column, definition in rag_columns.items():
            if column not in columns:
                connection.execute(
                    f"ALTER TABLE user_settings ADD COLUMN {column} {definition}"
                )


def get_user_settings(user_id):
    with get_database() as connection:
        connection.execute(
            'INSERT OR IGNORE INTO user_settings (user_id, updated_at) VALUES (?, ?)',
            (user_id, datetime.now().isoformat(timespec='seconds')),
        )
        row = connection.execute("""
            SELECT theme, accent_color, font_size, layout_density,
                   reduced_motion, default_tool, summary_length,
                   answer_style, output_format, rag_top_k,
                   rag_citations, rag_fallback
            FROM user_settings WHERE user_id = ?
        """, (user_id,)).fetchone()
    settings = dict(DEFAULT_USER_SETTINGS)
    if row:
        settings.update(dict(row))
    settings["rag_top_k"] = str(settings.get("rag_top_k", 4))
    for key in ("rag_citations", "rag_fallback"):
        value = settings.get(key)
        if isinstance(value, str):
            enabled = value.strip().lower() in {"1", "true", "yes", "on"}
        else:
            enabled = bool(value)
        settings[key] = "true" if enabled else "false"
    return settings


def get_rag_stats(user_id):
    with get_database() as connection:
        document_count = connection.execute(
            "SELECT COUNT(*) FROM documents WHERE user_id = ?",
            (user_id,),
        ).fetchone()[0]
        chunk_row = connection.execute(
            """
            SELECT COUNT(*) AS chunks,
                   SUM(CASE WHEN embedding_json IS NOT NULL THEN 1 ELSE 0 END) AS embedded
            FROM document_chunks
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    chunks = int(chunk_row["chunks"] or 0)
    embedded = int(chunk_row["embedded"] or 0)
    return {
        "document_count": int(document_count or 0),
        "chunk_count": chunks,
        "embedded_chunk_count": embedded,
        "pending_chunk_count": max(chunks - embedded, 0),
        "coverage": round((embedded / chunks * 100) if chunks else 0, 1),
        "embedding_model": EMBEDDING_MODEL,
    }

# Initialize the database and settings schema once during application startup.
initialize_database()
ensure_user_settings_table()
# =========================================================
# COMMON HELPERS
# =========================================================
def allowed_file(filename):
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTENSIONS
def is_path_inside(path, parent):
    try:
        return os.path.commonpath(
            [os.path.abspath(path), os.path.abspath(parent)]
        ) == os.path.abspath(parent)
    except (ValueError, TypeError):
        return False
def safe_upload_path(file_path):
    return is_path_inside(file_path, UPLOAD_FOLDER)
@lru_cache(maxsize=8)
def _extract_cached_document(file_path, modified_ns, file_size):
    """Reuse extracted text while the uploaded file has not changed."""
    return extract_text(file_path)


def current_document():
    file_path = session.get("document_path")
    document_name = session.get("document_name")
    if (
        not file_path
        or not document_name
        or not safe_upload_path(file_path)
        or not os.path.isfile(file_path)
    ):
        raise ValueError("Please upload a supported document first.")
    stat = os.stat(file_path)
    text = _extract_cached_document(
        os.path.abspath(file_path), stat.st_mtime_ns, stat.st_size
    )
    if not text or not text.strip():
        raise ValueError("No readable text was found in the document.")
    return document_name, text
def selected_chat_documents():
    document_ids = session.get("chat_document_ids", [])
    selected = []
    for document_id in document_ids:
        cached = DOCUMENTS.get(str(document_id))
        if cached:
            selected.append(cached)
            continue
        try:
            database_id = int(document_id)
        except (TypeError, ValueError):
            continue
        with get_database() as connection:
            document = connection.execute(
                "SELECT id, filename FROM documents WHERE id = ? AND user_id = ?",
                (database_id, session.get("user_id")),
            ).fetchone()
            if not document:
                continue
            rows = connection.execute(
                """
                SELECT source, location, content, embedding_json
                FROM document_chunks
                WHERE document_id = ? AND user_id = ?
                ORDER BY chunk_index
                """,
                (database_id, session.get("user_id")),
            ).fetchall()
        chunks = []
        for row in rows:
            chunk = {
                "source": document["filename"],
                "location": row["location"],
                "text": row["content"],
            }
            if row["embedding_json"]:
                try:
                    chunk["embedding"] = json.loads(row["embedding_json"])
                except (TypeError, json.JSONDecodeError):
                    pass
            chunks.append(chunk)
        item = {
            "id": str(document["id"]),
            "name": document["filename"],
            "chunks": chunks,
        }
        DOCUMENTS[str(document["id"])] = item
        selected.append(item)
    return selected


def save_document_chunks(connection, document_id, user_id, chunks, created_at):
    for index, chunk in enumerate(chunks or []):
        vector = chunk.get("embedding")
        connection.execute(
            """
            INSERT INTO document_chunks
                (document_id, user_id, chunk_index, source, location,
                 content, embedding_json, embedding_model, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(document_id, chunk_index) DO UPDATE SET
                user_id = EXCLUDED.user_id,
                source = EXCLUDED.source,
                location = EXCLUDED.location,
                content = EXCLUDED.content,
                embedding_json = EXCLUDED.embedding_json,
                embedding_model = EXCLUDED.embedding_model,
                created_at = EXCLUDED.created_at
            """,
            (
                document_id,
                user_id,
                index,
                str(chunk.get("source", "Document")),
                str(chunk.get("location", "Unknown location")),
                str(chunk.get("text", "")),
                json.dumps(vector) if vector else None,
                EMBEDDING_MODEL if vector else None,
                created_at,
            ),
        )
def log_activity(user_id, action, details=""):
    with get_database() as connection:
        connection.execute(
            """
            INSERT INTO activity_logs (user_id, action, details, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                user_id,
                action,
                details,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
def save_message(conversation_id, role, content):
    with get_database() as connection:
        connection.execute(
            """
            INSERT INTO messages (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                conversation_id,
                role,
                str(content),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
def ensure_conversation(conversation_id, first_text="New conversation"):
    user_id = session["user_id"]
    conversation_id = str(conversation_id or uuid.uuid4().hex)
    with get_database() as connection:
        existing = connection.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not existing:
            # Avoid reusing an ID owned by another user.
            collision = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if collision:
                conversation_id = uuid.uuid4().hex
            title = " ".join(str(first_text).split())[:55]
            title = title or "New conversation"
            connection.execute(
                """
                INSERT INTO conversations (id, user_id, title, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    user_id,
                    title,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
    return conversation_id
def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify(
                    success=False,
                    error="Please log in to continue.",
                ), 401
            return redirect(url_for("user_login"))
        return view(*args, **kwargs)
    return wrapped_view
def valid_email(email):
    return bool(re.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", email))


@app.route("/document/original")
@login_required
def open_current_document():
    file_path = session.get("document_path")
    filename = session.get("document_name")
    if (
        not file_path
        or not filename
        or not safe_upload_path(file_path)
        or not os.path.isfile(file_path)
    ):
        return "The uploaded document is no longer available. Please upload it again.", 404

    return send_file(
        file_path,
        as_attachment=False,
        download_name=filename,
        conditional=True,
    )


# =========================================================
# HOME AND WORKSPACE
# =========================================================
@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("workspace"))
    if "admin_id" in session:
        return redirect(url_for("admin_dashboard"))
    return redirect(url_for("user_login"))
@app.route("/workspace", methods=["GET", "POST"])
@login_required
def workspace():
    result = None
    error = None
    formatting = {}
    active_tool = request.args.get("tool", "summary")
    custom_query = ""
    result_id = ""
    if request.method == "POST":
        active_tool = request.form.get("tool", "summary")
        custom_query = request.form.get("custom_query", "").strip()
        try:
            uploaded_file = request.files.get("document")
            if uploaded_file and uploaded_file.filename:
                filename = secure_filename(uploaded_file.filename)
                if not filename or not allowed_file(filename):
                    raise ValueError(
                        "Unsupported file type. Supported formats: PDF, DOCX, PPTX, XLSX, XLSM, XLS, TXT, CSV, MD, and JSON."
                    )
                file_path = os.path.join(
                    UPLOAD_FOLDER, f"{uuid.uuid4().hex}_{filename}"
                )
                uploaded_file.save(file_path)
                extracted_document = extract_document(file_path)
                try:
                    indexed_chunks = embed_document_chunks(
                        extracted_document["name"],
                        extracted_document["chunks"],
                    )
                except Exception as embedding_error:
                    app.logger.warning(
                        "Could not embed uploaded document %s: %s",
                        filename,
                        embedding_error,
                    )
                    indexed_chunks = extracted_document["chunks"]
                for chunk in indexed_chunks:
                    chunk["source"] = filename
                now = datetime.now().isoformat(timespec="seconds")
                with get_database() as connection:
                    document_cursor = connection.execute(
                        """
                        INSERT INTO documents (user_id, filename, uploaded_at)
                        VALUES (?, ?, ?)
                        """,
                        (session["user_id"], filename, now),
                    )
                    save_document_chunks(
                        connection,
                        document_cursor.lastrowid,
                        session["user_id"],
                        indexed_chunks,
                        now,
                    )
                    connection.execute(
                        """
                        INSERT INTO activity_logs
                            (user_id, action, details, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            session["user_id"],
                            "Document uploaded",
                            filename,
                            now,
                        ),
                    )
                session["document_path"] = file_path
                session["document_name"] = filename
                session["document_db_id"] = document_cursor.lastrowid
            document_name, document_text = current_document()
            result_data = process_document_tool(
                text=document_text,
                tool=active_tool,
                custom_query=custom_query,
                summary_length=request.form.get("summary_length", "medium"),
                summary_style=request.form.get("summary_style", "paragraph"),
                paraphrase_style=request.form.get("paraphrase_style", "simple"),
                question_count=request.form.get("question_count", 10),
            )
            result = result_data["content"]
            formatting = result_data.get("formatting", {})
            result_id = uuid.uuid4().hex
            original_name = session.get("document_name") or "document.txt"
            safe_base = (
                secure_filename(os.path.splitext(original_name)[0])
                or "document"
            )
            safe_tool = secure_filename(active_tool) or "result"
            result_filename = (
                f"{safe_base}_{safe_tool}_{result_id[:8]}.txt"
            )
            result_path = os.path.join(
                SAVED_RESULTS_FOLDER, result_filename
            )
            created_at = datetime.now().isoformat(timespec="seconds")
            saved_text = (
                "SUMMARIX AI - SAVED RESULT\n"
                f"Original document: {original_name}\n"
                f"Tool: {active_tool.replace('_', ' ').title()}\n"
                f"Saved on: {created_at}\n"
                + "=" * 50
                + "\n\n"
                + str(result)
            )
            with open(result_path, "w", encoding="utf-8") as result_file:
                result_file.write(saved_text)
            with get_database() as connection:
                connection.execute(
                    """
                    INSERT INTO saved_results
                    (id, user_id, original_filename, filename, tool,
                     file_path, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result_id,
                        session["user_id"],
                        original_name,
                        result_filename,
                        active_tool,
                        result_path,
                        created_at,
                    ),
                )
            RESULTS[result_id] = {
                "result": result,
                "document": document_text,
                "user_id": session["user_id"],
            }
            session["last_result_id"] = result_id
            log_activity(
                session["user_id"],
                "AI result generated",
                f"{active_tool}: {original_name}",
            )
        except Exception as exception:
            app.logger.exception("Workspace processing failed")
            error = str(exception)
    return render_template(
        "workspace.html",
        result=result,
        error=error,
        formatting=formatting,
        document_name=session.get("document_name"),
        active_tool=active_tool,
        custom_query=custom_query,
        result_id=result_id,
        username=session.get("username", ""),
    )


@app.route("/chat")
@login_required
def chat_page():
    user_id = session["user_id"]
    response = app.make_response(render_template(
        "chat.html",
        username=session.get("username", ""),
        rag_stats=get_rag_stats(user_id),
        initial_documents=_serialize_chat_documents(selected_chat_documents()),
    ))
    response.headers["Cache-Control"] = "no-store"
    return response
# =========================================================
# DOCUMENT AND RESULT QUESTIONS
# =========================================================
@app.route("/api/document-question", methods=["POST"])
@login_required
def document_question():
    try:
        data = request.get_json(silent=True) or {}
        question = str(data.get("question", "")).strip()
        if not question:
            raise ValueError("Enter a question first.")
        _, document_text = current_document()
        rag_context = document_text
        relevant_chunks = []
        rag_used = False
        rag_settings = get_user_settings(session["user_id"])
        document_db_id = session.get("document_db_id")
        if document_db_id:
            with get_database() as connection:
                rows = connection.execute(
                    """
                    SELECT source, location, content, embedding_json
                    FROM document_chunks
                    WHERE document_id = ? AND user_id = ?
                    ORDER BY chunk_index
                    """,
                    (document_db_id, session.get("user_id")),
                ).fetchall()

            chunks = []
            for row in rows:
                if not row["embedding_json"]:
                    continue
                try:
                    embedding = json.loads(row["embedding_json"])
                except (TypeError, json.JSONDecodeError):
                    continue
                chunks.append({
                    "source": row["source"],
                    "location": row["location"],
                    "text": row["content"],
                    "embedding": embedding,
                })

            if chunks:
                try:
                    relevant_chunks = retrieve_relevant_chunks(
                        question,
                        [{"chunks": chunks}],
                        limit=max(1, min(int(rag_settings["rag_top_k"]), 8)),
                        minimum_similarity=0.20,
                    )
                except Exception as embedding_error:
                    app.logger.warning(
                        "Semantic document question retrieval failed: %s",
                        embedding_error,
                    )
                    relevant_chunks = []

                if relevant_chunks:
                    rag_used = True
                    rag_context = "\n\n".join(
                        "SOURCE: "
                        f"{session.get('document_name', 'Document')} - "
                        f"{chunk.get('location', 'Unknown location')}\n"
                        f"{chunk.get('text', '')}"
                        for chunk in relevant_chunks
                    )

        if relevant_chunks:
            rag_used = True
        elif rag_settings["rag_fallback"] == "false":
            return jsonify(
                success=True,
                answer="This information is not available in the uploaded document.",
                sources=[],
                rag_used=False,
                retrieved_chunks=0,
            )

        answer = answer_document_question(rag_context, question)
        sources = []
        if rag_settings["rag_citations"] == "true":
            sources = list(dict.fromkeys(
                f"{session.get('document_name', 'Document')} - "
                f"{chunk.get('location', 'Unknown location')}"
                for chunk in relevant_chunks
            ))
        return jsonify(
            success=True,
            answer=answer,
            sources=sources,
            rag_used=rag_used,
            retrieved_chunks=len(relevant_chunks),
        )
    except Exception as exception:
        return jsonify(success=False, error=str(exception)), 400
@app.route("/api/result-question", methods=["POST"])
@login_required
def result_question():
    try:
        data = request.get_json(silent=True) or {}
        result_id = data.get("result_id") or session.get("last_result_id")
        item = RESULTS.get(result_id)
        if not item or item.get("user_id") != session["user_id"]:
            raise ValueError(
                "Generate a result in this session before asking about it."
            )
        question = str(data.get("question", "")).strip()
        if not question:
            raise ValueError("Enter a question first.")
        answer = answer_result_question(
            item["result"], question, item["document"]
        )
        return jsonify(success=True, answer=answer)
    except Exception as exception:
        return jsonify(success=False, error=str(exception)), 400
# =========================================================
# CHAT DOCUMENTS
# =========================================================
def _serialize_chat_documents(items):
    payload = []
    for item in items:
        chunks = item.get("chunks") or []
        embedded_count = sum(1 for chunk in chunks if chunk.get("embedding"))
        payload.append({
            "id": str(item["id"]),
            "name": item.get("name", "Document"),
            "chunk_count": len(chunks),
            "embedded_count": embedded_count,
            "rag_indexed": embedded_count > 0,
        })
    return payload


@app.route("/api/chat/documents", methods=["GET", "POST", "DELETE"])
@login_required
def chat_documents():
    if request.method == "DELETE":
        session["chat_document_ids"] = []
        return jsonify(success=True, documents=[])
    if request.method == "POST":
        uploaded_paths = []
        uploaded_results = []
        try:
            uploaded_files = request.files.getlist("documents")
            if not uploaded_files:
                raise ValueError("Choose one or more supported documents.")
            document_ids = [str(item) for item in session.get("chat_document_ids", [])]
            for uploaded_file in uploaded_files[:5]:
                filename = secure_filename(uploaded_file.filename or "")
                if not filename or not allowed_file(filename):
                    raise ValueError(
                        "Unsupported file type. Supported formats: PDF, DOCX, PPTX, XLSX, XLSM, XLS, TXT, CSV, MD, and JSON."
                    )
                file_path = os.path.join(
                    UPLOAD_FOLDER, f"{uuid.uuid4().hex}_{filename}"
                )
                uploaded_file.save(file_path)
                uploaded_paths.append(file_path)
                extracted_document = extract_document(file_path)
                try:
                    indexed_chunks = embed_document_chunks(
                        filename,
                        extracted_document["chunks"],
                    )
                except Exception as embedding_error:
                    app.logger.warning(
                        "Could not embed uploaded document %s: %s",
                        filename,
                        embedding_error,
                    )
                    indexed_chunks = extracted_document["chunks"]
                for chunk in indexed_chunks:
                    chunk["source"] = filename
                now = datetime.now().isoformat(timespec="seconds")
                with get_database() as connection:
                    document_cursor = connection.execute(
                        """
                        INSERT INTO documents (user_id, filename, uploaded_at)
                        VALUES (?, ?, ?)
                        """,
                        (session["user_id"], filename, now),
                    )
                    document_id = str(document_cursor.lastrowid)
                    save_document_chunks(
                        connection,
                        int(document_id),
                        session["user_id"],
                        indexed_chunks,
                        now,
                    )
                    connection.execute(
                        """
                        INSERT INTO activity_logs
                            (user_id, action, details, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            session["user_id"],
                            "Chat document uploaded",
                            filename,
                            now,
                        ),
                    )
                doc_entry = {
                    "id": document_id,
                    "path": file_path,
                    "name": filename,
                    "text": extracted_document["text"],
                    "chunks": indexed_chunks,
                }
                DOCUMENTS[document_id] = doc_entry
                if document_id not in document_ids:
                    document_ids.append(document_id)
                uploaded_results.extend(_serialize_chat_documents([doc_entry]))
            session["chat_document_ids"] = document_ids[-5:]
            return jsonify(
                success=True,
                uploaded=uploaded_results,
                documents=_serialize_chat_documents(selected_chat_documents()),
            )
        except Exception as exception:
            app.logger.exception("Chat document upload failed")
            return jsonify(success=False, error=str(exception)), 400
    return jsonify(
        success=True,
        documents=_serialize_chat_documents(selected_chat_documents()),
    )


@app.route("/api/chat/library", methods=["GET"])
@login_required
def chat_document_library():
    user_id = session["user_id"]
    with get_database() as connection:
        rows = connection.execute(
            """
            SELECT documents.id, documents.filename, documents.uploaded_at,
                   COUNT(document_chunks.id) AS chunk_count,
                   SUM(CASE WHEN document_chunks.embedding_json IS NOT NULL THEN 1 ELSE 0 END) AS embedded_count
            FROM documents
            LEFT JOIN document_chunks
              ON document_chunks.document_id = documents.id
             AND document_chunks.user_id = documents.user_id
            WHERE documents.user_id = ?
            GROUP BY documents.id, documents.filename, documents.uploaded_at
            ORDER BY documents.id DESC
            LIMIT 30
            """,
            (user_id,),
        ).fetchall()
    selected_ids = {str(item) for item in session.get("chat_document_ids", [])}
    items = []
    for row in rows:
        chunk_count = int(row["chunk_count"] or 0)
        embedded_count = int(row["embedded_count"] or 0)
        items.append({
            "id": str(row["id"]),
            "name": row["filename"],
            "uploaded_at": row["uploaded_at"],
            "chunk_count": chunk_count,
            "embedded_count": embedded_count,
            "rag_indexed": embedded_count > 0,
            "selected": str(row["id"]) in selected_ids,
        })
    return jsonify(success=True, documents=items)


@app.route("/api/chat/documents/attach", methods=["POST"])
@login_required
def attach_chat_document():
    data = request.get_json(silent=True) or {}
    document_id = str(data.get("document_id", "")).strip()
    if not document_id.isdigit():
        return jsonify(success=False, error="Invalid document ID."), 400
    with get_database() as connection:
        row = connection.execute(
            "SELECT id, filename FROM documents WHERE id = ? AND user_id = ?",
            (int(document_id), session["user_id"]),
        ).fetchone()
    if not row:
        return jsonify(success=False, error="Document not found."), 404
    document_ids = [str(item) for item in session.get("chat_document_ids", [])]
    if document_id not in document_ids:
        document_ids.append(document_id)
    session["chat_document_ids"] = document_ids[-5:]
    return jsonify(
        success=True,
        documents=_serialize_chat_documents(selected_chat_documents()),
    )


@app.route("/api/chat/documents/<document_id>", methods=["DELETE"])
@login_required
def remove_chat_document(document_id):
    session["chat_document_ids"] = [
        str(item)
        for item in session.get("chat_document_ids", [])
        if str(item) != str(document_id)
    ]
    return jsonify(
        success=True,
        documents=_serialize_chat_documents(selected_chat_documents()),
    )


@app.route("/api/rag/status")
@login_required
def rag_status():
    return jsonify(success=True, rag=get_rag_stats(session["user_id"]))


def find_uploaded_document_file(filename):
    if not filename:
        return None
    for entry in os.listdir(UPLOAD_FOLDER):
        path = os.path.join(UPLOAD_FOLDER, entry)
        if not os.path.isfile(path):
            continue
        if entry == filename or entry.endswith("_" + filename):
            return path
    return None


@app.route("/api/rag/documents/<int:document_id>/reindex", methods=["POST"])
@login_required
def reindex_document(document_id):
    user_id = session["user_id"]
    with get_database() as connection:
        document = connection.execute(
            "SELECT id, filename FROM documents WHERE id = ? AND user_id = ?",
            (document_id, user_id),
        ).fetchone()
        if not document:
            return jsonify(success=False, error="Document not found."), 404

        file_path = find_uploaded_document_file(document["filename"])
        if not file_path:
            return jsonify(success=False, error="Original upload is unavailable. Upload the document again."), 404

        extracted_document = extract_document(file_path)
        indexed_chunks = embed_document_chunks(
            extracted_document["name"],
            extracted_document["chunks"],
        )
        now = datetime.now().isoformat(timespec="seconds")
        connection.execute(
            "DELETE FROM document_chunks WHERE document_id = ? AND user_id = ?",
            (document_id, user_id),
        )
        save_document_chunks(
            connection,
            document_id,
            user_id,
            indexed_chunks,
            now,
        )
    DOCUMENTS.pop(str(document_id), None)
    return jsonify(
        success=True,
        message="Document re-indexed successfully.",
        rag=get_rag_stats(user_id),
    )


@app.route("/api/rag/documents/<int:document_id>", methods=["DELETE"])
@login_required
def delete_rag_document(document_id):
    user_id = session["user_id"]
    with get_database() as connection:
        document = connection.execute(
            "SELECT id, filename FROM documents WHERE id = ? AND user_id = ?",
            (document_id, user_id),
        ).fetchone()
        if not document:
            return jsonify(success=False, error="Document not found."), 404

        connection.execute(
            "DELETE FROM document_chunks WHERE document_id = ? AND user_id = ?",
            (document_id, user_id),
        )
        connection.execute(
            "DELETE FROM documents WHERE id = ? AND user_id = ?",
            (document_id, user_id),
        )

    file_path = find_uploaded_document_file(document["filename"])
    if file_path and os.path.isfile(file_path):
        os.remove(file_path)

    DOCUMENTS.pop(str(document_id), None)
    selected_ids = [
        item for item in session.get("chat_document_ids", [])
        if str(item) != str(document_id)
    ]
    session["chat_document_ids"] = selected_ids
    if str(session.get("document_db_id")) == str(document_id):
        session.pop("document_db_id", None)
        session.pop("document_path", None)
        session.pop("document_name", None)

    return jsonify(
        success=True,
        message="Document and RAG index deleted.",
        rag=get_rag_stats(user_id),
    )
# =========================================================
# AI CHAT AND STUDY TOOLS
# =========================================================
@app.route("/api/chat", methods=["POST"])
@login_required
def chat():
    try:
        data = request.get_json(silent=True) or {}
        messages = data.get("messages", [])
        if not isinstance(messages, list):
            raise ValueError("Invalid chat history.")
        user_text = next(
            (
                str(item.get("content", ""))
                for item in reversed(messages)
                if isinstance(item, dict) and item.get("role") == "user"
            ),
            "",
        )
        if not user_text.strip():
            raise ValueError("Enter a message first.")
        conversation_id = ensure_conversation(
            data.get("conversation_id"), user_text
        )
        selected_documents = selected_chat_documents()
        requested_mode = str(data.get("mode", "auto")).lower()
        if requested_mode in ("document", "query") and not selected_documents:
            answer = "No document is selected for RAG. Add a document first, then ask your question."
            save_message(conversation_id, "user", user_text)
            save_message(conversation_id, "assistant", answer)
            return jsonify(
                success=True,
                conversation_id=conversation_id,
                answer=answer,
                sources=[],
                rag_used=False,
                retrieved_chunks=0,
            )
        chat_preferences = dict(data.get("preferences", {}) or {})
        account_settings = get_user_settings(session["user_id"])
        chat_preferences.setdefault("rag_top_k", account_settings["rag_top_k"])
        chat_preferences.setdefault("rag_citations", account_settings["rag_citations"])
        chat_preferences.setdefault("rag_fallback", account_settings["rag_fallback"])
        docs_for_chat = (
            selected_documents
            if requested_mode in ("auto", "document", "query")
            else []
        )
        answer, sources = chat_reply(
            messages=messages,
            mode=requested_mode,
            documents=docs_for_chat,
            preferences=chat_preferences,
        )
        save_message(conversation_id, "user", user_text)
        save_message(conversation_id, "assistant", answer)
        return jsonify(
            success=True,
            conversation_id=conversation_id,
            answer=answer,
            sources=sources,
            rag_used=bool(docs_for_chat and sources),
            retrieved_chunks=len(sources),
        )
    except Exception as exception:
        app.logger.exception("Chat request failed")
        return jsonify(success=False, error=str(exception)), 400


@app.route("/api/study", methods=["POST"])
@login_required
def study():
    try:
        data = request.get_json(silent=True) or {}
        answer, sources = study_reply(
            action=data.get("action"),
            topic=data.get("topic"),
            documents=selected_chat_documents(),
            preferences=data.get("preferences", {}),
        )
        return jsonify(success=True, answer=answer, sources=sources)
    except Exception as exception:
        app.logger.exception("Study request failed")
        return jsonify(success=False, error=str(exception)), 400
@app.route("/api/chat/videos", methods=["POST"])
@login_required
def videos():
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    if not query:
        return jsonify(success=False, error="Enter a video topic."), 400
    try:
        results = search_videos(query)
        notice = next(
            (item.get("notice") for item in results if item.get("notice")),
            None,
        )
        return jsonify(success=True, videos=results, notice=notice)
    except Exception as exception:
        app.logger.exception("Video search failed")
        return jsonify(success=False, error=str(exception)), 400
# =========================================================
# CONVERSATION HISTORY
# =========================================================
@app.route("/api/conversations", methods=["GET", "DELETE"])
@login_required
def conversations():
    user_id = session["user_id"]
    with get_database() as connection:
        if request.method == "DELETE":
            connection.execute(
                """
                DELETE FROM messages
                WHERE conversation_id IN (
                    SELECT id FROM conversations WHERE user_id = ?
                )
                """,
                (user_id,),
            )
            connection.execute(
                "DELETE FROM conversations WHERE user_id = ?", (user_id,)
            )
            return jsonify(success=True)
        rows = connection.execute(
            """
            SELECT id, title, created_at
            FROM conversations
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT 30
            """,
            (user_id,),
        ).fetchall()
    return jsonify(
        success=True,
        conversations=[dict(row) for row in rows],
    )
@app.route("/api/conversations/<conversation_id>", methods=["GET", "DELETE"])
@login_required
def conversation(conversation_id):
    user_id = session["user_id"]
    with get_database() as connection:
        owned = connection.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not owned:
            return jsonify(
                success=False, error="Conversation not found."
            ), 404
        if request.method == "DELETE":
            connection.execute(
                "DELETE FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            )
            connection.execute(
                """
                DELETE FROM conversations
                WHERE id = ? AND user_id = ?
                """,
                (conversation_id, user_id),
            )
            return jsonify(success=True)
        rows = connection.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id
            """,
            (conversation_id,),
        ).fetchall()
    return jsonify(
        success=True,
        messages=[dict(row) for row in rows],
    )
@app.route("/api/chat/export", methods=["POST"])
@login_required
def export_chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages", [])[-100:]
    export_format = str(data.get("format", "txt")).lower()
    if export_format not in {"txt", "docx", "pdf"}:
        return jsonify(success=False, error="Unsupported export format."), 400
    content = "SUMMARIX AI CHAT EXPORT\n\n"
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "assistant")).title()
        content += f"{role}: {str(item.get('content', ''))}\n\n"
    if export_format == "docx":
        from docx import Document
        document = Document()
        document.add_heading("SUMMARIX AI Chat Export", 0)
        for item in messages:
            if not isinstance(item, dict):
                continue
            document.add_heading(
                str(item.get("role", "assistant")).title(), 2
            )
            document.add_paragraph(str(item.get("content", "")))
        output = io.BytesIO()
        document.save(output)
        output.seek(0)
        return send_file(
            output,
            as_attachment=True,
            download_name="summarix-chat.docx",
            mimetype=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
        )
    if export_format == "pdf":
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        output = io.BytesIO()
        pdf = canvas.Canvas(output, pagesize=A4)
        page_width, page_height = A4
        y = page_height - 40
        for line in content.splitlines():
            wrapped = [
                line[index:index + 95]
                for index in range(0, max(1, len(line)), 95)
            ]
            for part in wrapped:
                if y < 45:
                    pdf.showPage()
                    y = page_height - 40
                pdf.drawString(40, y, part)
                y -= 14
        pdf.save()
        output.seek(0)
        return send_file(
            output,
            as_attachment=True,
            download_name="summarix-chat.pdf",
            mimetype="application/pdf",
        )
    output = io.BytesIO(content.encode("utf-8"))
    return send_file(
        output,
        as_attachment=True,
        download_name="summarix-chat.txt",
        mimetype="text/plain; charset=utf-8",
    )
# =========================================================
# REGISTRATION AND LOGIN
# =========================================================
@app.route("/register", methods=["GET", "POST"])
def user_register():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        if len(username) < 3 or len(username) > 40:
            error = "Username must be between 3 and 40 characters."
        elif not valid_email(email):
            error = "Enter a valid email address."
        elif len(password) < 8:
            error = "Password must contain at least 8 characters."
        elif password != confirm_password:
            error = "Passwords do not match."
        else:
            try:
                with get_database() as connection:
                    cursor = connection.execute(
                        """
                        INSERT INTO users
                            (username, email, created_at, password_hash)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            username,
                            email,
                            datetime.now().isoformat(timespec="seconds"),
                            generate_password_hash(password),
                        ),
                    )
                    user_id = cursor.lastrowid
                session.clear()
                session["user_id"] = user_id
                session["username"] = username
                session["email"] = email
                return redirect(url_for("user_login", registered="1"))
            except sqlite3.IntegrityError:
                error = "That username or email is already registered."
    return render_template(
        "register.html",
        error=error,
        google_enabled=google_oauth_is_configured(),
    )
@app.route("/login", methods=["GET", "POST"])
def user_login():
    error = None
    registered = request.args.get("registered") == "1"
    if request.method == "POST":
        username_or_email = request.form.get(
            "username_or_email", ""
        ).strip()
        password = request.form.get("password", "")
        with get_database() as connection:
            user = connection.execute(
                """
                SELECT id, username, email, password_hash
                FROM users
                WHERE username = ? OR email = ?
                """,
                (username_or_email, username_or_email.lower()),
            ).fetchone()
        if (
            user
            and user["password_hash"]
            and check_password_hash(user["password_hash"], password)
        ):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["email"] = user["email"]
            return redirect(url_for("workspace"))
        error = "Invalid username/email or password."
    return render_template(
        "login.html",
        error=error,
        registered=registered,
        google_enabled=google_oauth_is_configured(),
    )
# =========================================================
# GOOGLE SIGN-IN
# =========================================================
@app.route("/auth/google")
def google_login():
    if not google_oauth_is_configured():
        return render_template(
            "login.html",
            error=(
                "Google Sign-In is not configured. Add GOOGLE_CLIENT_ID "
                "and GOOGLE_CLIENT_SECRET to your .env file."
            ),
            google_enabled=False,
        ), 503
    redirect_uri = url_for("google_callback", _external=True)
    return google.authorize_redirect(redirect_uri)
@app.route("/auth/google/callback")
def google_callback():
    if not google_oauth_is_configured():
        return redirect(url_for("user_login"))
    try:
        token = google.authorize_access_token()
        profile = token.get("userinfo") or {}
        email = (profile.get("email") or "").strip().lower()
        email_verified = profile.get("email_verified", False)
        display_name = (
            profile.get("name")
            or profile.get("given_name")
            or "Google User"
        ).strip()
        if not email or email_verified is not True:
            return render_template(
                "login.html",
                error=(
                    "Google did not return a verified email address. "
                    "Please try another account."
                ),
                google_enabled=True,
            ), 400
        with get_database() as connection:
            user = connection.execute(
                "SELECT id, username, email FROM users WHERE email = ?",
                (email,),
            ).fetchone()
            if user:
                user_id = user["id"]
                username = user["username"]
            else:
                base = re.sub(
                    r"[^a-zA-Z0-9_.-]",
                    "",
                    display_name.replace(" ", ""),
                )[:30]
                if len(base) < 3:
                    base = email.split("@", 1)[0]
                base = (
                    re.sub(r"[^a-zA-Z0-9_.-]", "", base)[:30]
                    or "googleuser"
                )
                username = base
                suffix = 1
                while connection.execute(
                    "SELECT 1 FROM users WHERE username = ?",
                    (username,),
                ).fetchone():
                    username = f"{base[:34]}{suffix}"
                    suffix += 1
                cursor = connection.execute(
                    """
                    INSERT INTO users
                        (username, email, created_at, password_hash)
                    VALUES (?, ?, ?, NULL)
                    """,
                    (
                        username,
                        email,
                        datetime.now().isoformat(timespec="seconds"),
                    ),
                )
                user_id = cursor.lastrowid
        session.clear()
        session["user_id"] = user_id
        session["username"] = username
        session["email"] = email
        return redirect(url_for("workspace"))
    except Exception:
        app.logger.exception("Google sign-in failed")
        return render_template(
            "login.html",
            error=(
                "Google sign-in could not be completed. "
                "Check your Google OAuth settings and try again."
            ),
            google_enabled=google_oauth_is_configured(),
        ), 400
# =========================================================
# USER PROFILE
# =========================================================
@app.route("/profile", methods=["GET", "POST"])
@login_required
def user_profile():
    message = None
    error = None
    user_id = session["user_id"]
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        if len(username) < 3 or len(username) > 40:
            error = "Username must be between 3 and 40 characters."
        elif not valid_email(email):
            error = "Enter a valid email address."
        else:
            try:
                with get_database() as connection:
                    connection.execute(
                        """
                        UPDATE users
                        SET username = ?, email = ?
                        WHERE id = ?
                        """,
                        (username, email, user_id),
                    )
                session["username"] = username
                session["email"] = email
                message = "Profile updated successfully."
            except sqlite3.IntegrityError:
                error = "That username or email is already in use."
    with get_database() as connection:
        user = connection.execute(
            """
            SELECT id, username, email, created_at
            FROM users WHERE id = ?
            """,
            (user_id,),
        ).fetchone()
    if not user:
        session.clear()
        return redirect(url_for("user_login"))
    return render_template(
        "profile.html",
        user=user,
        message=message,
        error=error,
        rag_stats=get_rag_stats(user_id),
    )
# =========================================================
# USER SETTINGS
# =========================================================
@app.route("/settings", methods=["GET", "POST"])
@login_required
def user_settings():
    message = None
    error = None
    user_id = session["user_id"]
    ensure_user_settings_table()

    if request.method == "POST":
        action = request.form.get("action", "preferences")
        if action == "password":
            current_password = request.form.get("current_password", "")
            new_password = request.form.get("new_password", "")
            confirm_password = request.form.get("confirm_password", "")
            if len(new_password) < 8:
                error = "New password must contain at least 8 characters."
            elif new_password != confirm_password:
                error = "New passwords do not match."
            else:
                with get_database() as connection:
                    user = connection.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
                    if not user:
                        error = "Account not found. Please sign in again."
                    elif not user["password_hash"]:
                        error = "This account uses Google Sign-In and has no local password to change."
                    elif not check_password_hash(user["password_hash"], current_password):
                        error = "Current password is incorrect."
                    else:
                        connection.execute("UPDATE users SET password_hash = ? WHERE id = ?", (generate_password_hash(new_password), user_id))
                        message = "Password changed successfully."
        elif action == "preferences":
            allowed = {
                "theme": {"light", "dark", "system"},
                "accent_color": {"purple", "blue", "green", "rose", "amber"},
                "font_size": {"small", "medium", "large"},
                "layout_density": {"compact", "comfortable"},
                "default_tool": {"summary", "paraphraser", "key_points", "important_questions", "chatbot"},
                "summary_length": {"short", "medium", "long"},
                "answer_style": {"concise", "balanced", "detailed"},
                "output_format": {"paragraph", "bullets", "table"},
                "rag_top_k": {"1", "2", "3", "4", "5", "6", "8"},
                "rag_citations": {"true", "false"},
                "rag_fallback": {"true", "false"},
            }
            values = {}
            for key, choices in allowed.items():
                submitted = request.form.get(key, DEFAULT_USER_SETTINGS[key]).strip().lower()
                if submitted not in choices:
                    error = f"Invalid value for {key.replace('_', ' ')}."
                    break
                values[key] = submitted
            reduced_motion = 1 if request.form.get("reduced_motion") == "on" else 0
            if not error:
                with get_database() as connection:
                    connection.execute("""
                        INSERT INTO user_settings (
                            user_id, theme, accent_color, font_size, layout_density,
                            reduced_motion, default_tool, summary_length,
                            answer_style, output_format, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(user_id) DO UPDATE SET
                            theme=excluded.theme, accent_color=excluded.accent_color,
                            font_size=excluded.font_size, layout_density=excluded.layout_density,
                            reduced_motion=excluded.reduced_motion, default_tool=excluded.default_tool,
                            summary_length=excluded.summary_length, answer_style=excluded.answer_style,
                            output_format=excluded.output_format, updated_at=excluded.updated_at
                    """, (
                        user_id, values["theme"], values["accent_color"], values["font_size"],
                        values["layout_density"], reduced_motion, values["default_tool"],
                        values["summary_length"], values["answer_style"], values["output_format"],
                        datetime.now().isoformat(timespec="seconds"),
                    ))
                message = "Your preferences have been saved successfully."
        else:
            error = "Unknown settings action."

    return render_template(
        "settings.html",
        settings=get_user_settings(user_id),
        rag_stats=get_rag_stats(user_id),
        message=message,
        error=error,
    )


# =========================================================
# DOCUMENT AND RESULT HISTORY
# =========================================================
# DOCUMENT AND RESULT HISTORY
# =========================================================
@app.route("/api/user-settings", methods=["GET", "POST"])
@login_required
def api_user_settings():
    user_id = session["user_id"]
    ensure_user_settings_table()
    if request.method == "GET":
        return jsonify(success=True, settings=get_user_settings(user_id))
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(success=False, error="Invalid settings data."), 400
    allowed = {
        "theme": {"light", "dark", "system"},
        "accent_color": {"purple", "blue", "green", "rose", "amber"},
        "font_size": {"small", "medium", "large"},
        "layout_density": {"compact", "comfortable"},
        "default_tool": {"summary", "paraphraser", "key_points", "important_questions", "chatbot"},
        "summary_length": {"short", "medium", "long"},
        "answer_style": {"concise", "balanced", "detailed"},
        "output_format": {"paragraph", "bullets", "table"},
        "rag_top_k": {"1", "2", "3", "4", "5", "6", "8"},
        "rag_citations": {"true", "false"},
        "rag_fallback": {"true", "false"},
    }
    current = get_user_settings(user_id)
    values = {}
    for key, choices in allowed.items():
        value = str(data.get(key, current.get(key, DEFAULT_USER_SETTINGS[key]))).strip().lower()
        if value not in choices:
            return jsonify(success=False, error=f"Invalid setting: {key}"), 400
        values[key] = value
    motion = data.get("reduced_motion", current.get("reduced_motion", 0))
    reduced_motion = 1 if motion in (True, 1, "1", "on", "true") else 0
    with get_database() as connection:
        connection.execute("""
            INSERT INTO user_settings (
                user_id, theme, accent_color, font_size, layout_density,
                reduced_motion, default_tool, summary_length, answer_style,
                output_format, rag_top_k, rag_citations, rag_fallback, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                theme=excluded.theme, accent_color=excluded.accent_color,
                font_size=excluded.font_size, layout_density=excluded.layout_density,
                reduced_motion=excluded.reduced_motion, default_tool=excluded.default_tool,
                summary_length=excluded.summary_length, answer_style=excluded.answer_style,
                output_format=excluded.output_format, rag_top_k=excluded.rag_top_k,
                rag_citations=excluded.rag_citations, rag_fallback=excluded.rag_fallback,
                updated_at=excluded.updated_at
        """, (
            user_id, values["theme"], values["accent_color"], values["font_size"],
            values["layout_density"], reduced_motion, values["default_tool"],
            values["summary_length"], values["answer_style"], values["output_format"],
            int(values["rag_top_k"]), 1 if values["rag_citations"] == "true" else 0,
            1 if values["rag_fallback"] == "true" else 0,
            datetime.now().isoformat(timespec="seconds"),
        ))
    return jsonify(success=True, message="Settings saved successfully.", settings=get_user_settings(user_id))


@app.after_request
def apply_saved_user_preferences(response):
    """Apply the current user's saved visual preferences to every HTML page."""
    if ("user_id" not in session or response.status_code != 200
            or "text/html" not in response.headers.get("Content-Type", "")):
        return response
    try:
        prefs = get_user_settings(session["user_id"])
        accent_map = {
            "purple": ("#a18aff", "161,138,255"),
            "blue": ("#60a5fa", "96,165,250"),
            "green": ("#4ade80", "74,222,128"),
            "rose": ("#fb7185", "251,113,133"),
            "amber": ("#fbbf24", "251,191,36"),
        }
        accent, rgb = accent_map.get(prefs.get("accent_color"), accent_map["purple"])
        theme = prefs.get("theme", "dark")
        font_size = {"small":"13px", "medium":"14px", "large":"16px"}.get(prefs.get("font_size"), "14px")
        density = prefs.get("layout_density", "comfortable")
        motion = "reduced" if prefs.get("reduced_motion") else "normal"
        injection = f"""
<style id="summarix-global-preferences">
:root{{--summarix-accent:{accent};--summarix-accent-rgb:{rgb};--summarix-font-size:{font_size};}}
html{{font-size:var(--summarix-font-size)!important;}}
html[data-summarix-theme="light"]{{
 color-scheme:light!important;
 --bg:#f4f6fc!important;--background:#f4f6fc!important;--background-soft:#edf1f8!important;
 --surface:#fff!important;--surface2:#f7f8fd!important;--surface-hover:#eef1f8!important;
 --sidebar:#fff!important;--panel:#fff!important;--panel-light:#f7f8fd!important;--input:#f7f8fc!important;
 --line:rgba(43,54,90,.16)!important;--border:rgba(43,54,90,.16)!important;--border-light:rgba(43,54,90,.24)!important;
 --text:#1b2340!important;--text-soft:#33415f!important;--muted:#68728c!important;
 --accent:var(--summarix-accent)!important;--purple:var(--summarix-accent)!important;
 --primary:var(--summarix-accent)!important;--primary-dark:var(--summarix-accent)!important;
}}
html[data-summarix-theme="dark"]{{
 color-scheme:dark!important;
 --bg:#0a0d18!important;--background:#07111f!important;--background-soft:#0b192b!important;
 --surface:#111728!important;--surface2:#0d1221!important;--surface-hover:#171e32!important;
 --sidebar:#0d1120!important;--panel:#10213a!important;--panel-light:#142943!important;--input:#091729!important;
 --line:rgba(158,169,210,.14)!important;--border:rgba(163,184,219,.16)!important;--border-light:rgba(163,184,219,.28)!important;
 --text:#f1f3ff!important;--text-soft:#cfdaeb!important;--muted:#929bb8!important;
 --accent:var(--summarix-accent)!important;--purple:var(--summarix-accent)!important;
 --primary:var(--summarix-accent)!important;--primary-dark:var(--summarix-accent)!important;
}}
html[data-summarix-theme="light"] body{{
 background:var(--bg)!important;color:var(--text)!important;
}}
html[data-summarix-theme="light"] .panel,
html[data-summarix-theme="light"] .tool-panel,
html[data-summarix-theme="light"] .result-panel,
html[data-summarix-theme="light"] .topbar,
html[data-summarix-theme="light"] .sidebar,
html[data-summarix-theme="light"] .card,
html[data-summarix-theme="light"] .quick-link,
html[data-summarix-theme="light"] .profile-overview,
html[data-summarix-theme="light"] .security-intro,
html[data-summarix-theme="light"] .summary-card,
html[data-summarix-theme="light"] .history-panel,
html[data-summarix-theme="light"] .toolbar,
html[data-summarix-theme="light"] .table-wrap,
html[data-summarix-theme="light"] .empty-state,
html[data-summarix-theme="light"] .no-results,
html[data-summarix-theme="light"] .sidebar-note,
html[data-summarix-theme="light"] .panel-footer,
html[data-summarix-theme="light"] .document-question,
html[data-summarix-theme="light"] .chat-main,
html[data-summarix-theme="light"] .chat-sidebar,
html[data-summarix-theme="light"] .chat-composer,
html[data-summarix-theme="light"] .copilot-header,
html[data-summarix-theme="light"] .messages,
html[data-summarix-theme="light"] .suggestions,
html[data-summarix-theme="light"] .file-drop,
html[data-summarix-theme="light"] .empty,
html[data-summarix-theme="light"] .selected-file-status,
html[data-summarix-theme="light"] .count-badge,
html[data-summarix-theme="light"] .copilot{{
 background:#fff!important;color:#1c2540!important;border-color:rgba(43,54,90,.16)!important;
}}
html[data-summarix-theme="light"] h1,html[data-summarix-theme="light"] h2,
html[data-summarix-theme="light"] h3,html[data-summarix-theme="light"] p,
html[data-summarix-theme="light"] label,html[data-summarix-theme="light"] strong,
html[data-summarix-theme="light"] .hero h1,html[data-summarix-theme="light"] .panel-heading h2{{
 color:#1c2540;
}}
html[data-summarix-theme="light"] input,html[data-summarix-theme="light"] select,
html[data-summarix-theme="light"] textarea,html[data-summarix-theme="light"] .result{{
 background:#f7f8fc!important;color:#1c2540!important;border-color:#d8deec!important;
}}
html[data-summarix-theme="light"] .profile-dropdown{{background:#fff!important;color:#1c2540!important;}}
html[data-summarix-theme="light"] .profile-dropdown a{{color:#1c2540!important;}}
html[data-summarix-theme="light"] .nav-link{{color:#53617c!important;}}
html[data-summarix-theme="light"] .nav-link.active{{color:#293454!important;background:#eef0f8!important;border-color:#d8deec!important;}}
html[data-summarix-theme="light"] .brand-subtitle,
html[data-summarix-theme="light"] .nav-label,
html[data-summarix-theme="light"] .sidebar-note-title,
html[data-summarix-theme="light"] .sidebar-note p,
html[data-summarix-theme="light"] .summary-caption,
html[data-summarix-theme="light"] .summary-label,
html[data-summarix-theme="light"] .breadcrumb,
html[data-summarix-theme="light"] .subtitle,
html[data-summarix-theme="light"] .field-hint,
html[data-summarix-theme="light"] .strength-label,
html[data-summarix-theme="light"] .page-footer,
html[data-summarix-theme="light"] .panel-subtitle{{color:#68728c!important;}}
html[data-summarix-theme="light"] .document-row{{border-color:#e1e5ef!important;}}
html[data-summarix-theme="light"] .document-row:hover{{background:#f3f5fa!important;}}
html[data-summarix-theme="light"] .message{{background:#f0f2f8!important;color:#1b2340!important;border-color:#dce1ec!important;}}
html[data-summarix-theme="light"] .message.user{{background:var(--summarix-accent)!important;color:#fff!important;}}
html[data-summarix-theme="light"] .video-card{{background:#f0f3f9!important;color:#25314d!important;border-color:#dce1ec!important;}}
button.generate,button.open-chat,.button-primary,.generate{{background:var(--summarix-accent)!important;border-color:var(--summarix-accent)!important;}}
a:hover,.nav-link.active,.nav-link:hover,.eyebrow,.hero>p,.panel-heading p{{color:var(--summarix-accent)!important;}}
:focus-visible{{outline-color:var(--summarix-accent)!important;}}
html[data-summarix-density="compact"] .panel{{padding:18px!important;}}
html[data-summarix-density="compact"] .setting-row{{padding-top:9px!important;padding-bottom:9px!important;}}
html[data-summarix-motion="reduced"] *,html[data-summarix-motion="reduced"] *:before,
html[data-summarix-motion="reduced"] *:after{{animation:none!important;transition:none!important;scroll-behavior:auto!important;}}
</style>
<script>
(()=>{{
const root=document.documentElement;
let theme={json.dumps(theme)};
if(theme==="system") theme=matchMedia("(prefers-color-scheme: light)").matches?"light":"dark";
root.dataset.summarixTheme=theme;
root.dataset.summarixDensity={json.dumps(density)};
root.dataset.summarixMotion={json.dumps(motion)};
root.style.setProperty("--accent",{json.dumps(accent)});
root.style.setProperty("--accent-rgb",{json.dumps(rgb)});
const sync=()=>{{if({str(prefs.get("theme") == "system").lower()}){{root.dataset.summarixTheme=matchMedia("(prefers-color-scheme: light)").matches?"light":"dark";}}}};
matchMedia("(prefers-color-scheme: light)").addEventListener?.("change",sync);
}})();
</script>
"""
        body = response.get_data(as_text=True)
        if "</head>" in body.lower():
            idx = body.lower().rfind("</head>")
            body = body[:idx] + injection + body[idx:]
            response.set_data(body)
        if request.path in ("/workspace", "/chat"):
            response.headers["Cache-Control"] = "no-store"
    except Exception:
        app.logger.exception("Could not apply saved user preferences")
    return response
@app.route("/history")
@login_required
def user_history():
    with get_database() as connection:
        uploaded = connection.execute(
            """
            SELECT documents.id, documents.filename, documents.uploaded_at,
                   (SELECT COUNT(*) FROM document_chunks
                    WHERE document_chunks.document_id = documents.id
                      AND document_chunks.user_id = documents.user_id) AS chunk_count,
                   (SELECT COUNT(*) FROM document_chunks
                    WHERE document_chunks.document_id = documents.id
                      AND document_chunks.user_id = documents.user_id
                      AND document_chunks.embedding_json IS NOT NULL) AS embedded_chunk_count
            FROM documents
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 200
            """,
            (session["user_id"],),
        ).fetchall()
        saved = connection.execute(
            """
            SELECT id, filename, original_filename, tool, created_at
            FROM saved_results
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT 200
            """,
            (session["user_id"],),
        ).fetchall()
    items = []
    for row in uploaded:
        item = dict(row)
        item["kind"] = "document"
        item["history_type"] = "Uploaded document"
        items.append(item)
    for row in saved:
        item = dict(row)
        item["kind"] = "result"
        item["result_id"] = item["id"]
        item["uploaded_at"] = item["created_at"]
        item["history_type"] = (
            "Saved AI result · "
            + str(item.get("tool", "result"))
            .replace("_", " ")
            .title()
        )
        items.append(item)
    items.sort(
        key=lambda item: str(item.get("uploaded_at", "")),
        reverse=True,
    )
    return render_template(
        "history.html",
        documents=items[:200],
        rag_stats=get_rag_stats(session["user_id"]),
    )
# =========================================================
# LOGOUT
# =========================================================
@app.route("/logout")
def user_logout():
    session.clear()
    return redirect(url_for("user_login"))
# =========================================================
# ADMIN AUTHENTICATION AND DASHBOARD
# =========================================================
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with get_database() as connection:
            admin = connection.execute(
                """
                SELECT id, username, password
                FROM admins
                WHERE username = ?
                """,
                (username,),
            ).fetchone()
        if admin and check_password_hash(admin["password"], password):
            session.clear()
            session["admin_id"] = admin["id"]
            session["admin_username"] = admin["username"]
            return redirect(url_for("admin_dashboard"))
        error = "Invalid username or password."
    return render_template("admin_login.html", error=error)
@app.route("/admin/dashboard")
def admin_dashboard():
    if "admin_id" not in session:
        return redirect(url_for("admin_login"))
    today = datetime.now().date()
    chart_days = [today - timedelta(days=offset) for offset in range(6, -1, -1)]
    week_start = chart_days[0].isoformat()
    with get_database() as connection:
        admin_count = connection.execute(
            "SELECT COUNT(*) FROM admins"
        ).fetchone()[0]
        user_count = connection.execute(
            "SELECT COUNT(*) FROM users"
        ).fetchone()[0]
        document_count = connection.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]
        activity_count = connection.execute(
            "SELECT COUNT(*) FROM activity_logs"
        ).fetchone()[0]
        saved_result_count = connection.execute(
            "SELECT COUNT(*) FROM saved_results"
        ).fetchone()[0]
        recent_activities = connection.execute(
            """
            SELECT users.username, activity_logs.action,
                   activity_logs.details, activity_logs.created_at
            FROM activity_logs
            LEFT JOIN users ON users.id = activity_logs.user_id
            ORDER BY activity_logs.id DESC
            LIMIT 10
            """
        ).fetchall()
        user_rows = connection.execute(
            """
            SELECT date(created_at) AS day, COUNT(*) AS total
            FROM users
            WHERE date(created_at) >= ?
            GROUP BY date(created_at)
            """,
            (week_start,),
        ).fetchall()
        document_rows = connection.execute(
            """
            SELECT date(uploaded_at) AS day, COUNT(*) AS total
            FROM documents
            WHERE date(uploaded_at) >= ?
            GROUP BY date(uploaded_at)
            """,
            (week_start,),
        ).fetchall()
    user_counts = {row["day"]: row["total"] for row in user_rows}
    document_counts = {row["day"]: row["total"] for row in document_rows}
    return render_template(
        "admin_dashboard.html",
        admin_username=session.get("admin_username", "Admin"),
        admin_count=admin_count,
        user_count=user_count,
        document_count=document_count,
        saved_result_count=saved_result_count,
        activity_count=activity_count,
        recent_activities=recent_activities,
        chart_labels=[day.strftime("%a") for day in chart_days],
        user_chart_data=[user_counts.get(day.isoformat(), 0) for day in chart_days],
        document_chart_data=[
            document_counts.get(day.isoformat(), 0) for day in chart_days
        ],
    )
@app.route("/admin/activity/export")
def admin_activity_export():
    if "admin_id" not in session:
        return redirect(url_for("admin_login"))

    action_filter = request.args.get("action", "").strip()
    search_query = request.args.get("q", "").strip()
    filters = []
    params = []
    if action_filter:
        filters.append("activity_logs.action LIKE ?")
        params.append(f"%{action_filter}%")
    if search_query:
        filters.append("(users.username LIKE ? OR activity_logs.details LIKE ?)")
        params.extend([f"%{search_query}%", f"%{search_query}%"])
    where_sql = "WHERE " + " AND ".join(filters) if filters else ""
    with get_database() as connection:
        activities = connection.execute(f"""
            SELECT
                activity_logs.id,
                users.username,
                activity_logs.action,
                activity_logs.details,
                activity_logs.created_at
            FROM activity_logs
            LEFT JOIN users
                ON users.id = activity_logs.user_id
            {where_sql}
            ORDER BY activity_logs.id DESC
        """, params).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "ID",
        "Username",
        "Action",
        "Details",
        "Date"
    ])

    for item in activities:
        writer.writerow([
            item["id"],
            item["username"] or "Unknown user",
            item["action"],
            item["details"] or "",
            item["created_at"]
        ])

    csv_data = io.BytesIO(
        output.getvalue().encode("utf-8-sig")
    )

    return send_file(
        csv_data,
        mimetype="text/csv",
        as_attachment=True,
        download_name="summarix_activity_report.csv"
    )
@app.route("/admin/logout", endpoint="admin_logout")
def admin_logout():
    session.pop("admin_id", None)
    session.pop("admin_username", None)
    return redirect(url_for("admin_login"))
@app.route("/admin/users")
def admin_users():
    if "admin_id" not in session:
        return redirect(url_for("admin_login"))
    page = max(1, request.args.get("page", 1, type=int))
    search_query = request.args.get("q", "").strip()
    page_size = 20
    where_sql = ""
    query_params = []
    if search_query:
        where_sql = "WHERE username LIKE ? OR email LIKE ?"
        query_params = [f"%{search_query}%", f"%{search_query}%"]

    with get_database() as connection:
        total_users = connection.execute(
            f"SELECT COUNT(*) FROM users {where_sql}", query_params
        ).fetchone()[0]
        total_pages = max(1, (total_users + page_size - 1) // page_size)
        page = min(page, total_pages)
        offset = (page - 1) * page_size
        users = connection.execute(
            f"""
            SELECT id, username, email, created_at
            FROM users
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            [*query_params, page_size, offset],
        ).fetchall()
    return render_template(
        "admin_users.html",
        users=users,
        total=total_users,
        page=page,
        total_pages=total_pages,
        search_query=search_query,
        admin_flash=session.pop("admin_flash", None),
    )
@app.route("/admin/documents")
def admin_documents():
    if "admin_id" not in session:
        return redirect(url_for("admin_login"))
    page = max(1, request.args.get("page", 1, type=int))
    search_query = request.args.get("q", "").strip()
    page_size = 20
    where_sql = ""
    query_params = []
    if search_query:
        where_sql = """
            WHERE documents.filename LIKE ?
               OR users.username LIKE ?
               OR users.email LIKE ?
        """
        query_params = [
            f"%{search_query}%",
            f"%{search_query}%",
            f"%{search_query}%",
        ]
    with get_database() as connection:
        total = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM documents
            LEFT JOIN users ON users.id = documents.user_id
            {where_sql}
            """,
            query_params,
        ).fetchone()[0]
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = min(page, total_pages)
        offset = (page - 1) * page_size
        documents = connection.execute(
            f"""
            SELECT documents.id, documents.filename,
                   documents.uploaded_at, users.username, users.email
            FROM documents
            LEFT JOIN users ON users.id = documents.user_id
            {where_sql}
            ORDER BY documents.id DESC
            LIMIT ? OFFSET ?
            """,
            [*query_params, page_size, offset],
        ).fetchall()
    return render_template(
        "admin_documents.html",
        documents=documents,
        total=total,
        page=page,
        total_pages=total_pages,
        search_query=search_query,
        admin_flash=session.pop("admin_flash", None),
    )


@app.route("/admin/users/<int:user_id>/reset-password", methods=["POST"])
def admin_reset_user_password(user_id):
    if "admin_id" not in session:
        return redirect(url_for("admin_login"))
    import secrets
    import string

    alphabet = string.ascii_letters + string.digits + "!@#$%"
    temporary_password = "".join(secrets.choice(alphabet) for _ in range(16))
    with get_database() as connection:
        user = connection.execute(
            "SELECT id, username FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if not user:
            return "User not found.", 404
        connection.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (generate_password_hash(temporary_password), user_id),
        )
    session["admin_flash"] = (
        f"Temporary password for {user['username']}: {temporary_password}"
    )
    return redirect(url_for("admin_users"))


@app.route("/admin/documents/<int:document_id>/delete", methods=["POST"])
def admin_delete_document(document_id):
    if "admin_id" not in session:
        return redirect(url_for("admin_login"))
    with get_database() as connection:
        document = connection.execute(
            "SELECT id, filename FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if not document:
            return "Document not found.", 404
        connection.execute(
            "DELETE FROM document_chunks WHERE document_id = ?",
            (document_id,),
        )
        connection.execute(
            "DELETE FROM documents WHERE id = ?",
            (document_id,),
        )
    session["admin_flash"] = f"Deleted document: {document['filename']}"
    return redirect(url_for("admin_documents"))


@app.route("/admin/rag")
def admin_rag():
    if "admin_id" not in session:
        return redirect(url_for("admin_login"))
    with get_database() as connection:
        document_count = connection.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]
        chunk_row = connection.execute(
            """
            SELECT COUNT(*) AS chunks,
                   SUM(CASE WHEN embedding_json IS NOT NULL THEN 1 ELSE 0 END) AS embedded
            FROM document_chunks
            """
        ).fetchone()
        model_rows = connection.execute(
            """
            SELECT COALESCE(embedding_model, 'Not indexed') AS model,
                   COUNT(*) AS chunks
            FROM document_chunks
            GROUP BY COALESCE(embedding_model, 'Not indexed')
            ORDER BY chunks DESC
            """
        ).fetchall()
        recent_documents = connection.execute(
            """
            SELECT documents.id, documents.filename,
                   documents.uploaded_at, users.username,
                   COUNT(document_chunks.id) AS chunks,
                   SUM(CASE WHEN document_chunks.embedding_json IS NOT NULL THEN 1 ELSE 0 END) AS embedded
            FROM documents
            LEFT JOIN users ON users.id = documents.user_id
            LEFT JOIN document_chunks ON document_chunks.document_id = documents.id
            GROUP BY documents.id, documents.filename, documents.uploaded_at, users.username
            ORDER BY documents.id DESC
            LIMIT 20
            """
        ).fetchall()
    chunks = int(chunk_row["chunks"] or 0)
    embedded = int(chunk_row["embedded"] or 0)
    return render_template(
        "admin_rag.html",
        admin_username=session.get("admin_username", "Admin"),
        document_count=document_count,
        chunk_count=chunks,
        embedded_chunk_count=embedded,
        pending_chunk_count=max(chunks - embedded, 0),
        coverage=round((embedded / chunks * 100) if chunks else 0, 1),
        model_rows=model_rows,
        recent_documents=recent_documents,
        admin_flash=session.pop("admin_flash", None),
    )


@app.route("/admin/rag/documents/<int:document_id>/reindex", methods=["POST"])
def admin_reindex_document(document_id):
    if "admin_id" not in session:
        return redirect(url_for("admin_login"))
    with get_database() as connection:
        document = connection.execute(
            "SELECT id, filename, user_id FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if not document:
            return "Document not found.", 404
        file_path = find_uploaded_document_file(document["filename"])
        if not file_path:
            session["admin_flash"] = "Original upload is unavailable; re-index cannot run."
            return redirect(url_for("admin_rag"))
        extracted_document = extract_document(file_path)
        indexed_chunks = embed_document_chunks(
            extracted_document["name"],
            extracted_document["chunks"],
        )
        now = datetime.now().isoformat(timespec="seconds")
        connection.execute(
            "DELETE FROM document_chunks WHERE document_id = ?",
            (document_id,),
        )
        save_document_chunks(
            connection,
            document_id,
            document["user_id"],
            indexed_chunks,
            now,
        )
    session["admin_flash"] = f"Re-indexed document: {document['filename']}"
    return redirect(url_for("admin_rag"))
# =========================================================
# SAVED RESULTS
# =========================================================
@app.route("/saved-result/<result_id>")
@login_required
def view_saved_result(result_id):
    with get_database() as connection:
        saved = connection.execute(
            """
            SELECT id, filename, original_filename, tool, created_at, file_path
            FROM saved_results
            WHERE id = ? AND user_id = ?
            """,
            (result_id, session["user_id"]),
        ).fetchone()
    if not saved:
        return "Saved result not found.", 404
    file_path = saved["file_path"]
    if (
        not is_path_inside(file_path, SAVED_RESULTS_FOLDER)
        or not os.path.isfile(file_path)
    ):
        return "The saved text file is unavailable.", 404
    with open(file_path, "r", encoding="utf-8") as result_file:
        content = result_file.read()
    return render_template(
        "saved_result.html",
        saved=saved,
        content=content,
    )
@app.route("/saved-result/<result_id>/download")
@login_required
def download_saved_result(result_id):
    with get_database() as connection:
        saved = connection.execute(
            """
            SELECT filename, file_path
            FROM saved_results
            WHERE id = ? AND user_id = ?
            """,
            (result_id, session["user_id"]),
        ).fetchone()
    if not saved:
        return "Saved result not found.", 404
    file_path = saved["file_path"]
    if (
        not is_path_inside(file_path, SAVED_RESULTS_FOLDER)
        or not os.path.isfile(file_path)
    ):
        return "The saved text file is unavailable.", 404
    return send_file(
        file_path,
        as_attachment=True,
        download_name=saved["filename"],
        mimetype="text/plain; charset=utf-8",
    )
# =========================================================
# ERROR HANDLERS
# =========================================================
@app.errorhandler(413)
def file_too_large(error):
    if request.path.startswith("/api/"):
        return jsonify(
            success=False,
            error="File is too large. Maximum size is 25 MB.",
        ), 413
    return (
        "File is too large. Maximum upload size is 25 MB.",
        413,
    )
# =========================================================
# RUN APPLICATION
# =========================================================
if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    host = os.getenv("HOST", "0.0.0.0")
    print(f"SUMMARIX AI listening on {host}:{port}")
    app.run(
        # Render and other hosts provide PORT and require binding to all interfaces.
        host=host,
        port=port,
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
        use_reloader=False,
        threaded=True,
    )
