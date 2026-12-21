import hmac
import logging
import os
import secrets
import tempfile
import threading
from functools import wraps

from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from werkzeug.utils import secure_filename

from config import settings
from routes.chat_stream import chat_bp
from tasks.workers import compute_file_hash, get_db_connection, ingest_file_sync

try:
    from tasks.workers import ingest_document_task, ingest_media_task

    CELERY_AVAILABLE = bool(settings.celery_broker_url)
except Exception as exc:
    logging.warning("Celery workers unavailable (%s). Using background thread fallback.", exc)
    CELERY_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = settings.secret_key or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

app.register_blueprint(chat_bp)

UPLOAD_FOLDER = settings.upload_dir
ALLOWED_EXTENSIONS = {
    "txt", "pdf", "png", "jpg", "jpeg", "gif", "csv", "md",
    "py", "js", "ts", "html", "css", "mp4", "mp3", "wav", "mov", "avi",
}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_ORIGINS = {
    origin.strip() for origin in settings.cors_allowed_origins.split(",") if origin.strip()
}


@app.after_request
def add_cors_headers(response):
    origin = request.headers.get("Origin", "")
    if origin and (origin in ALLOWED_ORIGINS or "*" in ALLOWED_ORIGINS):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Headers"] = (
            "Content-Type, X-BYOK-API-Key, X-BYOK-Provider, X-BYOK-Model"
        )
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.context_processor
def inject_branding():
    return {
        "app_name": settings.app_name,
        "company_name": settings.company_name,
        "company_website_url": settings.company_website_url,
    }


def _verify_credentials(username: str, password: str):
    """Verifies configured admin or user credentials in constant time."""
    user_key = username.lower()
    if settings.admin_username and settings.admin_password:
        if hmac.compare_digest(user_key, settings.admin_username.lower()) and hmac.compare_digest(
            password, settings.admin_password
        ):
            return "admin"
    if settings.user_username and settings.user_password:
        if hmac.compare_digest(user_key, settings.user_username.lower()) and hmac.compare_digest(
            password, settings.user_password
        ):
            return "user"
    return None


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "logged_in" not in session:
            return redirect(url_for("login", next=request.url))
        return f(*args, **kwargs)

    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "logged_in" not in session:
            return redirect(url_for("login", next=request.url))
        if session.get("role") != "admin":
            return jsonify({"error": "Admin privileges required."}), 403
        return f(*args, **kwargs)

    return decorated


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def dispatch_file_ingestion(file_path: str):
    """Dispatches file to Celery queue (when configured) or a background thread."""
    ext = os.path.splitext(file_path)[1].lower()
    is_media = ext in {".mp4", ".avi", ".mov", ".mp3", ".wav"}

    if CELERY_AVAILABLE:
        try:
            file_hash = compute_file_hash(file_path)
            if is_media:
                ingest_media_task.delay(file_path, file_hash)
            else:
                ingest_document_task.delay(file_path, file_hash)
            logger.info("Queued Celery ingestion for %s", os.path.basename(file_path))
            return
        except Exception as exc:
            logger.warning("Celery dispatch failed (%s); falling back to thread.", exc)

    thread = threading.Thread(target=ingest_file_sync, args=(file_path,), daemon=True)
    thread.start()


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "app": settings.app_name})


@app.route("/")
def welcome():
    return render_template("welcome.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if not username or not password:
            flash("Please enter both username and password.")
            return render_template("login.html")

        role = _verify_credentials(username, password)
        if role == "admin":
            session["logged_in"] = True
            session["username"] = username
            session["role"] = "admin"
            return redirect(url_for("admin_workspace"))
        if role == "user":
            session["logged_in"] = True
            session["username"] = username
            session["role"] = "user"
            return redirect(url_for("chat_view"))

        if settings.allow_guest_demo:
            session["logged_in"] = True
            session["username"] = username
            session["role"] = "user"
            return redirect(url_for("chat_view"))

        flash("Invalid credentials. Configure ADMIN_USERNAME/ADMIN_PASSWORD or USER_USERNAME/USER_PASSWORD in .env.")
        return render_template("login.html")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("welcome"))


@app.route("/chat")
@login_required
def chat_view():
    files = (
        sorted(f for f in os.listdir(UPLOAD_FOLDER) if os.path.isfile(os.path.join(UPLOAD_FOLDER, f)))
        if os.path.exists(UPLOAD_FOLDER)
        else []
    )
    return render_template("chat.html", username=session.get("username", "User"), files=files)


@app.route("/admin")
@login_required
def admin_workspace():
    if session.get("role") != "admin":
        flash("Admin privileges required to access the management workspace.")
        return redirect(url_for("chat_view"))
    files = (
        sorted(f for f in os.listdir(UPLOAD_FOLDER) if os.path.isfile(os.path.join(UPLOAD_FOLDER, f)))
        if os.path.exists(UPLOAD_FOLDER)
        else []
    )
    return render_template("admin_dashboard.html", files=files, username=session.get("username", "Admin"))


@app.route("/upload", methods=["POST"])
@admin_required
def upload_file():
    if "file" not in request.files:
        flash("No file provided.")
        return redirect(url_for("admin_workspace"))

    files = request.files.getlist("file")
    if not files or files[0].filename == "":
        flash("No files selected.")
        return redirect(url_for("admin_workspace"))

    saved_count = 0
    for uploaded in files:
        if uploaded and allowed_file(uploaded.filename):
            filename = secure_filename(uploaded.filename)
            saved_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            uploaded.save(saved_path)
            dispatch_file_ingestion(saved_path)
            saved_count += 1

    flash(f"{saved_count} file(s) uploaded. Ingestion queued." if saved_count else "No valid files uploaded.")
    return redirect(url_for("admin_workspace"))


@app.route("/delete/<filename>", methods=["POST"])
@admin_required
def delete_file(filename):
    is_ajax = (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.is_json
        or request.headers.get("Accept", "").startswith("application/json")
    )
    safe_name = secure_filename(filename)
    if not safe_name or not allowed_file(safe_name):
        if is_ajax:
            return jsonify({"status": "error", "message": "Invalid filename"}), 400
        flash("Invalid filename.")
        return redirect(url_for("admin_workspace"))

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    if not os.path.exists(file_path):
        if is_ajax:
            return jsonify({"status": "error", "message": "File not found"}), 404
        flash("File not found.")
        return redirect(url_for("admin_workspace"))

    try:
        file_hash = compute_file_hash(file_path)
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM ingestion_manifest WHERE file_hash = %s", (file_hash,))
            conn.commit()
        os.remove(file_path)
        if is_ajax:
            return jsonify({"status": "success", "filename": safe_name})
        flash(f"{safe_name} deleted from knowledge base.")
    except Exception as exc:
        logger.error("Error deleting file: %s", exc)
        if is_ajax:
            return jsonify({"status": "error", "message": "Delete failed"}), 500
        flash("Error deleting file.")

    return redirect(url_for("admin_workspace"))


@app.route("/api/manifest", methods=["GET"])
@login_required
def get_manifest_status():
    try:
        manifest_items = []
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT file_hash, file_uri, file_type, status, chunk_count, error_log, last_ingested_at
                    FROM ingestion_manifest
                    ORDER BY last_ingested_at DESC;
                    """
                )
                for row in cur.fetchall():
                    manifest_items.append(
                        {
                            "file_hash": row[0],
                            "file_name": os.path.basename(row[1]),
                            "file_type": row[2],
                            "status": row[3],
                            "chunk_count": row[4],
                            "error_log": row[5],
                            "last_ingested_at": row[6].isoformat() if row[6] else None,
                        }
                    )
        return jsonify({"manifest": manifest_items})
    except Exception as exc:
        logger.error("Manifest query failed: %s", exc)
        return jsonify({"error": "Manifest unavailable"}), 500


@app.route("/api/transcribe", methods=["POST"])
@login_required
def transcribe_audio():
    """Voice-to-text transcription endpoint using the configured Whisper model."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    audio_file = request.files["audio"]
    temp_path = None
    try:
        from openai import OpenAI

        client = OpenAI()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as temp_audio:
            audio_file.save(temp_audio.name)
            temp_path = temp_audio.name

        with open(temp_path, "rb") as f:
            transcription = client.audio.transcriptions.create(model=settings.whisper_model, file=f)

        return jsonify({"text": transcription.text.strip()})
    except Exception as exc:
        logger.error("Audio transcription failed: %s", type(exc).__name__)
        return jsonify({"error": "Transcription failed"}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    logger.info("%s starting on port %d", settings.app_name, settings.port)
    app.run(debug=settings.flask_debug, host="0.0.0.0", port=settings.port)
