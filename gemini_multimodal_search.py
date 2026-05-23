#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════╗
║   Gemini Multimodal Search  —  single-file app       ║
║   Model: gemini-embedding-2-preview  (3072-dim)      ║
║   pip install flask google-genai numpy pillow        ║
╚══════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, json, sqlite3, base64, hashlib, io, time, subprocess, threading
import mimetypes, struct, tempfile, shutil
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image as PILImage
from flask import Flask, request, jsonify, send_file, abort

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR   = SCRIPT_DIR / ".gemini_search"
DB_PATH   = APP_DIR / "index.db"
THUMB_DIR = APP_DIR / "thumbs"
ENV_FILE  = APP_DIR / ".env"
HNSW_INDEX_PATH = APP_DIR / "hnsw_index.bin"
HNSW_META_PATH  = APP_DIR / "hnsw_index.json"
APP_DIR.mkdir(exist_ok=True)
THUMB_DIR.mkdir(exist_ok=True)

HNSW_INSTALL_HELP = (
    "Fast HNSW search requires hnswlib. Try: pip install hnswlib. "
    "On Windows with newer Python versions, pip may need Microsoft C++ Build Tools, "
    "or use a Python 3.10-3.12 virtual environment where prebuilt wheels are more likely."
)

MODEL_ID         = "gemini-embedding-2-preview"
EMBED_DIM        = 3072
VIDEO_MAX_SEC    = 90
AUDIO_MAX_SEC    = 80
PDF_CHUNK_PAGES  = 3
AUTO_SCAN_INTERVAL_SEC = 60
THUMB_SIZE       = (320, 240)

SUPPORTED_IMAGE  = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
SUPPORTED_AUDIO  = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}
SUPPORTED_VIDEO  = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
SUPPORTED_PDF    = {".pdf"}
ALL_SUPPORTED    = SUPPORTED_IMAGE | SUPPORTED_AUDIO | SUPPORTED_VIDEO | SUPPORTED_PDF

MIME_MAP = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp",
    ".mp3": "audio/mp3", ".wav": "audio/wav", ".ogg": "audio/ogg",
    ".flac": "audio/flac", ".m4a": "audio/m4a", ".aac": "audio/aac",
    ".mp4": "video/mp4", ".mov": "video/mov", ".avi": "video/avi",
    ".mkv": "video/mkv", ".webm": "video/webm",
    ".pdf": "application/pdf",
}

# ─────────────────────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS items (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                path        TEXT    NOT NULL UNIQUE,
                filename    TEXT    NOT NULL,
                modality    TEXT    NOT NULL,
                mime_type   TEXT    NOT NULL,
                file_size   INTEGER,
                file_mtime  REAL,
                file_hash   TEXT,
                embedding   BLOB,
                embedding_size INTEGER,
                thumb_path  TEXT,
                status      TEXT    DEFAULT 'pending',
                error_msg   TEXT,
                indexed_at  REAL,
                source_path TEXT,
                page_start  INTEGER,
                page_end    INTEGER,
                chunk_index INTEGER,
                chunk_count INTEGER,
                created_at  REAL    DEFAULT (unixepoch('now'))
            );
            CREATE TABLE IF NOT EXISTS settings (
                key   TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE TABLE IF NOT EXISTS folders (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                path          TEXT NOT NULL UNIQUE,
                name          TEXT NOT NULL,
                auto_index    INTEGER DEFAULT 0,
                last_scan_at  REAL,
                created_at    REAL DEFAULT (unixepoch('now'))
            );
        """)
        existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(items)").fetchall()}
        migrations = {
            "embedding_size": "ALTER TABLE items ADD COLUMN embedding_size INTEGER",
            "source_path": "ALTER TABLE items ADD COLUMN source_path TEXT",
            "page_start": "ALTER TABLE items ADD COLUMN page_start INTEGER",
            "page_end": "ALTER TABLE items ADD COLUMN page_end INTEGER",
            "chunk_index": "ALTER TABLE items ADD COLUMN chunk_index INTEGER",
            "chunk_count": "ALTER TABLE items ADD COLUMN chunk_count INTEGER",
        }
        for col, sql in migrations.items():
            if col not in existing_cols:
                conn.execute(sql)

def get_setting(key, default=None):
    with get_db() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

def set_setting(key, value):
    with get_db() as conn:
        conn.execute("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)", (key, str(value)))

def embedding_to_blob(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()

def blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)

def upsert_item(path, filename, modality, mime_type, file_size, file_mtime, file_hash,
                source_path=None, page_start=None, page_end=None, chunk_index=None, chunk_count=None):
    with get_db() as conn:
        existing = conn.execute("SELECT id FROM items WHERE path=?", (path,)).fetchone()
        if existing:
            conn.execute("""UPDATE items SET filename=?,modality=?,mime_type=?,
                            file_size=?,file_mtime=?,file_hash=?,status='pending',
                            error_msg=NULL,source_path=?,page_start=?,page_end=?,
                            chunk_index=?,chunk_count=? WHERE path=?""",
                         (filename, modality, mime_type, file_size, file_mtime, file_hash,
                          source_path, page_start, page_end, chunk_index, chunk_count, path))
            return existing["id"]
        else:
            cur = conn.execute("""INSERT INTO items(path,filename,modality,mime_type,
                                  file_size,file_mtime,file_hash,status,source_path,
                                  page_start,page_end,chunk_index,chunk_count)
                                  VALUES(?,?,?,?,?,?,?,'pending',?,?,?,?,?)""",
                               (path, filename, modality, mime_type, file_size, file_mtime, file_hash,
                                source_path, page_start, page_end, chunk_index, chunk_count))
            return cur.lastrowid

def save_embedding(item_id, embedding_blob, thumb_path):
    with get_db() as conn:
        conn.execute("""UPDATE items SET embedding=?, embedding_size=?, thumb_path=?, status='indexed',
                        indexed_at=?, error_msg=NULL WHERE id=?""",
                     (embedding_blob, len(embedding_blob), thumb_path, time.time(), item_id))

def save_error(item_id, error_msg):
    with get_db() as conn:
        conn.execute("UPDATE items SET status='error', error_msg=? WHERE id=?",
                     (str(error_msg)[:500], item_id))

def get_all_indexed():
    with get_db() as conn:
        return conn.execute("""SELECT id, path, filename, modality, mime_type,
                               thumb_path, file_size, embedding_size, indexed_at,
                               status, error_msg, source_path, page_start, page_end,
                               chunk_index, chunk_count
                               FROM items ORDER BY indexed_at DESC NULLS LAST""").fetchall()

def get_indexed_embeddings():
    with get_db() as conn:
        rows = conn.execute("""SELECT id, path, filename, modality, mime_type,
                               thumb_path, file_size, embedding_size, indexed_at,
                               embedding, source_path, page_start, page_end
                               FROM items WHERE status='indexed' AND embedding IS NOT NULL""").fetchall()
    return rows

def get_index_signature(rows=None):
    rows = rows if rows is not None else get_indexed_embeddings()
    ids = sorted(int(r["id"]) for r in rows)
    latest = max((float(r["indexed_at"] or 0) for r in rows), default=0)
    dim = len(blob_to_embedding(rows[0]["embedding"])) if rows else EMBED_DIM
    return {"dim": dim, "count": len(ids), "ids": ids, "latest_indexed_at": latest}

def get_stats():
    with get_db() as conn:
        total   = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        indexed = conn.execute("SELECT COUNT(*) FROM items WHERE status='indexed'").fetchone()[0]
        pending = conn.execute("SELECT COUNT(*) FROM items WHERE status='pending'").fetchone()[0]
        errors  = conn.execute("SELECT COUNT(*) FROM items WHERE status='error'").fetchone()[0]
        by_mod  = conn.execute("""SELECT modality, COUNT(*) as cnt FROM items
                                  WHERE status='indexed' GROUP BY modality""").fetchall()
        db_size = DB_PATH.stat().st_size if DB_PATH.exists() else 0
        return {
            "total": total, "indexed": indexed, "pending": pending,
            "errors": errors, "db_size_kb": round(db_size / 1024, 1),
            "by_modality": {r["modality"]: r["cnt"] for r in by_mod}
        }

def delete_item(item_id):
    with get_db() as conn:
        row = conn.execute("SELECT path, thumb_path, source_path FROM items WHERE id=?", (item_id,)).fetchone()
        if row and row["thumb_path"]:
            tp = Path(row["thumb_path"])
            if tp.exists():
                tp.unlink(missing_ok=True)
        if row:
            conn.execute("DELETE FROM items WHERE source_path=? AND path<>?", (row["path"], row["path"]))
        conn.execute("DELETE FROM items WHERE id=?", (item_id,))

def add_folder_record(folder: str, auto_index=None):
    folder_path = str(Path(folder).resolve())
    with get_db() as conn:
        conn.execute("""INSERT OR IGNORE INTO folders(path,name,auto_index)
                        VALUES(?,?,?)""",
                     (folder_path, Path(folder_path).name or folder_path, int(bool(auto_index))))
        if auto_index is None:
            conn.execute("UPDATE folders SET name=? WHERE path=?",
                         (Path(folder_path).name or folder_path, folder_path))
        else:
            conn.execute("UPDATE folders SET name=?, auto_index=? WHERE path=?",
                         (Path(folder_path).name or folder_path, int(bool(auto_index)), folder_path))
        row = conn.execute("SELECT id FROM folders WHERE path=?", (folder_path,)).fetchone()
        return row["id"]

def get_folders():
    with get_db() as conn:
        return conn.execute("""SELECT id,path,name,auto_index,last_scan_at,created_at
                               FROM folders ORDER BY created_at DESC""").fetchall()

def is_path_under(path: str, folder: str) -> bool:
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except Exception:
        return False

def scan_folder_for_new_files(folder: str):
    folder_path = Path(folder).resolve()
    if not folder_path.is_dir():
        raise ValueError("Invalid folder")
    with get_db() as conn:
        existing_paths = {r["path"] for r in conn.execute("SELECT path FROM items").fetchall()}

    added, skipped = [], []
    total_found = 0
    for p in folder_path.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in ALL_SUPPORTED:
            continue
        total_found += 1
        resolved = str(p.resolve())
        if resolved in existing_paths:
            skipped.append(resolved)
            continue
        ext      = p.suffix.lower()
        modality = get_modality(ext)
        mime     = MIME_MAP.get(ext, "application/octet-stream")
        stat     = p.stat()
        fhash    = file_hash(resolved)
        item_id  = upsert_item(resolved, p.name, modality, mime,
                               stat.st_size, stat.st_mtime, fhash)
        added.append(item_id)
        existing_paths.add(resolved)

    with get_db() as conn:
        conn.execute("UPDATE folders SET last_scan_at=? WHERE path=?", (time.time(), str(folder_path)))
    return {"added": len(added), "skipped": len(skipped), "total_found": total_found, "ids": added}

def remove_indexed_files_under_folder(folder: str):
    with get_db() as conn:
        rows = conn.execute("SELECT id,path,source_path,thumb_path FROM items").fetchall()
        ids = [r["id"] for r in rows if is_path_under(r["source_path"] or r["path"], folder)]
    for item_id in ids:
        delete_item(item_id)
    return len(ids)

# ─────────────────────────────────────────────────────────────────────────────
# GEMINI CLIENT
# ─────────────────────────────────────────────────────────────────────────────
_genai_client = None

def get_client():
    global _genai_client
    if _genai_client is None:
        api_key = get_setting("api_key") or os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError("No Gemini API key configured")
        from google import genai
        _genai_client = genai.Client(api_key=api_key)
    return _genai_client

def reset_client():
    global _genai_client
    _genai_client = None

def embed_text(text: str) -> np.ndarray:
    from google.genai import types
    client = get_client()
    result = client.models.embed_content(model=MODEL_ID, contents=[text])
    return np.array(result.embeddings[0].values, dtype=np.float32)

def embed_bytes(data: bytes, mime_type: str) -> np.ndarray:
    from google.genai import types
    client = get_client()
    result = client.models.embed_content(
        model=MODEL_ID,
        contents=[types.Part.from_bytes(data=data, mime_type=mime_type)]
    )
    return np.array(result.embeddings[0].values, dtype=np.float32)

def cosine_similarity_matrix(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """query_vec: (D,), matrix: (N, D) → returns (N,) similarity scores"""
    q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    norms  = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
    normed = matrix / norms
    return normed @ q_norm

# ─────────────────────────────────────────────────────────────────────────────
# MEDIA UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def file_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def get_modality(ext: str) -> str:
    ext = ext.lower()
    if ext in SUPPORTED_IMAGE: return "image"
    if ext in SUPPORTED_AUDIO: return "audio"
    if ext in SUPPORTED_VIDEO: return "video"
    if ext in SUPPORTED_PDF:   return "pdf"
    return "unknown"

def make_thumbnail(path: str, modality: str) -> str | None:
    """Generate a thumbnail and return its path, or None."""
    stem = hashlib.md5(path.encode()).hexdigest()
    thumb_path = THUMB_DIR / f"{stem}.jpg"
    if thumb_path.exists():
        return str(thumb_path)
    try:
        if modality == "image":
            img = PILImage.open(path).convert("RGB")
            img.thumbnail(THUMB_SIZE, PILImage.LANCZOS)
            img.save(thumb_path, "JPEG", quality=82)
            return str(thumb_path)
        elif modality in ("video", "pdf"):
            # Try ffmpeg for video keyframe
            if modality == "video" and shutil.which("ffmpeg"):
                ret = subprocess.run([
                    "ffmpeg", "-y", "-i", path, "-ss", "00:00:01",
                    "-vframes", "1", "-vf", f"scale={THUMB_SIZE[0]}:-1",
                    str(thumb_path)
                ], capture_output=True, timeout=15)
                if ret.returncode == 0 and thumb_path.exists():
                    return str(thumb_path)
            # Fallback: coloured placeholder saved as JPEG
            return _make_placeholder_thumb(thumb_path, modality)
        else:
            return _make_placeholder_thumb(thumb_path, modality)
    except Exception:
        return None

def _make_placeholder_thumb(thumb_path: Path, modality: str) -> str:
    colors = {"audio": (30, 30, 60), "video": (20, 40, 30), "pdf": (40, 20, 20)}
    color  = colors.get(modality, (40, 40, 40))
    img    = PILImage.new("RGB", THUMB_SIZE, color)
    img.save(thumb_path, "JPEG")
    return str(thumb_path)

def trim_video(path: str) -> bytes:
    """Return up to VIDEO_MAX_SEC seconds of video as bytes (via ffmpeg or raw)."""
    if shutil.which("ffmpeg"):
        with tempfile.NamedTemporaryFile(suffix=Path(path).suffix, delete=False) as tmp:
            tmp_path = tmp.name
        try:
            ret = subprocess.run([
                "ffmpeg", "-y", "-i", path, "-t", str(VIDEO_MAX_SEC),
                "-c", "copy", tmp_path
            ], capture_output=True, timeout=60)
            if ret.returncode == 0:
                with open(tmp_path, "rb") as f:
                    return f.read()
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    # No ffmpeg — read raw (API will handle it or fail gracefully)
    with open(path, "rb") as f:
        return f.read()

def trim_audio(path: str) -> bytes:
    """Return up to AUDIO_MAX_SEC seconds of audio as bytes."""
    if shutil.which("ffmpeg"):
        ext = Path(path).suffix
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp_path = tmp.name
        try:
            ret = subprocess.run([
                "ffmpeg", "-y", "-i", path, "-t", str(AUDIO_MAX_SEC),
                "-c", "copy", tmp_path
            ], capture_output=True, timeout=30)
            if ret.returncode == 0:
                with open(tmp_path, "rb") as f:
                    return f.read()
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    with open(path, "rb") as f:
        return f.read()

IMAGE_MAX_BYTES  = 8 * 1024 * 1024   # 8 MB — stay under API limit
IMAGE_MAX_DIM    = 3072              # longest edge in pixels
PDF_MAX_BYTES    = 20 * 1024 * 1024  # 20 MB PDF hard-stop

def compress_image(path: str) -> tuple[bytes, str]:
    """
    Load image with Pillow, resize if too large, re-encode as JPEG.
    Returns (bytes, mime_type).  Always outputs image/jpeg.
    """
    img = PILImage.open(path).convert("RGB")
    # Resize if either dimension exceeds IMAGE_MAX_DIM
    w, h = img.size
    if max(w, h) > IMAGE_MAX_DIM:
        scale = IMAGE_MAX_DIM / max(w, h)
        img   = img.resize((int(w * scale), int(h * scale)), PILImage.LANCZOS)
    # Iteratively reduce quality until under size limit
    quality = 88
    while True:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        data = buf.getvalue()
        if len(data) <= IMAGE_MAX_BYTES or quality <= 40:
            break
        quality -= 10
    return data, "image/jpeg"

def split_pdf_for_embedding(path: str, pages_per_chunk: int = PDF_CHUNK_PAGES) -> list[dict]:
    """Return PDF byte chunks with 1-based inclusive page ranges."""
    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError as exc:
        raise ValueError("Full PDF embedding requires pypdf. Install it with: pip install pypdf") from exc

    reader = PdfReader(path)
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError("PDF has no pages")

    chunks = []
    for start in range(0, total_pages, pages_per_chunk):
        end = min(start + pages_per_chunk, total_pages)
        writer = PdfWriter()
        for page in reader.pages[start:end]:
            writer.add_page(page)
        buf = io.BytesIO()
        writer.write(buf)
        chunks.append({
            "page_start": start + 1,
            "page_end": end,
            "data": buf.getvalue(),
            "total_pages": total_pages,
        })
    return chunks

def pdf_pages_for_embedding(path: str, page_start: int, page_end: int) -> bytes:
    chunks = split_pdf_for_embedding(path, pages_per_chunk=max(1, page_end - page_start + 1))
    for chunk in chunks:
        if chunk["page_start"] == page_start and chunk["page_end"] == page_end:
            return chunk["data"]
    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError as exc:
        raise ValueError("PDF page embedding requires pypdf. Install it with: pip install pypdf") from exc
    reader = PdfReader(path)
    writer = PdfWriter()
    for page_num in range(page_start - 1, min(page_end, len(reader.pages))):
        writer.add_page(reader.pages[page_num])
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()

def read_file_for_embedding(path: str, modality: str) -> tuple[bytes, str]:
    """Return (bytes, mime_type) ready for embedding, with size guards."""
    ext      = Path(path).suffix.lower()
    mime     = MIME_MAP.get(ext, "application/octet-stream")
    if modality == "video":
        data = trim_video(path)
    elif modality == "audio":
        data = trim_audio(path)
    elif modality == "image":
        # Auto-compress/resize large images — avoids API payload rejections
        raw_size = Path(path).stat().st_size
        if raw_size > IMAGE_MAX_BYTES:
            data, mime = compress_image(path)
        else:
            with open(path, "rb") as f:
                data = f.read()
    elif modality == "pdf":
        raw_size = Path(path).stat().st_size
        if raw_size > PDF_MAX_BYTES:
            raise ValueError(
                f"PDF is {raw_size//1024//1024} MB — the Gemini embedding API "
                f"processes up to ~6 pages. For large PDFs, consider splitting "
                f"into per-page files before indexing."
            )
        with open(path, "rb") as f:
            data = f.read()
    else:
        with open(path, "rb") as f:
            data = f.read()
    return data, mime

# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND EMBED WORKER
# ─────────────────────────────────────────────────────────────────────────────
_embed_lock   = threading.Lock()
_embed_status = {"running": False, "total": 0, "done": 0, "errors": 0, "current": ""}

def _embed_worker(item_ids, full_pdf=False):
    global _embed_status
    _embed_status.update(running=True, total=len(item_ids), done=0, errors=0, current="")
    with get_db() as conn:
        rows = conn.execute(
            f"""SELECT id,path,filename,modality,mime_type,source_path,page_start,page_end
                FROM items WHERE id IN ({','.join('?'*len(item_ids))})""",
            item_ids
        ).fetchall()

    for row in rows:
        item_id, path, filename, modality, mime_type = (
            row["id"], row["path"], row["filename"], row["modality"], row["mime_type"])
        _embed_status["current"] = filename
        try:
            actual_path = row["source_path"] or path
            if not Path(actual_path).exists():
                save_error(item_id, "File not found")
                _embed_status["errors"] += 1
                continue
            if full_pdf and modality == "pdf" and not row["page_start"]:
                chunks = split_pdf_for_embedding(actual_path)
                _embed_status["total"] += max(0, len(chunks) - 1)
                with get_db() as conn:
                    conn.execute("DELETE FROM items WHERE source_path=? AND path<>?", (actual_path, actual_path))
                for chunk_idx, chunk in enumerate(chunks, start=1):
                    start = chunk["page_start"]
                    end = chunk["page_end"]
                    chunk_path = actual_path if chunk_idx == 1 else f"{actual_path}#pages={start}-{end}"
                    chunk_name = f"{Path(actual_path).name} (pp. {start}-{end})"
                    stat = Path(actual_path).stat()
                    fhash = file_hash(actual_path)
                    chunk_item_id = upsert_item(
                        chunk_path, chunk_name, "pdf", "application/pdf",
                        stat.st_size, stat.st_mtime, fhash,
                        source_path=actual_path, page_start=start, page_end=end,
                        chunk_index=chunk_idx, chunk_count=len(chunks)
                    )
                    _embed_status["current"] = chunk_name
                    vec = embed_bytes(chunk["data"], "application/pdf")
                    blob = embedding_to_blob(vec)
                    thumb = make_thumbnail(actual_path, "pdf")
                    save_embedding(chunk_item_id, blob, thumb)
                    if chunk_idx < len(chunks):
                        _embed_status["done"] += 1
                continue
            if modality == "pdf" and row["page_start"]:
                data = pdf_pages_for_embedding(actual_path, row["page_start"], row["page_end"])
                mime = "application/pdf"
            else:
                data, mime = read_file_for_embedding(actual_path, modality)
            vec        = embed_bytes(data, mime)
            blob       = embedding_to_blob(vec)
            thumb      = make_thumbnail(actual_path, modality)
            save_embedding(item_id, blob, thumb)
        except Exception as e:
            save_error(item_id, str(e))
            _embed_status["errors"] += 1
        finally:
            _embed_status["done"] += 1

    _embed_status.update(running=False, current="Done")

def start_embed_job(item_ids, full_pdf=False):
    if _embed_status["running"]:
        return False
    t = threading.Thread(target=_embed_worker, args=(item_ids, full_pdf), daemon=True)
    t.start()
    return True

def _auto_folder_worker():
    while True:
        time.sleep(AUTO_SCAN_INTERVAL_SEC)
        try:
            if _embed_status["running"]:
                continue
            if not (get_setting("api_key") or os.environ.get("GEMINI_API_KEY")):
                continue
            for folder in get_folders():
                if not folder["auto_index"] or not Path(folder["path"]).is_dir():
                    continue
                result = scan_folder_for_new_files(folder["path"])
                if result["ids"]:
                    start_embed_job(result["ids"], full_pdf=True)
                    break
        except Exception:
            pass

# ─────────────────────────────────────────────────────────────────────────────
# SEARCH
# ─────────────────────────────────────────────────────────────────────────────
def _row_to_search_result(row, score: float) -> dict:
    return {
        "id":         row["id"],
        "path":       row["path"],
        "source_path": row["source_path"] or row["path"],
        "filename":   row["filename"],
        "modality":   row["modality"],
        "mime_type":  row["mime_type"],
        "thumb_path": row["thumb_path"],
        "file_size":  row["file_size"],
        "embedding_size": row["embedding_size"],
        "indexed_at": row["indexed_at"],
        "page_start": row["page_start"],
        "page_end":   row["page_end"],
        "score":      round(float(score), 4),
    }

def _compatible_embedding_rows(rows, dim: int):
    return [r for r in rows if len(blob_to_embedding(r["embedding"])) == dim]

def _hnsw_meta_matches(rows) -> bool:
    if not HNSW_INDEX_PATH.exists() or not HNSW_META_PATH.exists():
        return False
    try:
        with open(HNSW_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return meta.get("signature") == get_index_signature(rows)
    except Exception:
        return False

def _build_hnsw_index(rows):
    try:
        import hnswlib
    except ImportError as exc:
        raise ValueError(HNSW_INSTALL_HELP) from exc

    vectors = np.stack([blob_to_embedding(r["embedding"]) for r in rows]).astype(np.float32)
    labels = np.array([int(r["id"]) for r in rows], dtype=np.int64)
    index = hnswlib.Index(space="cosine", dim=vectors.shape[1])
    index.init_index(max_elements=len(rows), ef_construction=120, M=16)
    index.add_items(vectors, labels)
    index.set_ef(80)
    index.save_index(str(HNSW_INDEX_PATH))
    with open(HNSW_META_PATH, "w", encoding="utf-8") as f:
        json.dump({"signature": get_index_signature(rows), "space": "cosine"}, f)
    return index

def _load_or_build_hnsw_index(rows):
    try:
        import hnswlib
    except ImportError as exc:
        raise ValueError(HNSW_INSTALL_HELP) from exc

    if not _hnsw_meta_matches(rows):
        return _build_hnsw_index(rows)
    dim = len(blob_to_embedding(rows[0]["embedding"]))
    index = hnswlib.Index(space="cosine", dim=dim)
    index.load_index(str(HNSW_INDEX_PATH), max_elements=len(rows))
    index.set_ef(80)
    return index

def search_similar_exact(query_vec: np.ndarray, rows, top_k=12, threshold=0.0,
                         modality_filter=None) -> list[dict]:
    filtered = [r for r in rows if (not modality_filter or r["modality"] in modality_filter)]
    if not filtered:
        return []

    matrix = np.stack([blob_to_embedding(r["embedding"]) for r in filtered])
    scores = cosine_similarity_matrix(query_vec, matrix)
    indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in indices:
        score = float(scores[idx])
        if score < threshold:
            break
        results.append(_row_to_search_result(filtered[idx], score))
    return results

def search_similar_hnsw(query_vec: np.ndarray, rows, top_k=12, threshold=0.0,
                        modality_filter=None) -> list[dict]:
    if not rows:
        return []
    index = _load_or_build_hnsw_index(rows)
    rows_by_id = {int(r["id"]): r for r in rows}
    candidate_k = min(len(rows), max(top_k * 10, 50))
    labels, distances = index.knn_query(query_vec.astype(np.float32).reshape(1, -1), k=candidate_k)

    results = []
    for label, distance in zip(labels[0], distances[0]):
        row = rows_by_id.get(int(label))
        if not row or (modality_filter and row["modality"] not in modality_filter):
            continue
        score = 1.0 - float(distance)
        if score < threshold:
            continue
        results.append(_row_to_search_result(row, score))
        if len(results) >= top_k:
            break
    return results

def search_similar(query_vec: np.ndarray, top_k=12, threshold=0.0,
                   modality_filter=None, mode="exact") -> list[dict]:
    rows = get_indexed_embeddings()
    if not rows:
        return []

    rows = _compatible_embedding_rows(rows, len(query_vec))
    if not rows:
        return []
    if mode == "hnsw":
        return search_similar_hnsw(query_vec, rows, top_k, threshold, modality_filter)
    return search_similar_exact(query_vec, rows, top_k, threshold, modality_filter)

# ─────────────────────────────────────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB uploads

init_db()
threading.Thread(target=_auto_folder_worker, daemon=True).start()

@app.route("/")
def index():
    return HTML_PAGE

@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "POST":
        data = request.json
        if "api_key" in data:
            set_setting("api_key", data["api_key"])
            reset_client()
        return jsonify({"ok": True})
    return jsonify({
        "api_key_set": bool(get_setting("api_key") or os.environ.get("GEMINI_API_KEY")),
        "model": MODEL_ID,
    })

@app.route("/api/test_key", methods=["POST"])
def api_test_key():
    try:
        reset_client()
        vec = embed_text("hello world")
        return jsonify({"ok": True, "dim": len(vec)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400

@app.route("/api/add_files", methods=["POST"])
def api_add_files():
    """Register file paths for embedding (paths provided as JSON list)."""
    paths = request.json.get("paths", [])
    added, skipped = [], []
    for p in paths:
        p = str(Path(p).resolve())
        ext = Path(p).suffix.lower()
        if ext not in ALL_SUPPORTED:
            skipped.append(p)
            continue
        if not Path(p).exists():
            skipped.append(p)
            continue
        modality = get_modality(ext)
        mime     = MIME_MAP.get(ext, "application/octet-stream")
        stat     = Path(p).stat()
        fhash    = file_hash(p)
        item_id  = upsert_item(p, Path(p).name, modality, mime,
                               stat.st_size, stat.st_mtime, fhash)
        added.append(item_id)
    return jsonify({"added": len(added), "skipped": len(skipped), "ids": added})

@app.route("/api/add_folder", methods=["POST"])
def api_add_folder():
    folder = request.json.get("folder", "")
    if not folder or not Path(folder).is_dir():
        return jsonify({"error": "Invalid folder"}), 400
    auto_index = bool(request.json.get("auto_index")) if "auto_index" in request.json else None
    folder_id = add_folder_record(folder, auto_index=auto_index)
    result = scan_folder_for_new_files(folder)
    return jsonify({"folder_id": folder_id, **result})

@app.route("/api/browse_folder", methods=["POST"])
def api_browse_folder():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        folder = filedialog.askdirectory(title="Choose a folder to index")
        root.destroy()
        return jsonify({"folder": folder})
    except Exception as e:
        return jsonify({"error": f"Folder picker failed: {e}"}), 500

@app.route("/api/folders")
def api_folders():
    rows = get_folders()
    with get_db() as conn:
        items = conn.execute("SELECT path,source_path,status FROM items").fetchall()
    result = []
    for row in rows:
        folder_items = [r for r in items if is_path_under(r["source_path"] or r["path"], row["path"])]
        result.append({
            "id": row["id"],
            "path": row["path"],
            "name": row["name"],
            "auto_index": bool(row["auto_index"]),
            "last_scan_at": row["last_scan_at"],
            "created_at": row["created_at"],
            "item_count": len(folder_items),
            "indexed_count": sum(1 for r in folder_items if r["status"] == "indexed"),
            "exists": Path(row["path"]).is_dir(),
        })
    return jsonify(result)

@app.route("/api/folders/<int:folder_id>/scan_new", methods=["POST"])
def api_folder_scan_new(folder_id):
    with get_db() as conn:
        row = conn.execute("SELECT path FROM folders WHERE id=?", (folder_id,)).fetchone()
    if not row:
        return jsonify({"error": "Folder not found"}), 404
    result = scan_folder_for_new_files(row["path"])
    full_pdf = bool((request.json or {}).get("full_pdf", True))
    queued = False
    if result["ids"]:
        queued = start_embed_job(result["ids"], full_pdf=full_pdf)
    return jsonify({**result, "queued": queued})

@app.route("/api/folders/<int:folder_id>/auto_index", methods=["POST"])
def api_folder_auto_index(folder_id):
    enabled = bool((request.json or {}).get("enabled"))
    with get_db() as conn:
        conn.execute("UPDATE folders SET auto_index=? WHERE id=?", (int(enabled), folder_id))
    return jsonify({"ok": True, "auto_index": enabled})

@app.route("/api/folders/<int:folder_id>", methods=["DELETE"])
def api_folder_delete(folder_id):
    remove_indexed = request.args.get("remove_indexed") == "1"
    with get_db() as conn:
        row = conn.execute("SELECT path FROM folders WHERE id=?", (folder_id,)).fetchone()
    if not row:
        return jsonify({"error": "Folder not found"}), 404
    removed_items = remove_indexed_files_under_folder(row["path"]) if remove_indexed else 0
    with get_db() as conn:
        conn.execute("DELETE FROM folders WHERE id=?", (folder_id,))
    return jsonify({"ok": True, "removed_items": removed_items})

@app.route("/api/upload_files", methods=["POST"])
def api_upload_files():
    """Accept browser file uploads, save to temp, register for embedding."""
    files   = request.files.getlist("files")
    added   = []
    skipped = []
    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in ALL_SUPPORTED:
            skipped.append(f.filename)
            continue
        dest_dir = APP_DIR / "uploads"
        dest_dir.mkdir(exist_ok=True)
        dest = dest_dir / f.filename
        # Avoid collisions
        if dest.exists():
            stem = Path(f.filename).stem
            dest = dest_dir / f"{stem}_{int(time.time())}{ext}"
        f.save(str(dest))
        modality = get_modality(ext)
        mime     = MIME_MAP.get(ext, "application/octet-stream")
        stat     = dest.stat()
        fhash    = file_hash(str(dest))
        item_id  = upsert_item(str(dest), dest.name, modality, mime,
                               stat.st_size, stat.st_mtime, fhash)
        added.append(item_id)
    return jsonify({"added": len(added), "skipped": len(skipped), "ids": added})

@app.route("/api/embed", methods=["POST"])
def api_embed():
    data     = request.json or {}
    ids_req  = data.get("ids")  # None = embed all pending
    full_pdf = bool(data.get("full_pdf"))
    if ids_req:
        item_ids = list(map(int, ids_req))
    else:
        with get_db() as conn:
            rows = conn.execute("SELECT id FROM items WHERE status='pending'").fetchall()
            item_ids = [r["id"] for r in rows]
    if not item_ids:
        return jsonify({"ok": False, "error": "Nothing to embed"})
    ok = start_embed_job(item_ids, full_pdf=full_pdf)
    return jsonify({"ok": ok, "queued": len(item_ids)})

@app.route("/api/embed_status")
def api_embed_status():
    return jsonify(_embed_status)

@app.route("/api/reindex", methods=["POST"])
def api_reindex():
    """Mark all items as pending so they get re-embedded."""
    with get_db() as conn:
        conn.execute("UPDATE items SET status='pending', embedding=NULL")
    return jsonify({"ok": True})

@app.route("/api/items")
def api_items():
    rows   = get_all_indexed()
    result = []
    for r in rows:
        source_path = r["source_path"] or r["path"]
        file_exists = Path(source_path).exists()
        result.append({
            "id":         r["id"],
            "filename":   r["filename"],
            "modality":   r["modality"],
            "mime_type":  r["mime_type"],
            "file_size":  r["file_size"],
            "embedding_size": r["embedding_size"] or 0,
            "indexed_at": r["indexed_at"],
            "status":     r["status"],
            "error_msg":  r["error_msg"],
            "stale":      not file_exists,
            "has_thumb":  bool(r["thumb_path"] and Path(r["thumb_path"]).exists()),
            "source_path": source_path,
            "page_start": r["page_start"],
            "page_end": r["page_end"],
            "chunk_index": r["chunk_index"],
            "chunk_count": r["chunk_count"],
        })
    return jsonify(result)

@app.route("/api/stats")
def api_stats():
    return jsonify(get_stats())

@app.route("/api/delete/<int:item_id>", methods=["DELETE"])
def api_delete(item_id):
    delete_item(item_id)
    return jsonify({"ok": True})

@app.route("/api/clear_all", methods=["POST"])
def api_clear_all():
    with get_db() as conn:
        conn.execute("DELETE FROM items")
    for f in THUMB_DIR.glob("*.jpg"):
        f.unlink(missing_ok=True)
    return jsonify({"ok": True})

@app.route("/thumb/<int:item_id>")
def serve_thumb(item_id):
    with get_db() as conn:
        row = conn.execute("SELECT thumb_path FROM items WHERE id=?", (item_id,)).fetchone()
    if row and row["thumb_path"] and Path(row["thumb_path"]).exists():
        return send_file(row["thumb_path"], mimetype="image/jpeg")
    abort(404)

@app.route("/file/<int:item_id>")
def serve_file(item_id):
    with get_db() as conn:
        row = conn.execute("SELECT path, source_path, mime_type FROM items WHERE id=?", (item_id,)).fetchone()
    if not row:
        abort(404)
    source_path = row["source_path"] or row["path"]
    if not Path(source_path).exists():
        abort(404)
    return send_file(source_path, mimetype=row["mime_type"])

@app.route("/api/search", methods=["POST"])
def api_search():
    data      = request.form if request.form else request.json or {}
    top_k     = int((data.get("top_k") or 12))
    threshold = float((data.get("threshold") or 0.0))
    search_mode = (data.get("search_mode") or "exact").lower()
    if search_mode not in {"exact", "hnsw"}:
        search_mode = "exact"
    modalities = data.get("modalities") or None
    if isinstance(modalities, str):
        modalities = [m.strip() for m in modalities.split(",") if m.strip()] or None

    query_type = data.get("query_type", "text")
    query_vec  = None

    try:
        if query_type == "text":
            text = data.get("text", "").strip()
            if not text:
                return jsonify({"error": "Empty query"}), 400
            query_vec = embed_text(text)

        elif query_type == "file":
            # File uploaded as form data
            qfile = request.files.get("query_file")
            if not qfile:
                return jsonify({"error": "No file"}), 400
            ext      = Path(qfile.filename).suffix.lower()
            modality = get_modality(ext)
            mime     = MIME_MAP.get(ext, "application/octet-stream")
            raw      = qfile.read()
            if modality == "video":
                # Trim if needed via temp file
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                    tmp.write(raw); tmp_path = tmp.name
                try:
                    raw = trim_video(tmp_path)
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            query_vec = embed_bytes(raw, mime)

        else:
            return jsonify({"error": "Unknown query_type"}), 400

        results = search_similar(query_vec, top_k=top_k,
                                 threshold=threshold, modality_filter=modalities,
                                 mode=search_mode)
        # Add stale flag
        for r in results:
            r["stale"] = not Path(r["source_path"] or r["path"]).exists()
        return jsonify({"results": results, "count": len(results), "mode": search_mode})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDED HTML / CSS / JS  (single-page app)
# ─────────────────────────────────────────────────────────────────────────────
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gemini Multimodal Search</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,700;1,300&display=swap" rel="stylesheet">
<style>
/* ══════════════════════════════════════════════════════════
   DESIGN SYSTEM  —  carbon grey / professional tool aesthetic
   Palette: neutral graphite surfaces, slate accents, amber warning
   ══════════════════════════════════════════════════════════ */
:root {
  --bg0:    #101214;
  --bg1:    #171a1d;
  --bg2:    #202428;
  --bg3:    #2a2f34;
  --border: #343a40;
  --border2:#4b535b;
  --text0:  #f0f2f4;
  --text1:  #b8bec5;
  --text2:  #7f8790;
  --accent: #d7dde3;
  --accent2:#aeb6bf;
  --focus-ring: rgba(215,221,227,.14);
  --amber:  #d8a24a;
  --red:    #dc6b6b;
  --blue:   #8fa3b8;
  --purple: #a79ab8;
  --mono:   'Space Mono', monospace;
  --body:   'DM Sans', sans-serif;
  --radius: 10px;
  --radius2: 6px;
  --shadow: 0 10px 28px rgba(0,0,0,.34);
  --shadow-sm: 0 3px 10px rgba(0,0,0,.28);
  --transition: .18s cubic-bezier(.4,0,.2,1);
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html { font-size: 14px; scroll-behavior: smooth; }
body {
  font-family: var(--body);
  background: var(--bg0);
  color: var(--text0);
  min-height: 100vh;
  display: flex;
  flex-direction: column;
  overflow-x: hidden;
}

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg1); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }

/* ── TOP BAR ── */
.topbar {
  display: flex; align-items: center; gap: 14px;
  padding: 0 24px;
  height: 56px;
  background: var(--bg1);
  border-bottom: 1px solid var(--border);
  position: sticky; top: 0; z-index: 100;
}
.topbar-logo {
  display: flex; align-items: center; gap: 10px;
  font-family: var(--mono); font-size: 13px; font-weight: 700;
  color: var(--accent);
  letter-spacing: .04em;
}
.topbar-logo svg { flex-shrink: 0; }
.topbar-model {
  font-family: var(--mono); font-size: 10px;
  color: var(--text2); padding: 3px 8px;
  border: 1px solid var(--border); border-radius: 20px;
}
.topbar-spacer { flex: 1; }
.pill-badge {
  font-family: var(--mono); font-size: 10px;
  padding: 3px 10px; border-radius: 20px;
  border: 1px solid;
}
.pill-badge.green { color: var(--accent); border-color: var(--accent2); background: rgba(215,221,227,.08); }
.pill-badge.red   { color: var(--red);    border-color: #7f2a2a;        background: rgba(255,90,90,.08); }
.pill-badge.amber { color: var(--amber);  border-color: #7a5010;        background: rgba(245,166,35,.08); }

/* ── NAV TABS ── */
.nav-tabs {
  display: flex; gap: 2px;
  padding: 12px 24px 0;
  border-bottom: 1px solid var(--border);
  background: var(--bg1);
}
.nav-tab {
  font-family: var(--mono); font-size: 11px; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase;
  padding: 8px 18px;
  border-radius: var(--radius2) var(--radius2) 0 0;
  border: 1px solid transparent;
  cursor: pointer; transition: var(--transition);
  color: var(--text2);
  background: transparent;
  user-select: none;
}
.nav-tab:hover { color: var(--text1); background: var(--bg2); }
.nav-tab.active {
  color: var(--accent);
  background: var(--bg0);
  border-color: var(--border) var(--border) var(--bg0);
}

/* ── LAYOUT ── */
.main { display: flex; flex: 1; min-height: 0; }
.sidebar {
  width: 240px; flex-shrink: 0;
  background: var(--bg1);
  border-right: 1px solid var(--border);
  display: flex; flex-direction: column;
  padding: 16px 0; gap: 0;
  overflow-y: auto;
}
.content {
  flex: 1; overflow-y: auto;
  padding: 24px;
  min-height: 0;
}

/* ── SIDEBAR ── */
.sidebar-section { padding: 0 16px 16px; }
.sidebar-section + .sidebar-section { border-top: 1px solid var(--border); padding-top: 16px; }
.sidebar-title {
  font-family: var(--mono); font-size: 9px; font-weight: 700;
  letter-spacing: .12em; text-transform: uppercase;
  color: var(--text2); margin-bottom: 10px;
}
.stat-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: 5px 0;
  font-size: 12px; color: var(--text1);
  border-bottom: 1px solid var(--border);
}
.stat-row:last-child { border-bottom: none; }
.stat-val {
  font-family: var(--mono); font-size: 12px; font-weight: 700;
  color: var(--text0);
}
.stat-val.accent { color: var(--accent); }
.stat-val.amber  { color: var(--amber); }
.stat-val.red    { color: var(--red); }

.sidebar-key-input {
  width: 100%; background: var(--bg2);
  border: 1px solid var(--border); border-radius: var(--radius2);
  color: var(--text0); font-family: var(--mono); font-size: 11px;
  padding: 7px 10px; outline: none;
  transition: var(--transition);
}
.sidebar-key-input:focus { border-color: var(--accent); box-shadow: 0 0 0 2px var(--focus-ring); }

/* ── PANELS ── */
.panel {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
  margin-bottom: 18px;
}
.panel-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 14px 18px;
  border-bottom: 1px solid var(--border);
  background: var(--bg2);
}
.panel-title {
  font-family: var(--mono); font-size: 11px; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase;
  color: var(--text1);
  display: flex; align-items: center; gap: 8px;
}
.panel-body { padding: 18px; }

/* ── DROP ZONE ── */
.drop-zone {
  border: 2px dashed var(--border2);
  border-radius: var(--radius);
  padding: 40px 24px;
  text-align: center;
  cursor: pointer;
  transition: var(--transition);
  position: relative;
  overflow: hidden;
}
.drop-zone:hover, .drop-zone.dragover {
  border-color: var(--accent);
  background: var(--focus-ring);
}
.drop-zone-icon { font-size: 36px; margin-bottom: 12px; color: var(--text1); }
.drop-zone-title {
  font-size: 14px; font-weight: 500; color: var(--text0);
  margin-bottom: 6px;
}
.drop-zone-sub { font-size: 12px; color: var(--text2); line-height: 1.6; }
.drop-zone input[type=file] {
  position: absolute; inset: 0; opacity: 0; cursor: pointer;
}

/* ── FOLDER INPUT ── */
.folder-row {
  display: flex; gap: 8px; align-items: center;
  margin-top: 12px;
}
.folder-input {
  flex: 1;
  background: var(--bg2); border: 1px solid var(--border);
  border-radius: var(--radius2);
  color: var(--text0); font-family: var(--mono); font-size: 12px;
  padding: 9px 12px; outline: none;
  transition: var(--transition);
}
.folder-input:focus { border-color: var(--accent); box-shadow: 0 0 0 2px var(--focus-ring); }
.folder-input::placeholder { color: var(--text2); }

/* ── BUTTONS ── */
.btn {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 9px 18px;
  font-family: var(--mono); font-size: 11px; font-weight: 700;
  letter-spacing: .05em;
  border-radius: var(--radius2);
  border: 1px solid;
  cursor: pointer; transition: var(--transition);
  white-space: nowrap;
  user-select: none;
}
.btn-primary {
  background: var(--accent); color: #14171a;
  border-color: var(--accent);
  box-shadow: var(--shadow-sm);
}
.btn-primary:hover:not(:disabled) {
  background: #f3f5f7;
  border-color: #f3f5f7;
}
.btn-secondary {
  background: transparent; color: var(--text1);
  border-color: var(--border2);
}
.btn-secondary:hover:not(:disabled) { background: var(--bg3); color: var(--text0); }
.btn-danger {
  background: transparent; color: var(--red);
  border-color: #7f2a2a;
}
.btn-danger:hover:not(:disabled) { background: rgba(255,90,90,.08); }
.btn-amber {
  background: transparent; color: var(--amber);
  border-color: #7a5010;
}
.btn-amber:hover:not(:disabled) { background: rgba(245,166,35,.08); }
.btn:disabled { opacity: .4; cursor: not-allowed; }
.btn-sm { padding: 5px 12px; font-size: 10px; }
.btn-icon { padding: 7px; }

/* ── PROGRESS BAR ── */
.progress-wrap {
  background: var(--bg2); border-radius: 20px; height: 8px;
  overflow: hidden; position: relative;
}
.progress-bar {
  height: 100%; border-radius: 20px;
  background: var(--accent2);
  transition: width .3s ease;
  position: relative;
}
.progress-bar::after { content: none; }
.progress-label {
  font-family: var(--mono); font-size: 11px; color: var(--text1);
  margin-top: 6px; display: flex; justify-content: space-between;
}

/* ── FILE LIST / GRID ── */
.file-queue {
  display: flex; flex-direction: column; gap: 6px;
  max-height: 240px; overflow-y: auto;
  margin-top: 12px;
}
.file-queue-item {
  display: flex; align-items: center; gap: 10px;
  padding: 8px 12px;
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: var(--radius2);
  font-size: 12px;
}
.file-queue-item .fmod-badge {
  font-family: var(--mono); font-size: 9px;
  padding: 2px 7px; border-radius: 10px;
  flex-shrink: 0;
}
.mod-image { background: rgba(143,163,184,.12); color: var(--blue); border: 1px solid rgba(143,163,184,.28); }
.mod-audio { background: rgba(167,154,184,.12); color: var(--purple); border: 1px solid rgba(167,154,184,.28); }
.mod-video { background: rgba(216,162,74,.12); color: var(--amber); border: 1px solid rgba(216,162,74,.28); }
.mod-pdf   { background: rgba(220,107,107,.12); color: var(--red); border: 1px solid rgba(220,107,107,.28); }

.file-queue-name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text1); }
.file-queue-size { font-family: var(--mono); font-size: 10px; color: var(--text2); flex-shrink: 0; }
.file-queue-rm {
  background: none; border: none; color: var(--text2);
  cursor: pointer; font-size: 14px; line-height: 1;
  padding: 0 2px; transition: var(--transition);
}
.file-queue-rm:hover { color: var(--red); }

/* ── INDEX GRID ── */
.index-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
  gap: 12px;
}
.index-card {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
  transition: var(--transition);
  position: relative;
}
.index-card:hover { border-color: var(--border2); transform: translateY(-2px); box-shadow: var(--shadow); }
.index-card.stale { border-color: #7a5010; }
.index-card.error { border-color: #7f2a2a; }
.index-thumb {
  width: 100%; aspect-ratio: 4/3;
  object-fit: cover;
  background: var(--bg3);
  display: flex; align-items: center; justify-content: center;
  font-size: 28px;
  color: var(--text2);
  overflow: hidden;
}
.index-thumb img { width: 100%; height: 100%; object-fit: cover; }
.index-info { padding: 8px 10px; }
.index-filename {
  font-size: 11px; color: var(--text0); font-weight: 500;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  margin-bottom: 4px;
}
.index-meta {
  display: flex; align-items: center; justify-content: space-between;
  gap: 4px;
}
.index-card .card-del {
  position: absolute; top: 6px; right: 6px;
  background: rgba(0,0,0,.6); border: none; border-radius: 50%;
  color: var(--text2); cursor: pointer; width: 22px; height: 22px;
  display: flex; align-items: center; justify-content: center;
  font-size: 12px; opacity: 0; transition: var(--transition);
}
.index-card:hover .card-del { opacity: 1; }
.index-card .card-del:hover { color: var(--red); background: rgba(0,0,0,.85); }
.status-dot {
  width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0;
}
.status-dot.indexed { background: var(--accent); }
.status-dot.pending { background: var(--amber); }
.status-dot.error   { background: var(--red); }

/* ── SEARCH ── */
.search-query-area {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px;
  margin-bottom: 16px;
}
.query-tabs {
  display: flex; gap: 4px; margin-bottom: 14px;
}
.query-tab {
  font-family: var(--mono); font-size: 10px; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase;
  padding: 6px 14px; border-radius: 20px;
  border: 1px solid var(--border);
  cursor: pointer; transition: var(--transition);
  color: var(--text2); background: transparent;
}
.query-tab:hover { color: var(--text1); }
.query-tab.active {
  background: var(--accent); color: #14171a;
  border-color: var(--accent);
}
.query-text-input {
  width: 100%;
  background: var(--bg1); border: 1px solid var(--border);
  border-radius: var(--radius2);
  color: var(--text0); font-family: var(--body); font-size: 14px;
  padding: 12px 16px; outline: none;
  transition: var(--transition);
  resize: none;
}
.query-text-input:focus { border-color: var(--accent); box-shadow: 0 0 0 2px var(--focus-ring); }
.query-text-input::placeholder { color: var(--text2); }

.search-controls {
  display: flex; gap: 10px; align-items: flex-end;
  flex-wrap: wrap; margin-top: 12px;
}
.ctrl-group { display: flex; flex-direction: column; gap: 5px; }
.ctrl-label {
  font-family: var(--mono); font-size: 9px; font-weight: 700;
  letter-spacing: .1em; text-transform: uppercase; color: var(--text2);
}
.ctrl-select {
  background: var(--bg1); border: 1px solid var(--border);
  border-radius: var(--radius2);
  color: var(--text0); font-family: var(--mono); font-size: 11px;
  padding: 7px 10px; outline: none; cursor: pointer;
  transition: var(--transition);
}
.ctrl-select:focus { border-color: var(--accent); }
.range-with-val { display: flex; align-items: center; gap: 8px; }
.ctrl-range {
  -webkit-appearance: none;
  width: 120px; height: 4px;
  background: var(--bg3); border-radius: 2px; outline: none;
  cursor: pointer;
}
.ctrl-range::-webkit-slider-thumb {
  -webkit-appearance: none;
  width: 14px; height: 14px; border-radius: 50%;
  background: var(--accent);
  cursor: pointer;
  border: 1px solid var(--bg0);
}
.range-val {
  font-family: var(--mono); font-size: 11px; color: var(--accent);
  min-width: 32px;
}

.modal-filter-row { display: flex; gap: 6px; flex-wrap: wrap; }
.modal-chip {
  font-family: var(--mono); font-size: 10px;
  padding: 4px 12px; border-radius: 20px;
  border: 1px solid var(--border);
  cursor: pointer; transition: var(--transition);
  color: var(--text2); background: transparent;
  user-select: none;
}
.modal-chip:hover { border-color: var(--border2); color: var(--text1); }
.modal-chip.active-image { background: rgba(143,163,184,.12); color: var(--blue); border-color: rgba(143,163,184,.42); }
.modal-chip.active-audio { background: rgba(167,154,184,.12); color: var(--purple); border-color: rgba(167,154,184,.42); }
.modal-chip.active-video { background: rgba(216,162,74,.12); color: var(--amber); border-color: rgba(216,162,74,.42); }
.modal-chip.active-pdf   { background: rgba(220,107,107,.12); color: var(--red); border-color: rgba(220,107,107,.42); }

/* ── RESULTS ── */
.results-header {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 14px;
}
.results-count {
  font-family: var(--mono); font-size: 11px; color: var(--text2);
}
.results-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 14px;
}
.result-card {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
  cursor: pointer;
  transition: var(--transition);
  animation: fadeInUp .25s ease both;
  position: relative;
}
.result-card:hover {
  border-color: var(--border2);
  transform: translateY(-3px);
  box-shadow: var(--shadow);
}
@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(16px); }
  to   { opacity: 1; transform: translateY(0); }
}
.result-thumb {
  width: 100%; aspect-ratio: 4/3;
  background: var(--bg3);
  display: flex; align-items: center; justify-content: center;
  font-size: 36px; overflow: hidden;
  position: relative;
}
.result-thumb img { width: 100%; height: 100%; object-fit: cover; }
.result-score-badge {
  position: absolute; bottom: 6px; right: 6px;
  background: rgba(0,0,0,.75);
  border: 1px solid var(--accent);
  border-radius: 20px;
  font-family: var(--mono); font-size: 10px; color: var(--accent);
  padding: 2px 8px;
  backdrop-filter: blur(4px);
}
.result-info { padding: 10px 12px; }
.result-filename {
  font-size: 12px; font-weight: 500; color: var(--text0);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  margin-bottom: 5px;
}
.result-meta { display: flex; align-items: center; gap: 8px; }
.result-path {
  font-family: var(--mono); font-size: 9px; color: var(--text2);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  margin-top: 4px;
}
.result-stale-badge {
  position: absolute; top: 6px; left: 6px;
  background: rgba(245,166,35,.85);
  color: #000; font-family: var(--mono); font-size: 9px;
  padding: 2px 7px; border-radius: 10px;
}

/* ── SEARCH QUERY FILE DROP ── */
.query-file-drop {
  border: 2px dashed var(--border2);
  border-radius: var(--radius2);
  padding: 24px;
  text-align: center;
  cursor: pointer;
  transition: var(--transition);
  position: relative;
}
.query-file-drop:hover, .query-file-drop.dragover {
  border-color: var(--accent); background: var(--focus-ring);
}
.query-file-drop input { position: absolute; inset: 0; opacity: 0; cursor: pointer; }
.query-file-drop .chosen-file {
  font-family: var(--mono); font-size: 11px; color: var(--accent);
  margin-top: 8px;
}

/* ── TOAST ── */
#toast-container {
  position: fixed; bottom: 24px; right: 24px;
  display: flex; flex-direction: column; gap: 8px;
  z-index: 9999; pointer-events: none;
}
.toast {
  background: var(--bg2); border: 1px solid var(--border);
  border-radius: var(--radius2);
  padding: 12px 18px; font-size: 13px; color: var(--text0);
  box-shadow: var(--shadow);
  animation: toastIn .2s ease;
  pointer-events: auto;
  max-width: 340px;
  display: flex; align-items: center; gap: 10px;
}
.toast.success { border-left: 3px solid var(--accent); }
.toast.error   { border-left: 3px solid var(--red); }
.toast.warning { border-left: 3px solid var(--amber); }
@keyframes toastIn { from{opacity:0;transform:translateX(20px)} to{opacity:1;transform:translateX(0)} }

/* ── EMPTY STATE ── */
.empty-state {
  text-align: center; padding: 60px 24px;
  color: var(--text2);
}
.empty-state-icon { font-size: 48px; margin-bottom: 16px; filter: grayscale(1); }
.empty-state-title { font-family: var(--mono); font-size: 14px; color: var(--text1); margin-bottom: 8px; }
.empty-state-sub { font-size: 12px; line-height: 1.7; }

/* ── LOADING SPINNER ── */
.spinner {
  width: 20px; height: 20px;
  border: 2px solid var(--border2);
  border-top-color: var(--accent);
  border-radius: 50%;
  animation: spin .7s linear infinite;
  flex-shrink: 0;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* ── MISC ── */
.divider { border: none; border-top: 1px solid var(--border); margin: 16px 0; }
.row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.gap-sm { gap: 6px; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.text-muted { color: var(--text2); font-size: 12px; }
.mono { font-family: var(--mono); }
.badge-stale { background: rgba(245,166,35,.12); color: var(--amber); border: 1px solid #7a5010; border-radius: 10px; font-family: var(--mono); font-size: 9px; padding: 2px 7px; }
.badge-error { background: rgba(255,90,90,.12); color: var(--red); border: 1px solid #7f2a2a; border-radius: 10px; font-family: var(--mono); font-size: 9px; padding: 2px 7px; }

/* ── API SETUP OVERLAY ── */
#setup-overlay {
  position: fixed; inset: 0;
  background: rgba(11,13,18,.95);
  display: flex; align-items: center; justify-content: center;
  z-index: 9000;
  backdrop-filter: blur(6px);
}
.setup-card {
  background: var(--bg1);
  border: 1px solid var(--border2);
  border-radius: 16px;
  padding: 40px;
  max-width: 440px; width: 90%;
  text-align: center;
  box-shadow: 0 24px 80px rgba(0,0,0,.7);
}
.setup-logo { font-size: 40px; margin-bottom: 16px; }
.setup-title {
  font-family: var(--mono); font-size: 16px; font-weight: 700;
  color: var(--accent); margin-bottom: 6px;
}
.setup-sub { font-size: 13px; color: var(--text1); margin-bottom: 28px; line-height: 1.6; }
.setup-input {
  width: 100%;
  background: var(--bg2); border: 1px solid var(--border);
  border-radius: var(--radius2);
  color: var(--text0); font-family: var(--mono); font-size: 13px;
  padding: 12px 14px; outline: none;
  transition: var(--transition); margin-bottom: 16px;
}
.setup-input:focus { border-color: var(--accent); box-shadow: 0 0 0 2px var(--focus-ring); }
</style>
</head>
<body>

<!-- SETUP OVERLAY -->
<div id="setup-overlay" style="display:none">
  <div class="setup-card">
    <div class="setup-logo">🔮</div>
    <div class="setup-title">GEMINI MULTIMODAL SEARCH</div>
    <div class="setup-sub">Enter your Gemini API key to get started.<br>
      Your key is stored locally and never sent anywhere except Google's API.
      <br><br>
      <a href="https://aistudio.google.com/app/apikey" target="_blank">Get a free API key →</a>
    </div>
    <input class="setup-input" id="setup-key" type="password" placeholder="AIza...">
    <div id="setup-err" style="color:var(--red);font-size:12px;margin-bottom:12px;min-height:16px;font-family:var(--mono)"></div>
    <button class="btn btn-primary" style="width:100%;justify-content:center" onclick="doSetupKey()">
      <div id="setup-spinner" class="spinner" style="display:none"></div>
      <span id="setup-btn-label">Connect & Verify</span>
    </button>
  </div>
</div>

<!-- TOP BAR -->
<header class="topbar">
  <div class="topbar-logo">
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
      <circle cx="12" cy="12" r="10" stroke="#d7dde3" stroke-width="1.5"/>
      <circle cx="12" cy="12" r="4" fill="#d7dde3" opacity=".45"/>
      <path d="M12 2 Q18 8 12 12 Q6 16 12 22" stroke="#d7dde3" stroke-width="1" fill="none"/>
      <path d="M2 12 Q8 6 12 12 Q16 18 22 12" stroke="#d7dde3" stroke-width="1" fill="none" opacity=".45"/>
    </svg>
    GEMINI SEARCH
  </div>
  <div class="topbar-model">gemini-embedding-2-preview · 3072-dim</div>
  <div class="topbar-spacer"></div>
  <div id="key-badge" class="pill-badge red">NO KEY</div>
</header>

<!-- NAV TABS -->
<nav class="nav-tabs">
  <div class="nav-tab active" onclick="showTab('index')">⬡ Index</div>
  <div class="nav-tab" onclick="showTab('search')">◎ Search</div>
  <div class="nav-tab" onclick="showTab('folders')">▦ Folders</div>
  <div class="nav-tab" onclick="showTab('library')">⊞ Library</div>
</nav>

<!-- MAIN -->
<div class="main">
  <!-- SIDEBAR -->
  <aside class="sidebar">
    <div class="sidebar-section">
      <div class="sidebar-title">Database</div>
      <div class="stat-row"><span>Total items</span><span class="stat-val" id="s-total">—</span></div>
      <div class="stat-row"><span>Indexed</span><span class="stat-val accent" id="s-indexed">—</span></div>
      <div class="stat-row"><span>Pending</span><span class="stat-val amber" id="s-pending">—</span></div>
      <div class="stat-row"><span>Errors</span><span class="stat-val red" id="s-errors">—</span></div>
      <div class="stat-row"><span>DB size</span><span class="stat-val" id="s-dbsize">—</span></div>
    </div>
    <div class="sidebar-section">
      <div class="sidebar-title">By Modality</div>
      <div class="stat-row"><span>🖼 Images</span><span class="stat-val" id="s-m-image">0</span></div>
      <div class="stat-row"><span>🎵 Audio</span><span class="stat-val" id="s-m-audio">0</span></div>
      <div class="stat-row"><span>🎬 Video</span><span class="stat-val" id="s-m-video">0</span></div>
      <div class="stat-row"><span>📄 PDF</span><span class="stat-val" id="s-m-pdf">0</span></div>
    </div>
    <div class="sidebar-section">
      <div class="sidebar-title">API Key</div>
      <input type="password" class="sidebar-key-input" id="sidebar-key" placeholder="AIza..." oninput="sidebarKeyChanged()">
      <div style="margin-top:8px;display:flex;gap:6px">
        <button class="btn btn-secondary btn-sm" onclick="saveSidebarKey()">Save</button>
        <button class="btn btn-secondary btn-sm" onclick="testKey()">Test</button>
      </div>
    </div>
    <div class="sidebar-section">
      <div class="sidebar-title">Actions</div>
      <div style="display:flex;flex-direction:column;gap:6px">
        <button class="btn btn-amber btn-sm" onclick="reindexAll()">↺ Re-index All</button>
        <button class="btn btn-danger btn-sm" onclick="clearAll()">✕ Clear Database</button>
      </div>
    </div>
  </aside>

  <!-- CONTENT -->
  <main class="content">

    <!-- ═══════════════ INDEX TAB ═══════════════ -->
    <div id="tab-index">
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">
            <span style="color:var(--accent)">⬡</span> Add Content
          </div>
          <span class="text-muted" style="font-size:11px">Images · Audio · Video · PDF</span>
        </div>
        <div class="panel-body">
          <!-- Drop zone for file upload -->
          <div class="drop-zone" id="drop-zone" ondrop="handleDrop(event)" ondragover="handleDragOver(event)" ondragleave="handleDragLeave(event)">
            <input type="file" id="file-input" multiple
              accept=".png,.jpg,.jpeg,.webp,.gif,.bmp,.mp3,.wav,.ogg,.flac,.m4a,.aac,.mp4,.mov,.avi,.mkv,.webm,.pdf"
              onchange="handleFileSelect(event)">
            <div class="drop-zone-icon">🗂</div>
            <div class="drop-zone-title">Drop files here or click to browse</div>
            <div class="drop-zone-sub">
              Images (PNG, JPG, WEBP, GIF) · Audio (MP3, WAV, OGG, FLAC) ·<br>
              Video (MP4, MOV, AVI — trimmed to 90s) · PDF
            </div>
          </div>

          <!-- Folder path input -->
          <div class="folder-row" style="margin-top:14px">
            <input type="text" class="folder-input" id="folder-path" placeholder="/path/to/your/folder — scan entire folder recursively">
            <button class="btn btn-secondary" onclick="browseFolder()">Browse</button>
            <button class="btn btn-secondary" onclick="addFolder()">
              📂 Scan Folder
            </button>
          </div>

          <!-- Queue list -->
          <div id="file-queue" class="file-queue" style="display:none"></div>

          <!-- Queue actions -->
          <div class="row" style="margin-top:14px" id="queue-actions" style="display:none">
            <button class="btn btn-primary" id="embed-btn" onclick="embedPending()" disabled>
              <div id="embed-spinner" class="spinner" style="display:none"></div>
              ⚡ Embed All
            </button>
            <button class="btn btn-secondary" onclick="clearQueue()">✕ Clear Queue</button>
            <label class="text-muted" style="display:flex;align-items:center;gap:6px;font-size:11px">
              <input type="checkbox" id="full-pdf-toggle" checked>
              Embed full PDF
            </label>
            <span id="queue-count" class="text-muted"></span>
          </div>
        </div>
      </div>

      <!-- Embed Progress -->
      <div class="panel" id="progress-panel" style="display:none">
        <div class="panel-header">
          <div class="panel-title"><span class="spinner" style="width:14px;height:14px"></span> Embedding in Progress</div>
          <span id="progress-pct" class="mono" style="font-size:12px;color:var(--accent)">0%</span>
        </div>
        <div class="panel-body">
          <div class="progress-wrap"><div class="progress-bar" id="progress-bar" style="width:0%"></div></div>
          <div class="progress-label">
            <span id="progress-current">Starting...</span>
            <span id="progress-frac"></span>
          </div>
        </div>
      </div>

      <!-- Recent indexed items -->
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">⊞ Recent Indexed Content</div>
          <button class="btn btn-secondary btn-sm" onclick="showTab('library')">View All</button>
        </div>
        <div class="panel-body" style="padding:12px">
          <div id="index-grid-wrap">
            <div class="empty-state">
              <div class="empty-state-icon">🔮</div>
              <div class="empty-state-title">Nothing indexed yet</div>
              <div class="empty-state-sub">Add some files above and hit "Embed All"<br>to start building your multimodal index.</div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- ═══════════════ SEARCH TAB ═══════════════ -->
    <div id="tab-search" style="display:none">
      <div class="search-query-area">
        <div class="query-tabs">
          <div class="query-tab active" onclick="setQueryType('text')" id="qt-text">📝 Text</div>
          <div class="query-tab" onclick="setQueryType('file')" id="qt-file">📎 File</div>
        </div>

        <!-- Text query -->
        <div id="qblock-text">
          <textarea class="query-text-input" id="query-text" rows="2"
            placeholder="Describe what you're looking for… e.g. 'a cat sitting on a windowsill', 'jazz music', 'invoice document'"
            onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();doSearch();}"></textarea>
        </div>

        <!-- File query -->
        <div id="qblock-file" style="display:none">
          <div class="query-file-drop" id="query-drop" ondrop="handleQueryDrop(event)" ondragover="handleDragOver(event)" ondragleave="handleQueryLeave(event)">
            <input type="file" id="query-file-input"
              accept=".png,.jpg,.jpeg,.webp,.gif,.bmp,.mp3,.wav,.ogg,.flac,.mp4,.mov,.avi,.webm"
              onchange="handleQueryFile(event)">
            <div>🎯 Drop query file here or click to choose</div>
            <div class="text-muted" style="font-size:11px;margin-top:4px">Image, audio, or video to find similar content</div>
            <div class="chosen-file" id="query-chosen"></div>
          </div>
        </div>

        <!-- Controls row -->
        <div class="search-controls">
          <div class="ctrl-group">
            <div class="ctrl-label">Top K</div>
            <select class="ctrl-select" id="topk-select">
              <option value="6">6</option>
              <option value="12" selected>12</option>
              <option value="24">24</option>
              <option value="48">48</option>
            </select>
          </div>
          <div class="ctrl-group">
            <div class="ctrl-label">Search Mode</div>
            <select class="ctrl-select" id="search-mode-select">
              <option value="exact" selected>Exact</option>
              <option value="hnsw">Fast HNSW</option>
            </select>
          </div>
          <div class="ctrl-group">
            <div class="ctrl-label">Min Similarity</div>
            <div class="range-with-val">
              <input type="range" class="ctrl-range" id="threshold-range" min="0" max="1" step="0.01" value="0" oninput="document.getElementById('threshold-val').textContent=parseFloat(this.value).toFixed(2)">
              <span class="range-val" id="threshold-val">0.00</span>
            </div>
          </div>
          <div class="ctrl-group">
            <div class="ctrl-label">Filter Modality</div>
            <div class="modal-filter-row">
              <div class="modal-chip" id="chip-all" onclick="toggleChip('all')">All</div>
              <div class="modal-chip" id="chip-image" onclick="toggleChip('image')">🖼 Image</div>
              <div class="modal-chip" id="chip-audio" onclick="toggleChip('audio')">🎵 Audio</div>
              <div class="modal-chip" id="chip-video" onclick="toggleChip('video')">🎬 Video</div>
              <div class="modal-chip" id="chip-pdf" onclick="toggleChip('pdf')">📄 PDF</div>
            </div>
          </div>
          <div style="margin-left:auto">
            <button class="btn btn-primary" onclick="doSearch()" id="search-btn">
              <div id="search-spinner" class="spinner" style="display:none"></div>
              ◎ Search
            </button>
          </div>
        </div>
      </div>

      <!-- Results -->
      <div id="search-results-wrap">
        <div class="empty-state">
          <div class="empty-state-icon">◎</div>
          <div class="empty-state-title">Search your indexed content</div>
          <div class="empty-state-sub">Enter text, or upload an image/audio/video<br>to find semantically similar content.</div>
        </div>
      </div>
    </div>

    <!-- ═══════════════ FOLDERS TAB ═══════════════ -->
    <div id="tab-folders" style="display:none">
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">▦ Watched Folders</div>
          <div class="row gap-sm">
            <button class="btn btn-secondary btn-sm" onclick="browseFolder(true)">Browse</button>
            <button class="btn btn-secondary btn-sm" onclick="loadFolders()">↺ Refresh</button>
          </div>
        </div>
        <div class="panel-body">
          <div class="folder-row" style="margin-top:0">
            <input type="text" class="folder-input" id="folder-path-manage" placeholder="/path/to/folder">
            <label class="text-muted" style="display:flex;align-items:center;gap:6px;font-size:11px">
              <input type="checkbox" id="folder-auto-index">
              Auto-index new files
            </label>
            <button class="btn btn-primary" onclick="addManagedFolder()">Add Folder</button>
          </div>
          <div id="folders-wrap" style="margin-top:14px">
            <div class="empty-state">
              <div class="empty-state-icon">▦</div>
              <div class="empty-state-title">No folders added yet</div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- ═══════════════ LIBRARY TAB ═══════════════ -->
    <div id="tab-library" style="display:none">
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">⊞ All Indexed Items</div>
          <div class="row gap-sm">
            <select class="ctrl-select" id="library-sort" onchange="loadLibrary()" title="Sort library">
              <option value="indexed_desc">Newest indexed</option>
              <option value="name_asc">Name A-Z</option>
              <option value="actual_desc">Actual size</option>
              <option value="vector_desc">Vector size</option>
              <option value="status_asc">Status</option>
            </select>
            <button class="btn btn-amber btn-sm" onclick="embedPending()">⚡ Embed Pending</button>
            <button class="btn btn-secondary btn-sm" onclick="loadLibrary();loadStats()">↺ Refresh</button>
          </div>
        </div>
        <div class="panel-body" style="padding:12px">
          <div id="library-wrap">
            <div class="empty-state">
              <div class="empty-state-icon">📂</div>
              <div class="empty-state-title">Nothing here yet</div>
            </div>
          </div>
        </div>
      </div>
    </div>

  </main>
</div>

<!-- TOAST CONTAINER -->
<div id="toast-container"></div>

<!-- ═══════════════════════════════════════════ JAVASCRIPT ════════ -->
<script>
/* ── STATE ── */
let activeTab        = 'index';
let queryType        = 'text';
let activeChips      = new Set(['all']);
let pendingFiles     = [];   // [{name, size, path_or_null}]
let embedPollTimer   = null;
let queryFileObj     = null;

/* ── INIT ── */
window.addEventListener('DOMContentLoaded', async () => {
  const res = await fetch('/api/settings').then(r=>r.json());
  if (!res.api_key_set) {
    document.getElementById('setup-overlay').style.display = 'flex';
  } else {
    document.getElementById('key-badge').textContent = 'KEY SET';
    document.getElementById('key-badge').className = 'pill-badge green';
  }
  loadStats();
  loadLibrary();
  loadFolders();
});

/* ── TABS ── */
function showTab(name) {
  document.querySelectorAll('.nav-tab').forEach((t,i)=>{
    const tabs = ['index','search','folders','library'];
    t.classList.toggle('active', tabs[i]===name);
  });
  ['index','search','folders','library'].forEach(t=>{
    document.getElementById('tab-'+t).style.display = t===name ? '' : 'none';
  });
  activeTab = name;
  if (name === 'library') loadLibrary();
  if (name === 'folders') loadFolders();
}

/* ── SETUP OVERLAY ── */
async function doSetupKey() {
  const key = document.getElementById('setup-key').value.trim();
  if (!key) return;
  document.getElementById('setup-spinner').style.display='flex';
  document.getElementById('setup-btn-label').textContent='Testing…';
  document.getElementById('setup-err').textContent='';
  await fetch('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({api_key:key})});
  const res = await fetch('/api/test_key',{method:'POST'}).then(r=>r.json());
  if (res.ok) {
    document.getElementById('setup-overlay').style.display='none';
    document.getElementById('key-badge').textContent='KEY SET';
    document.getElementById('key-badge').className='pill-badge green';
    toast('API key verified ✓', 'success');
  } else {
    document.getElementById('setup-err').textContent = res.error || 'Invalid key';
    document.getElementById('setup-btn-label').textContent='Connect & Verify';
  }
  document.getElementById('setup-spinner').style.display='none';
}

/* ── SIDEBAR KEY ── */
function sidebarKeyChanged(){}
async function saveSidebarKey(){
  const key = document.getElementById('sidebar-key').value.trim();
  if(!key){toast('Enter a key first','warning');return;}
  await fetch('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({api_key:key})});
  toast('Key saved','success');
}
async function testKey(){
  const btn = event.target;
  btn.disabled=true; btn.textContent='Testing…';
  const res = await fetch('/api/test_key',{method:'POST'}).then(r=>r.json());
  if(res.ok){
    toast(`Key valid — ${res.dim}-dim embeddings ✓`,'success');
    document.getElementById('key-badge').textContent='KEY SET';
    document.getElementById('key-badge').className='pill-badge green';
  } else {
    toast('Key failed: '+res.error,'error');
    document.getElementById('key-badge').textContent='INVALID KEY';
    document.getElementById('key-badge').className='pill-badge red';
  }
  btn.disabled=false; btn.textContent='Test';
}

/* ── STATS ── */
async function loadStats() {
  const s = await fetch('/api/stats').then(r=>r.json());
  document.getElementById('s-total').textContent   = s.total;
  document.getElementById('s-indexed').textContent = s.indexed;
  document.getElementById('s-pending').textContent = s.pending;
  document.getElementById('s-errors').textContent  = s.errors;
  document.getElementById('s-dbsize').textContent  = s.db_size_kb + ' KB';
  const bm = s.by_modality || {};
  document.getElementById('s-m-image').textContent = bm.image || 0;
  document.getElementById('s-m-audio').textContent = bm.audio || 0;
  document.getElementById('s-m-video').textContent = bm.video || 0;
  document.getElementById('s-m-pdf').textContent   = bm.pdf   || 0;
}

/* ── FILE DROP / SELECT ── */
function handleDragOver(e){e.preventDefault();e.currentTarget.classList.add('dragover');}
function handleDragLeave(e){e.currentTarget.classList.remove('dragover');}
function handleDrop(e){
  e.preventDefault();
  document.getElementById('drop-zone').classList.remove('dragover');
  processFileList(e.dataTransfer.files);
}
function handleFileSelect(e){processFileList(e.target.files); e.target.value='';}

function processFileList(fileList) {
  const supported = ['.png','.jpg','.jpeg','.webp','.gif','.bmp',
                     '.mp3','.wav','.ogg','.flac','.m4a','.aac',
                     '.mp4','.mov','.avi','.mkv','.webm','.pdf'];
  Array.from(fileList).forEach(f=>{
    const ext = f.name.slice(f.name.lastIndexOf('.')).toLowerCase();
    if(supported.includes(ext)){
      pendingFiles.push({file:f,name:f.name,size:f.size});
    }
  });
  renderQueue();
}

function renderQueue(){
  const qEl   = document.getElementById('file-queue');
  const qaEl  = document.getElementById('queue-actions');
  const qcEl  = document.getElementById('queue-count');
  const btnEl = document.getElementById('embed-btn');

  if(pendingFiles.length===0){
    qEl.style.display='none';
    qaEl.style.display='none';
    btnEl.disabled = true;
    return;
  }
  qEl.style.display='flex';
  qaEl.removeAttribute('style');
  btnEl.disabled=false;
  qcEl.textContent = pendingFiles.length + ' file(s) ready';

  const modIcon = {image:'🖼',audio:'🎵',video:'🎬',pdf:'📄'};
  const extMod  = ext=>{
    if(['.png','.jpg','.jpeg','.webp','.gif','.bmp'].includes(ext)) return 'image';
    if(['.mp3','.wav','.ogg','.flac','.m4a','.aac'].includes(ext)) return 'audio';
    if(['.mp4','.mov','.avi','.mkv','.webm'].includes(ext)) return 'video';
    if(['.pdf'].includes(ext)) return 'pdf';
    return 'unknown';
  };
  qEl.innerHTML = pendingFiles.slice(0,50).map((f,i)=>{
    const ext = f.name.slice(f.name.lastIndexOf('.')).toLowerCase();
    const mod = extMod(ext);
    const sz  = f.size ? formatSize(f.size) : '?';
    return `<div class="file-queue-item">
      <span class="fmod-badge mod-${mod}">${modIcon[mod]||'?'} ${mod}</span>
      <span class="file-queue-name" title="${f.name}">${f.name}</span>
      <span class="file-queue-size">${sz}</span>
      <button class="file-queue-rm" onclick="removeQueued(${i})">✕</button>
    </div>`;
  }).join('');
  if(pendingFiles.length>50){
    qEl.innerHTML += `<div style="text-align:center;padding:8px;color:var(--text2);font-size:11px">…and ${pendingFiles.length-50} more</div>`;
  }
}

function removeQueued(i){ pendingFiles.splice(i,1); renderQueue(); }
function clearQueue(){ pendingFiles=[]; renderQueue(); }

/* ── ADD FOLDER ── */
async function browseFolder(manage=false){
  const res = await fetch('/api/browse_folder',{method:'POST'}).then(r=>r.json());
  if(res.error){ toast(res.error,'error'); return; }
  if(!res.folder) return;
  document.getElementById(manage ? 'folder-path-manage' : 'folder-path').value = res.folder;
}

async function addFolder(){
  const folder = document.getElementById('folder-path').value.trim();
  if(!folder){toast('Enter a folder path first','warning');return;}
  const btn = event.target;
  btn.disabled=true; btn.textContent='Scanning…';
  const res = await fetch('/api/add_folder',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({folder})}).then(r=>r.json());
  btn.disabled=false; btn.textContent='📂 Scan Folder';
  if(res.error){toast(res.error,'error');return;}
  toast(`Found ${res.total_found} files, added ${res.added} to index`,'success');
  loadStats(); loadLibrary(); loadFolders();
}

async function addManagedFolder(){
  const folder = document.getElementById('folder-path-manage').value.trim();
  const auto_index = document.getElementById('folder-auto-index').checked;
  if(!folder){toast('Enter a folder path first','warning');return;}
  const res = await fetch('/api/add_folder',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({folder,auto_index})}).then(r=>r.json());
  if(res.error){toast(res.error,'error');return;}
  toast(`Folder added. Found ${res.total_found}, added ${res.added} new file(s)`,'success');
  document.getElementById('folder-path-manage').value='';
  loadStats(); loadLibrary(); loadFolders();
}

async function loadFolders(){
  const wrap = document.getElementById('folders-wrap');
  if(!wrap) return;
  const folders = await fetch('/api/folders').then(r=>r.json());
  if(!folders || folders.length===0){
    wrap.innerHTML=`<div class="empty-state">
      <div class="empty-state-icon">▦</div>
      <div class="empty-state-title">No folders added yet</div>
    </div>`;
    return;
  }
  wrap.innerHTML = `<div class="file-queue">${folders.map(f=>{
    const last = f.last_scan_at ? new Date(f.last_scan_at*1000).toLocaleString() : 'Never';
    const missing = f.exists ? '' : '<span class="badge-stale">missing</span>';
    return `<div class="file-queue-item" style="align-items:flex-start">
      <span class="fmod-badge mod-image">folder</span>
      <div style="flex:1;min-width:0">
        <div class="file-queue-name" title="${f.path}" style="color:var(--text0)">${f.name} ${missing}</div>
        <div class="result-path" title="${f.path}">${f.path}</div>
        <div style="font-family:var(--mono);font-size:9px;color:var(--text2);margin-top:4px">${f.item_count} item(s), ${f.indexed_count} indexed · last scan ${last}</div>
      </div>
      <label class="text-muted" style="display:flex;align-items:center;gap:5px;font-size:10px;margin-top:3px">
        <input type="checkbox" ${f.auto_index?'checked':''} onchange="setFolderAutoIndex(${f.id}, this.checked)">
        Auto
      </label>
      <button class="btn btn-secondary btn-sm" onclick="scanFolderNew(${f.id})">Index New</button>
      <button class="btn btn-secondary btn-sm" onclick="removeFolder(${f.id}, false)">Remove Folder</button>
      <button class="btn btn-danger btn-sm" onclick="removeFolder(${f.id}, true)">Remove Indexed</button>
    </div>`;
  }).join('')}</div>`;
}

async function scanFolderNew(id){
  const fullPdfEl = document.getElementById('full-pdf-toggle');
  const res = await fetch(`/api/folders/${id}/scan_new`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({full_pdf: fullPdfEl ? fullPdfEl.checked : true})}).then(r=>r.json());
  if(res.error){toast(res.error,'error');return;}
  const msg = res.added
    ? (res.queued ? `Added and queued ${res.added} new file(s)` : `Added ${res.added} new file(s); embed job is already running`)
    : 'No new files found';
  toast(msg, res.added?'success':'warning');
  loadStats(); loadLibrary(); loadFolders();
}

async function setFolderAutoIndex(id, enabled){
  await fetch(`/api/folders/${id}/auto_index`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({enabled})});
  toast(enabled ? 'Auto-index enabled' : 'Auto-index disabled','success');
  loadFolders();
}

async function removeFolder(id, removeIndexed){
  const msg = removeIndexed
    ? 'Remove this folder and delete all indexed vectors/files under it from the database?'
    : 'Remove this folder from the folder list? Indexed items will stay.';
  if(!confirm(msg)) return;
  const res = await fetch(`/api/folders/${id}?remove_indexed=${removeIndexed?'1':'0'}`,{method:'DELETE'}).then(r=>r.json());
  if(res.error){toast(res.error,'error');return;}
  toast(removeIndexed ? `Removed folder and ${res.removed_items} indexed item(s)` : 'Folder removed','success');
  loadStats(); loadLibrary(); loadFolders();
}

/* ── EMBED ── */
async function embedPending(){
  // First upload any browser files in the queue
  let uploadedIds = [];
  if(pendingFiles.length > 0){
    const formData = new FormData();
    pendingFiles.forEach(f=>{ if(f.file) formData.append('files', f.file, f.name); });
    const upRes = await fetch('/api/upload_files',{method:'POST',body:formData}).then(r=>r.json());
    uploadedIds = upRes.ids || [];
    if(upRes.error){ toast(upRes.error,'error'); return; }
    pendingFiles=[];
    renderQueue();
    loadStats(); loadLibrary();
  }

  // Start embedding
  const fullPdfEl = document.getElementById('full-pdf-toggle');
  const body = uploadedIds.length > 0 ? {ids:uploadedIds} : {};
  body.full_pdf = fullPdfEl ? fullPdfEl.checked : true;
  const res = await fetch('/api/embed',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}).then(r=>r.json());
  if(!res.ok){ toast(res.error||'Nothing to embed','warning'); return; }

  toast(`Embedding ${res.queued} item(s)…`,'success');
  document.getElementById('progress-panel').style.display='';
  startPollEmbed();
}

function startPollEmbed(){
  if(embedPollTimer) clearInterval(embedPollTimer);
  embedPollTimer = setInterval(async()=>{
    const s = await fetch('/api/embed_status').then(r=>r.json());
    const pct = s.total>0 ? Math.round(s.done/s.total*100) : 0;
    document.getElementById('progress-bar').style.width = pct+'%';
    document.getElementById('progress-pct').textContent = pct+'%';
    document.getElementById('progress-current').textContent = s.current || '';
    document.getElementById('progress-frac').textContent = s.done+'/'+s.total;
    if(!s.running){
      clearInterval(embedPollTimer);
      document.getElementById('progress-panel').style.display='none';
      loadStats(); loadLibrary();
      const msg = s.errors>0
        ? `Done — ${s.done - s.errors} indexed, ${s.errors} error(s)`
        : `✓ Indexed ${s.done} item(s) successfully`;
      toast(msg, s.errors>0?'warning':'success');
    }
  }, 800);
}

/* ── LIBRARY ── */
async function loadLibrary(){
  const items = await fetch('/api/items').then(r=>r.json());
  const recentItems = [...items].sort((a,b)=>(b.indexed_at||0)-(a.indexed_at||0)).slice(0,8);
  renderIndexGrid(recentItems, 'index-grid-wrap', true);
  renderIndexGrid(sortLibraryItems([...items]), 'library-wrap');
}

function sortLibraryItems(items){
  const sortEl = document.getElementById('library-sort');
  const mode = sortEl ? sortEl.value : 'indexed_desc';
  const byName = (a,b)=>(a.filename||'').localeCompare(b.filename||'');
  if(mode==='name_asc') return items.sort(byName);
  if(mode==='actual_desc') return items.sort((a,b)=>(b.file_size||0)-(a.file_size||0) || byName(a,b));
  if(mode==='vector_desc') return items.sort((a,b)=>(b.embedding_size||0)-(a.embedding_size||0) || byName(a,b));
  if(mode==='status_asc') return items.sort((a,b)=>(a.status||'').localeCompare(b.status||'') || byName(a,b));
  return items.sort((a,b)=>(b.indexed_at||0)-(a.indexed_at||0) || byName(a,b));
}

function renderIndexGrid(items, targetId, recentOnly=false){
  const wrap = document.getElementById(targetId);
  if(!wrap) return;
  if(!items || items.length===0){
    wrap.innerHTML=`<div class="empty-state">
      <div class="empty-state-icon">🔮</div>
      <div class="empty-state-title">${recentOnly ? 'No recent indexed items' : 'Nothing indexed yet'}</div>
      <div class="empty-state-sub">Add files and click Embed All.</div>
    </div>`;
    return;
  }
  const modIcon = {image:'🖼',audio:'🎵',video:'🎬',pdf:'📄'};
  wrap.innerHTML = `<div class="index-grid">${items.map(item=>{
    const thumbHtml = item.has_thumb
      ? `<img src="/thumb/${item.id}?t=${Date.now()}" loading="lazy" onerror="this.parentNode.innerHTML='${modIcon[item.modality]||'?'}'"/>`
      : (modIcon[item.modality]||'?');
    const timeStr = item.indexed_at ? new Date(item.indexed_at*1000).toLocaleDateString() : '—';
    const staleTag = item.stale ? `<span class="badge-stale">missing</span>` : '';
    const errTag   = item.status==='error' ? `<span class="badge-error" title="${item.error_msg||''}">error</span>` : '';
    const pageTag = item.page_start ? `<span class="badge-stale">pp. ${item.page_start}-${item.page_end}</span>` : '';
    const actualSize = item.file_size ? formatSize(item.file_size) : '?';
    const vectorSize = item.embedding_size ? formatSize(item.embedding_size) : '0 B';
    return `<div class="index-card ${item.stale?'stale':''} ${item.status==='error'?'error':''}" onclick="openFile(${item.id})">
      <button class="card-del" onclick="event.stopPropagation();deleteItem(${item.id})" title="Remove">✕</button>
      <div class="index-thumb">${thumbHtml}</div>
      <div class="index-info">
        <div class="index-filename" title="${item.filename}">${item.filename}</div>
        <div class="index-meta">
          <span class="fmod-badge mod-${item.modality}" style="font-size:9px;padding:2px 6px">${modIcon[item.modality]||'?'} ${item.modality}</span>
          <div class="status-dot ${item.status}" title="${item.status}"></div>
          ${pageTag}${staleTag}${errTag}
          <span class="badge-stale">vec ${vectorSize}</span>
        </div>
        <div style="font-family:var(--mono);font-size:9px;color:var(--text2);margin-top:4px">${timeStr} · ${item.file_size?formatSize(item.file_size):'?'}</div>
      </div>
    </div>`;
  }).join('')}</div>`;
}

function openFile(id){ window.open('/file/'+id,'_blank'); }
async function deleteItem(id){
  if(!confirm('Remove this item from the index?')) return;
  await fetch('/api/delete/'+id,{method:'DELETE'});
  toast('Item removed','success');
  loadLibrary(); loadStats();
}

/* ── REINDEX / CLEAR ── */
async function reindexAll(){
  if(!confirm('Re-embed all items? This will call the API for every indexed file.')) return;
  await fetch('/api/reindex',{method:'POST'});
  toast('All items queued for re-indexing','warning');
  loadStats(); loadLibrary();
}
async function clearAll(){
  if(!confirm('Delete entire search index? This cannot be undone.')) return;
  await fetch('/api/clear_all',{method:'POST'});
  toast('Database cleared','warning');
  loadStats(); loadLibrary();
}

/* ── SEARCH ── */
function setQueryType(t){
  queryType = t;
  document.getElementById('qblock-text').style.display = t==='text' ? '' : 'none';
  document.getElementById('qblock-file').style.display = t==='file' ? '' : 'none';
  document.getElementById('qt-text').className = 'query-tab'+(t==='text'?' active':'');
  document.getElementById('qt-file').className = 'query-tab'+(t==='file'?' active':'');
}

function handleQueryDrop(e){
  e.preventDefault();
  document.getElementById('query-drop').classList.remove('dragover');
  const f = e.dataTransfer.files[0];
  if(f){ queryFileObj=f; document.getElementById('query-chosen').textContent='📎 '+f.name; }
}
function handleQueryLeave(e){ e.currentTarget.classList.remove('dragover'); }
function handleQueryFile(e){
  const f = e.target.files[0];
  if(f){ queryFileObj=f; document.getElementById('query-chosen').textContent='📎 '+f.name; }
}

function toggleChip(mod){
  const chipEl = document.getElementById('chip-'+mod);
  if(mod==='all'){
    activeChips=new Set(['all']);
    document.querySelectorAll('.modal-chip').forEach(c=>c.className='modal-chip');
    chipEl.classList.add('active-image');
  } else {
    activeChips.delete('all');
    document.getElementById('chip-all').className='modal-chip';
    if(activeChips.has(mod)){
      activeChips.delete(mod);
      chipEl.className='modal-chip';
    } else {
      activeChips.add(mod);
      chipEl.classList.add(`active-${mod}`);
    }
    if(activeChips.size===0){ activeChips.add('all'); document.getElementById('chip-all').classList.add('active-image'); }
  }
}

async function doSearch(){
  const btn = document.getElementById('search-btn');
  const sp  = document.getElementById('search-spinner');
  btn.disabled=true; sp.style.display='flex';

  const topK      = parseInt(document.getElementById('topk-select').value);
  const threshold = parseFloat(document.getElementById('threshold-range').value);
  const modals    = activeChips.has('all') ? '' : [...activeChips].join(',');
  const searchMode = document.getElementById('search-mode-select').value;

  try{
    let res;
    if(queryType==='text'){
      const text = document.getElementById('query-text').value.trim();
      if(!text){ toast('Enter a search query','warning'); return; }
      const fd = new FormData();
      fd.append('query_type','text'); fd.append('text',text);
      fd.append('top_k',topK); fd.append('threshold',threshold);
      fd.append('search_mode',searchMode);
      if(modals) fd.append('modalities',modals);
      res = await fetch('/api/search',{method:'POST',body:fd}).then(r=>r.json());
    } else {
      if(!queryFileObj){ toast('Choose a query file first','warning'); return; }
      const fd = new FormData();
      fd.append('query_type','file');
      fd.append('query_file', queryFileObj, queryFileObj.name);
      fd.append('top_k',topK); fd.append('threshold',threshold);
      fd.append('search_mode',searchMode);
      if(modals) fd.append('modalities',modals);
      res = await fetch('/api/search',{method:'POST',body:fd}).then(r=>r.json());
    }

    if(res.error){
      if(res.error.includes('hnswlib')) renderInstallHnswPrompt(res.error);
      toast(res.error,'error');
      return;
    }
    renderResults(res.results);
  } finally {
    btn.disabled=false; sp.style.display='none';
  }
}

function renderInstallHnswPrompt(errorMsg){
  const wrap = document.getElementById('search-results-wrap');
  wrap.innerHTML = `<div class="empty-state">
    <div class="empty-state-icon">⚙</div>
    <div class="empty-state-title">Fast HNSW needs one optional package</div>
    <div class="empty-state-sub">Install it, restart the app, then choose Fast HNSW again. On Windows/Python 3.14, hnswlib may require Microsoft C++ Build Tools; Python 3.10-3.12 is usually easier.</div>
    <pre style="margin:14px auto 0;max-width:480px;text-align:left;background:var(--bg1);border:1px solid var(--border);border-radius:var(--radius2);padding:12px;color:var(--text0);font-family:var(--mono);font-size:11px;white-space:pre-wrap">pip install hnswlib

# If that tries to compile and fails on Windows:
# 1. Install Microsoft C++ Build Tools, or
# 2. Create a Python 3.10-3.12 venv and install there</pre>
    <button class="btn btn-secondary btn-sm" style="margin-top:12px" onclick="document.getElementById('search-mode-select').value='exact';doSearch()">Use Exact Search</button>
  </div>`;
}

function renderResults(results){
  const wrap = document.getElementById('search-results-wrap');
  if(!results || results.length===0){
    wrap.innerHTML=`<div class="empty-state">
      <div class="empty-state-icon">🔍</div>
      <div class="empty-state-title">No results found</div>
      <div class="empty-state-sub">Try a different query or lower the similarity threshold.</div>
    </div>`;
    return;
  }
  const modIcon={image:'🖼',audio:'🎵',video:'🎬',pdf:'📄'};
  wrap.innerHTML = `
    <div class="results-header">
      <div class="results-count">${results.length} result${results.length!==1?'s':''}</div>
    </div>
    <div class="results-grid">
      ${results.map((r,i)=>{
        const thumb = r.thumb_path
          ? `<img src="/thumb/${r.id}?t=${Date.now()}" loading="lazy" onerror="this.parentNode.innerHTML='${modIcon[r.modality]||'?'}'" style="width:100%;height:100%;object-fit:cover">`
          : (modIcon[r.modality]||'?');
        const scoreColor = r.score>0.8 ? 'var(--accent)' : r.score>0.6 ? 'var(--amber)' : 'var(--text1)';
        return `<div class="result-card" style="animation-delay:${i*0.04}s" onclick="openFile(${r.id})" title="${r.path}">
          ${r.stale?`<div class="result-stale-badge">⚠ missing</div>`:''}
          <div class="result-thumb">${thumb}
            <div class="result-score-badge" style="color:${scoreColor}">${(r.score*100).toFixed(1)}%</div>
          </div>
          <div class="result-info">
            <div class="result-filename">${r.filename}</div>
            <div class="result-meta">
              <span class="fmod-badge mod-${r.modality}" style="font-size:9px;padding:2px 6px">${modIcon[r.modality]} ${r.modality}</span>
              <span style="font-family:var(--mono);font-size:10px;color:${scoreColor};margin-left:auto">${(r.score*100).toFixed(1)}%</span>
            </div>
            <div class="result-path" title="${r.path}">${r.path}</div>
          </div>
        </div>`;
      }).join('')}
    </div>`;
}

/* ── HELPERS ── */
function formatSize(b){
  if(b>1048576) return (b/1048576).toFixed(1)+' MB';
  if(b>1024) return (b/1024).toFixed(0)+' KB';
  return b+' B';
}

function toast(msg, type='success'){
  const c = document.getElementById('toast-container');
  const t = document.createElement('div');
  t.className = `toast ${type}`;
  t.textContent = msg;
  c.appendChild(t);
  setTimeout(()=>{t.style.opacity='0';t.style.transition='opacity .3s';setTimeout(()=>t.remove(),300);}, 3500);
}

// Poll embed status on load if something's running
(async()=>{
  const s = await fetch('/api/embed_status').then(r=>r.json());
  if(s.running) startPollEmbed();
})();
</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import webbrowser
    port = int(os.environ.get("PORT", 7860))
    print(f"""
╔══════════════════════════════════════════════════════╗
║   GEMINI MULTIMODAL SEARCH                          ║
║   model : gemini-embedding-2-preview                ║
║   db    : {str(DB_PATH):<42}║
║   url   : http://localhost:{port:<26}║
╠══════════════════════════════════════════════════════╣
║   pip install flask google-genai numpy pillow       ║
║   python gemini_multimodal_search.py                ║
╚══════════════════════════════════════════════════════╝
""")
    def open_browser():
        time.sleep(1.2)
        webbrowser.open(f"http://localhost:{port}")
    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
