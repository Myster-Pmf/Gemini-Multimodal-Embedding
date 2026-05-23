# 🔮 Gemini Multimodal Search

> A single-file local app to embed and semantically search images, audio, video, and PDFs using Google's `gemini-embedding-2-preview` model — the same unified vector space for every modality.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-gemini--embedding--2--preview-teal?logo=google)
![DB](https://img.shields.io/badge/Database-SQLite-orange?logo=sqlite)
![Deps](https://img.shields.io/badge/Dependencies-5-green)
![Single File](https://img.shields.io/badge/App-Single%20File-purple)

---

## What it does

Gemini's `gemini-embedding-2-preview` model maps text, images, audio, video, and PDFs into a **single 3072-dimensional vector space**. This means you can search your files the way your brain works — across modalities, by meaning, not just filename:

- Type `"jazz piano at night"` → finds audio clips, album covers, concert videos
- Drop an image of a cat → finds other cat photos, cat sounds, cat-related PDFs
- Type `"quarterly revenue"` → finds financial PDFs, charts, spreadsheet screenshots
- Drop a short video clip → finds visually or semantically similar videos

Everything runs locally. No cloud storage, no subscription, no data leaves your machine except the file bytes sent to the Gemini API for embedding.

---

## Screenshot

```
┌─────────────────────────────────────────────────────────────────┐
│ 🔮 GEMINI SEARCH  gemini-embedding-2-preview · 3072-dim   KEY SET│
├────────────┬──────────┬──────────────────────────────────────────┤
│ ⬡ Index   │ ◎ Search │ ⊞ Library                                │
├────────────┴──────────┴──────────────────────────────────────────┤
│ SIDEBAR            │  CONTENT                                     │
│ ─────────          │  ┌─ Add Content ──────────────────────────┐ │
│ DB Stats           │  │  ┌─────────────────────────────────┐   │ │
│ Total   142        │  │  │  🗂 Drop files here or browse   │   │ │
│ Indexed 138        │  │  │  Images · Audio · Video · PDF   │   │ │
│ Pending   2        │  │  └─────────────────────────────────┘   │ │
│ Errors    2        │  │  [/path/to/folder]  [📂 Scan Folder]   │ │
│ DB size 4.1MB      │  └────────────────────────────────────────┘ │
│ ─────────          │                                              │
│ By Modality        │  ┌─ Indexed Content ──────────────────────┐ │
│ 🖼 Images  89      │  │  [img][img][img][img][img][img][img]   │ │
│ 🎵 Audio   31      │  │  [aud][aud][vid][pdf][img][img][img]   │ │
│ 🎬 Video   12      │  └────────────────────────────────────────┘ │
│ 📄 PDF      6      │                                              │
└────────────────────┴──────────────────────────────────────────────┘
```

---

## Features

| Feature | Detail |
|---|---|
| **Unified search** | Text → Image, Image → Audio, Video → PDF, etc. |
| **Drag & drop indexing** | Drop files directly into the browser UI |
| **Folder scan** | Recursively scan an entire folder in one click |
| **Folder management** | Browse for folders, track added folders, index newly discovered files, and optionally auto-index new files |
| **Thumbnail strip** | Visual preview of everything in your index |
| **Similarity threshold** | Slider to filter out low-confidence matches |
| **Modality filter chips** | Search only images, only audio, only video, etc. |
| **Top-K selector** | Show 6, 12, 24, or 48 results |
| **Stale file detection** | Warns when an indexed file has been moved or deleted |
| **Re-index button** | Re-embed everything (e.g. after switching API key) |
| **Error recovery** | Failed embeds show inline errors; retry individually |
| **Stats panel** | Total count, breakdown by modality, DB size |
| **Local SQLite DB** | Embeddings stored as binary blobs, zero bloat |
| **Full PDF embedding** | Optional 3-page PDF chunking for higher recall across long documents |
| **Fast vector search** | Optional HNSW search via `hnswlib`, with Exact search kept as the default |
| **Auto image resize** | Images >8 MB are downscaled automatically before embedding |
| **Video trimming** | Videos trimmed to first 90s via `ffmpeg` (if available) |
| **Audio trimming** | Audio trimmed to first 80s before embedding |
| **Dark UI** | Carbon-grey interface, no neon or gradient-heavy styling |

---

## Installation

### 1. Clone
```bash
git clone https://github.com/Myster-Pmf/Gemini-Multimodal-Embedding.git
cd Gemini-Multimodal-Embedding
```

### 2. Install dependencies
```bash
pip install flask google-genai numpy pillow pypdf
```

> **Optional:** Install `hnswlib` to enable the Fast HNSW search mode. Exact search works without it.
> ```bash
> pip install hnswlib
> ```
>
> On Windows, especially with very new Python versions such as Python 3.14, `hnswlib` may try to compile from source and fail with a Microsoft Visual C++ Build Tools error. In that case either install [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) or run the app in a Python 3.10-3.12 virtual environment, where prebuilt wheels are more likely to be available.

> **Optional:** Install `ffmpeg` for video trimming and thumbnail generation.  
> On macOS: `brew install ffmpeg` · On Ubuntu: `sudo apt install ffmpeg`

### 3. Get a Gemini API key
Go to [Google AI Studio](https://aistudio.google.com/app/apikey) and create a free key.

### 4. Run
```bash
python gemini_multimodal_search.py
```

The app opens in your browser at `http://localhost:7860`.  
On first run, a setup screen will ask for your API key. It's stored locally in the app's own `.gemini_search/index.db` SQLite settings table.

Alternatively, set it as an environment variable:
```bash
GEMINI_API_KEY=AIza... python gemini_multimodal_search.py
```

---

## How it works

```
Your files
    │
    ▼
┌─────────────────────────────────┐
│  Read bytes  +  MIME type       │  (auto-resize images, trim video/audio)
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  google-genai SDK               │
│  client.models.embed_content()  │  → 3072-dim float32 vector
│  model: gemini-embedding-2-     │
│         preview                 │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  SQLite (./.gemini_search/      │  path + modality + embedding BLOB
│  index.db)                      │  + thumbnail path + status
└──────────────┬──────────────────┘
               │  Search time:
               ▼
┌─────────────────────────────────┐
│  Load all indexed embeddings    │
│  Cosine similarity (NumPy)      │  no separate vector DB needed
│  Return top-K ranked results    │
└─────────────────────────────────┘
```

All vector similarity is done in-memory with NumPy. No Chroma, no FAISS, no Qdrant. This scales comfortably to **5,000–10,000 items** before you'd notice any latency.

---

## Supported file types

| Modality | Extensions | API Limits |
|---|---|---|
| Image | `.png` `.jpg` `.jpeg` `.webp` `.gif` `.bmp` | Auto-resized to ≤8 MB before sending |
| Audio | `.mp3` `.wav` `.ogg` `.flac` `.m4a` `.aac` | Trimmed to first **80 seconds** |
| Video | `.mp4` `.mov` `.avi` `.mkv` `.webm` | Trimmed to first **90 seconds** |
| PDF | `.pdf` | See note below ↓ |

---

## ⚠️ Important: PDF Limitations

Enable **Embed full PDF** before embedding to split each PDF into **3-page chunks**. Each chunk gets its own embedding and is labeled with its page range in search and library results. This mode requires `pypdf`.

The older single-embedding behavior still works if full-PDF mode is disabled. In that mode, the Gemini embedding API processes up to approximately **6 pages** of a PDF per embedding call. This means:

- **Short PDFs (1–6 pages):** Work perfectly. One embedding captures the whole document.
- **Long PDFs (>6 pages):** The API silently processes only the first ~6 pages. Later content is not indexed. You may get misleading results for queries that match content deep in the document.

**Workaround for large PDFs:** Split the PDF into chunks of ≤6 pages before indexing. You can use [`pypdf`](https://pypdf.readthedocs.io/) or any PDF tool:

```python
# Split a large PDF into 6-page chunks (example with pypdf)
from pypdf import PdfReader, PdfWriter

reader = PdfReader("large_report.pdf")
chunk_size = 5  # pages per chunk

for i in range(0, len(reader.pages), chunk_size):
    writer = PdfWriter()
    for page in reader.pages[i:i+chunk_size]:
        writer.add_page(page)
    with open(f"report_chunk_{i//chunk_size+1}.pdf", "wb") as f:
        writer.write(f)
```

Then index all the chunk files. Each chunk gets its own embedding and they'll all appear in search results.

**Per-page chunking** (embedding each page as a separate entry) is on the roadmap as a built-in feature.

---

## ⚠️ Important: Large Images

Images larger than 8 MB are **automatically resized** before embedding (longest edge capped at 3072px, re-encoded as JPEG with iterative quality reduction). This is transparent — your original file is untouched, only the bytes sent to the API are compressed. You may notice slightly lower similarity scores on extremely high-resolution images.

---

## Large File Size Guide

| File Type | Safe Range | What happens above limit |
|---|---|---|
| Images | Any size | Auto-resized, no action needed |
| Audio | Any length | First 80s used, rest ignored |
| Video | Any length | First 90s used, rest ignored |
| PDF | ≤ ~6 pages | App warns you; split file manually |

---

## Data storage

All data lives in a `.gemini_search/` folder next to `gemini_multimodal_search.py`, so two copies of the app in different folders keep separate databases, thumbnails, uploads, and settings:

```
.gemini_search/
├── index.db          # SQLite: file paths, embeddings, metadata
├── thumbs/           # JPEG thumbnails (320×240) for the UI
└── uploads/          # Files uploaded directly via the browser UI
```

To completely reset: delete this folder and restart.

---

## Project structure

```
gemini_multimodal_search.py   # The entire app — ~2000 lines
├── Config & constants
├── SQLite database layer
├── Gemini embedding client
├── Media utilities (resize, trim, thumbnail)
├── Background embed worker (threaded)
├── Cosine similarity search (NumPy)
├── Flask routes (REST API)
└── Embedded HTML/CSS/JS (single-page app, ~900 lines)
```

---

## API Endpoints (for integrations)

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/stats` | DB stats (counts, size) |
| `POST` | `/api/add_files` | Register file paths `{"paths": [...]}` |
| `POST` | `/api/add_folder` | Scan folder `{"folder": "/path"}` |
| `POST` | `/api/upload_files` | Upload files via multipart form |
| `POST` | `/api/embed` | Start embed job `{"ids": [...]}` or all pending |
| `GET` | `/api/embed_status` | Poll progress `{running, total, done, errors, current}` |
| `POST` | `/api/search` | Search — form fields: `query_type`, `text`/`query_file`, `top_k`, `threshold`, `modalities` |
| `GET` | `/api/items` | List all indexed items |
| `DELETE` | `/api/delete/<id>` | Remove item from index |
| `GET` | `/thumb/<id>` | Serve thumbnail JPEG |
| `GET` | `/file/<id>` | Serve original file |
| `POST` | `/api/reindex` | Mark all items as pending |
| `POST` | `/api/clear_all` | Wipe entire index |
| `POST` | `/api/settings` | Save API key `{"api_key": "..."}` |
| `POST` | `/api/test_key` | Verify API key works |

---

## Roadmap

- [ ] Per-page PDF chunking (embed each page separately, merge results)
- [ ] Batch embedding (multiple files in one API call)
- [ ] Duplicate detection (flag near-identical embeddings)
- [ ] Export index as JSON / CSV
- [ ] Collections / tagging
- [ ] Watch folder (auto-index new files)
- [ ] EXIF metadata in search results
- [ ] Side-by-side similarity heatmap (like the Colab notebook)

---

## Requirements

```
flask>=3.0
google-genai>=1.0
numpy>=1.24
pillow>=10.0
ffmpeg  # optional, system package
python>=3.10
```

---

## License

MIT — do whatever you want with it.

---

## Acknowledgements

Built on top of [Google's `gemini-embedding-2-preview`](https://ai.google.dev/gemini-api/docs/embeddings) model and the [`google-genai` Python SDK](https://github.com/googleapis/python-genai).  
Inspired by the [Gemini Multimodal Embeddings Cookbook](https://github.com/google-gemini/cookbook).
