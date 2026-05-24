"""
Standalone document ingestion script.
Run: python ingest_docs.py
"""

import gc
import subprocess
import sys
import uuid
from pathlib import Path

print("=" * 55)
print("Manufacturing AI - Document Ingestion Script")
print("=" * 55)
print(f"Python: {sys.version}")
print()

# ── Step 1: Fix PyTorch + sentence-transformers ──────────────

print("[1/5] Setting up packages...")

# First install/verify qdrant-client and numpy
for pip_name, import_name in [("qdrant-client", "qdrant_client"), ("numpy", "numpy")]:
    try:
        __import__(import_name)
        print(f"  OK: {pip_name}")
    except ImportError:
        print(f"  Installing {pip_name}...")
        subprocess.run([sys.executable, "-m", "pip", "install", pip_name, "-q"], check=True)
        print(f"  OK: {pip_name}")

# PyTorch must be CPU-only version on Windows to avoid DLL crashes
# Check if sentence_transformers works first
print("  Checking sentence-transformers...")
result = subprocess.run(
    [sys.executable, "-c", "from sentence_transformers import SentenceTransformer; print('OK')"],
    capture_output=True, text=True, timeout=120
)

if "OK" in result.stdout:
    print("  OK: sentence-transformers")
else:
    print("  sentence-transformers not working. Installing CPU-only PyTorch...")
    print("  (This takes 2-5 minutes, please wait...)")

    # Uninstall existing torch if any
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "torch", "torchvision", "torchaudio", "-y"],
        capture_output=True
    )

    # Install CPU-only torch
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install",
         "torch", "--index-url", "https://download.pytorch.org/whl/cpu", "-q"],
        capture_output=True, text=True, timeout=600
    )
    if r.returncode != 0:
        print(f"  ERROR installing torch: {r.stderr[-500:]}")
        sys.exit(1)
    print("  OK: torch (CPU) installed")

    # Now install sentence-transformers
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "sentence-transformers", "-q"],
        capture_output=True, text=True, timeout=300
    )
    if r.returncode != 0:
        print(f"  ERROR installing sentence-transformers: {r.stderr[-500:]}")
        sys.exit(1)
    print("  OK: sentence-transformers installed")

    # Verify
    result2 = subprocess.run(
        [sys.executable, "-c", "from sentence_transformers import SentenceTransformer; print('OK')"],
        capture_output=True, text=True, timeout=120
    )
    if "OK" not in result2.stdout:
        print(f"  STILL failing: {result2.stderr[-300:]}")
        print()
        print("  Manual fix - run these then retry:")
        print("    pip install torch --index-url https://download.pytorch.org/whl/cpu")
        print("    pip install sentence-transformers")
        sys.exit(1)

print("  All packages ready.")

# ── Fix qdrant-client version to match server 1.11.3 ────────
# Your laptop has a newer client that warns about incompatibility
# Downgrade to exact matching version
_qdrant_result = subprocess.run(
    [sys.executable, "-m", "pip", "install", "qdrant-client==1.11.3", "-q"],
    capture_output=True, text=True
)
if _qdrant_result.returncode == 0:
    print("  OK: qdrant-client pinned to 1.11.3")
else:
    print("  Warning: could not pin qdrant-client (continuing anyway)")

# ── Step 2: Now import everything ────────────────────────────

print()
print("[2/5] Loading libraries...")

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
import numpy as np
from sentence_transformers import SentenceTransformer

print("  All libraries loaded.")

# ── Step 3: Find documents ───────────────────────────────────

print()
print("[3/5] Finding documents...")

script_dir = Path(__file__).resolve().parent
docs_dir = script_dir.parent / "docs" / "maintenance_docs"

print(f"  Path: {docs_dir}")

if not docs_dir.exists():
    print(f"  ERROR: Not found. Run from backend folder:")
    print(f"    cd D:\\AI_Projects\\manufacturing-ai-platform\\backend")
    sys.exit(1)

files = sorted([
    f for f in docs_dir.iterdir()
    if f.is_file() and f.suffix.lower() in {".txt", ".md", ".pdf"}
])

if not files:
    print("  ERROR: No documents found.")
    sys.exit(1)

for f in files:
    print(f"  - {f.name}")

# ── Step 4: Connect to Qdrant ────────────────────────────────

print()
print("[4/5] Connecting to Qdrant...")

COLLECTION = "manufacturing_knowledge"
EMBED_DIM  = 384

try:
    client = QdrantClient(host="localhost", port=6333, timeout=10)
    client.get_collections()
    print("  Connected.")
except Exception as e:
    print(f"  ERROR: {e}")
    print("  Fix: docker compose up must be running.")
    sys.exit(1)

existing = [c.name for c in client.get_collections().collections]
if COLLECTION not in existing:
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
    )
    print(f"  Created collection: {COLLECTION}")
else:
    info = client.get_collection(COLLECTION)
    print(f"  Collection exists: {info.points_count} vectors")
    if info.points_count > 0:
        ans = input("  Re-ingest? (y/n): ").strip().lower()
        if ans != "y":
            print("  Exiting.")
            sys.exit(0)

# ── Step 5: Embed and ingest ─────────────────────────────────

print()
print("[5/5] Loading model and ingesting...")
print("  Loading all-MiniLM-L6-v2 (30-60s first time)...")

model = SentenceTransformer("all-MiniLM-L6-v2")
print("  Model ready.")
print()

CHUNK_SIZE    = 400
CHUNK_OVERLAP = 50
total = 0


def chunk(text):
    if len(text) <= CHUNK_SIZE:
        return [text.strip()] if text.strip() else []
    parts = []
    s = 0
    while s < len(text):
        e = min(s + CHUNK_SIZE, len(text))
        if e < len(text):
            lp = text.rfind(".", s, e)
            if lp > s + CHUNK_SIZE // 2:
                e = lp + 1
        c = text[s:e].strip()
        if len(c) > 30:
            parts.append(c)
        # Always advance by at least (CHUNK_SIZE - CHUNK_OVERLAP) to prevent infinite loop
        next_s = e - CHUNK_OVERLAP
        if next_s <= s:
            next_s = s + max(1, CHUNK_SIZE - CHUNK_OVERLAP)
        s = next_s
        if len(parts) > 500:  # Safety cap
            break
    return parts


for fp in files:
    print(f"  {fp.name}")
    try:
        content = fp.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"    SKIP: {e}")
        continue

    if not content.strip():
        print("    SKIP: empty")
        continue

    chunks = chunk(content)
    print(f"    Chunks: {len(chunks)}")

    embeddings = []
    for i in range(0, len(chunks), 8):
        batch = chunks[i:i+8]
        embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        embeddings.extend(embs)
        sys.stdout.write(f"\r    Embedding: {min(i+8,len(chunks))}/{len(chunks)}")
        sys.stdout.flush()
    print()

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=emb.tolist(),
            payload={"content": c, "source": fp.name, "chunk_index": i},
        )
        for i, (c, emb) in enumerate(zip(chunks, embeddings))
    ]

    for i in range(0, len(points), 20):
        client.upsert(collection_name=COLLECTION, points=points[i:i+20])

    total += len(points)
    print(f"    Stored: {len(points)} chunks")
    gc.collect()

print()
print("=" * 55)
info = client.get_collection(COLLECTION)
print(f"DONE! Total vectors in Qdrant: {info.points_count}")
print("=" * 55)
