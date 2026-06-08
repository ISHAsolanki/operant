"""Codebase indexing — Tree-sitter chunks, embeddings, LanceDB (Module 2)."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterator

import lancedb
import numpy as np
import pyarrow as pa
from tree_sitter_languages import get_parser

MAX_FILE_SIZE = 500 * 1024
VECTOR_DIM = 768
BATCH_SIZE = 64

CHUNK_NODE_TYPES = frozenset({
    "function_definition",
    "function_declaration",
    "method_definition",
    "class_definition",
    "class_declaration",
    "arrow_function",
    "function_item",
    "method_declaration",
})

EXTENSION_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
}

IGNORED_DIRS = frozenset({
    "node_modules",
    ".git",
    "dist",
    "build",
    ".operantindex",
    ".venv",
    "__pycache__",
})

INDEXABLE_EXTENSIONS = frozenset(EXTENSION_TO_LANG.keys())


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def _detect_language(file_path: str) -> str | None:
    ext = Path(file_path).suffix.lower()
    return EXTENSION_TO_LANG.get(ext)


def _chunk_id(file: str, name: str, start_line: int) -> str:
    raw = f"{file}:{name}:{start_line}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _node_name(node, source: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node:
        return source[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="replace")
    for child in node.children:
        if child.type in ("identifier", "property_identifier", "type_identifier"):
            return source[child.start_byte : child.end_byte].decode("utf-8", errors="replace")
    return "anonymous"


def _is_top_level_or_exported(node) -> bool:
    if node.type != "arrow_function":
        return True

    current = node.parent
    while current:
        if current.type in ("export_statement", "export_declaration", "export_named_declaration"):
            return True
        if current.type in ("program", "module", "source_file"):
            return True
        current = current.parent
    return False


def extract_chunks(file_path: str, workspace_root: str | None = None) -> list[dict]:
    """Extract semantic code chunks from a file using Tree-sitter."""
    path = Path(file_path)
    if not path.is_file():
        return []

    try:
        raw = path.read_bytes()
    except OSError:
        return []

    if len(raw) > MAX_FILE_SIZE or _is_binary(raw):
        return []

    language = _detect_language(file_path)
    if not language:
        return []

    try:
        source = raw.decode("utf-8")
    except UnicodeDecodeError:
        return []

    try:
        parser = get_parser(language)
        tree = parser.parse(raw)
    except Exception:
        return []

    rel_file = file_path
    if workspace_root:
        try:
            rel_file = str(path.resolve().relative_to(Path(workspace_root).resolve()))
        except ValueError:
            rel_file = str(path)

    chunks: list[dict] = []

    def walk(node) -> None:
        if node.type in CHUNK_NODE_TYPES and _is_top_level_or_exported(node):
            text = source[node.start_byte : node.end_byte]
            chunks.append({
                "file": rel_file.replace("\\", "/"),
                "name": _node_name(node, raw),
                "type": node.type,
                "start_line": node.start_point[0] + 1,
                "end_line": node.end_point[0] + 1,
                "text": text,
                "language": language,
            })
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return chunks


class EmbeddingModel:
    """Abstracts local and OpenAI embedding backends."""

    _instances: dict[tuple[str, str], "EmbeddingModel"] = {}

    def __init__(self, provider: str = "local", model: str = "all-mpnet-base-v2"):
        self.provider = provider
        self.model = model
        self._local_model = None
        self._openai_client = None
        self._dim = VECTOR_DIM

    @classmethod
    def get(cls, provider: str = "local", model: str | None = None) -> "EmbeddingModel":
        default_model = "all-mpnet-base-v2" if provider == "local" else "text-embedding-3-small"
        model = model or default_model
        key = (provider, model)
        if key not in cls._instances:
            cls._instances[key] = cls(provider=provider, model=model)
        return cls._instances[key]

    def _load_local(self) -> None:
        if self._local_model is None:
            print("[sidecar] STATUS: downloading_model", flush=True)
            from sentence_transformers import SentenceTransformer

            self._local_model = SentenceTransformer(self.model, trust_remote_code=True)
            print("[sidecar] STATUS: model_ready", flush=True)

    def _load_openai(self) -> None:
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            results.extend(self._embed_batch_chunk(batch))
        return results

    def _embed_batch_chunk(self, texts: list[str]) -> list[list[float]]:
        if self.provider == "local":
            return self._embed_local(texts)
        if self.provider == "openai":
            return self._embed_openai(texts)
        raise ValueError(f"Unknown embedding provider: {self.provider}")

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        self._load_local()
        vectors: list[list[float]] = []
        try:
            encoded = self._local_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for vec in encoded:
                vectors.append([float(x) for x in vec[:VECTOR_DIM]])
        except Exception:
            vectors = [[] for _ in texts]

        while len(vectors) < len(texts):
            vectors.append([0.0] * VECTOR_DIM)

        fixed: list[list[float]] = []
        for i, text in enumerate(texts):
            try:
                if i < len(vectors) and len(vectors[i]) == VECTOR_DIM:
                    fixed.append(vectors[i])
                else:
                    fixed.append([0.0] * VECTOR_DIM)
            except Exception:
                fixed.append([0.0] * VECTOR_DIM)
        return fixed

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        self._load_openai()
        vectors: list[list[float]] = []
        for text in texts:
            try:
                resp = self._openai_client.embeddings.create(
                    model=self.model,
                    input=text,
                    dimensions=VECTOR_DIM,
                )
                vectors.append([float(x) for x in resp.data[0].embedding])
            except Exception:
                vectors.append([0.0] * VECTOR_DIM)
        return vectors


def _chunks_schema() -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("file", pa.string()),
        pa.field("name", pa.string()),
        pa.field("type", pa.string()),
        pa.field("start_line", pa.int32()),
        pa.field("end_line", pa.int32()),
        pa.field("text", pa.string()),
        pa.field("language", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), VECTOR_DIM)),
    ])


class GitignoreMatcher:
    """Simple .gitignore pattern matcher."""

    def __init__(self, workspace_root: str):
        self.patterns: list[str] = []
        gitignore = Path(workspace_root) / ".gitignore"
        if gitignore.is_file():
            for line in gitignore.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    self.patterns.append(line)

    def is_ignored(self, rel_path: str) -> bool:
        path = rel_path.replace("\\", "/")
        for pattern in self.patterns:
            if fnmatch(path, pattern) or fnmatch(os.path.basename(path), pattern):
                return True
            if pattern.endswith("/") and path.startswith(pattern):
                return True
        return False


class CodeIndex:
    """LanceDB-backed vector index for codebase chunks."""

    def __init__(self, workspace_root: str, embedder: EmbeddingModel | None = None):
        self.workspace_root = str(Path(workspace_root).resolve())
        self.index_dir = Path(self.workspace_root) / ".operantindex"
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.index_dir))
        self.embedder = embedder or EmbeddingModel.get("local")
        self._gitignore = GitignoreMatcher(self.workspace_root)
        self._hash_db_path = self.index_dir / "file_hashes.db"
        self._init_hash_db()
        self._ensure_table()
        self.startup_cleanup()

    def _init_hash_db(self) -> None:
        with sqlite3.connect(self._hash_db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS file_hashes "
                "(file_path TEXT PRIMARY KEY, content_hash TEXT)"
            )

    def _ensure_table(self) -> None:
        if "chunks" not in self.db.table_names():
            empty = pa.table(
                {
                    "id": pa.array([], type=pa.string()),
                    "file": pa.array([], type=pa.string()),
                    "name": pa.array([], type=pa.string()),
                    "type": pa.array([], type=pa.string()),
                    "start_line": pa.array([], type=pa.int32()),
                    "end_line": pa.array([], type=pa.int32()),
                    "text": pa.array([], type=pa.string()),
                    "language": pa.array([], type=pa.string()),
                    "vector": pa.array([], type=pa.list_(pa.float32(), VECTOR_DIM)),
                },
                schema=_chunks_schema(),
            )
            self.db.create_table("chunks", empty, schema=_chunks_schema())

    def vacuum(self) -> None:
        """Vacuum/optimize the table by cleaning up old versions and compacting files."""
        import datetime
        try:
            self.table.optimize(cleanup_older_than=datetime.timedelta(days=30))
        except Exception as exc:
            print(f"[sidecar] Vacuum failed: {exc}")

    def startup_cleanup(self) -> None:
        """Remove chunks for files no longer in the workspace, create FTS index, and run vacuum."""
        # 1. Create/Rebuild FTS index on name and text
        try:
            self.table.create_fts_index("name", replace=True)
            self.table.create_fts_index("text", replace=True)
        except Exception as exc:
            print(f"[sidecar] Failed to create FTS index on startup: {exc}")

        # 2. Startup file existence check & stale chunks deletion
        try:
            if self.table.count_rows() > 0:
                arrow_table = self.table.to_arrow()
                files = arrow_table["file"].unique().to_pylist()
                for rel_path in files:
                    full_path = Path(self.workspace_root) / rel_path
                    if not full_path.is_file():
                        self.delete_file(rel_path)
        except Exception as exc:
            print(f"[sidecar] Startup file existence check/cleanup failed: {exc}")

        # 3. Vacuum/optimize table on activation
        self.vacuum()

    @property
    def table(self):
        return self.db.open_table("chunks")

    def _file_hash(self, file_path: str) -> str:
        return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()

    def _get_stored_hash(self, rel_path: str) -> str | None:
        with sqlite3.connect(self._hash_db_path) as conn:
            row = conn.execute(
                "SELECT content_hash FROM file_hashes WHERE file_path = ?",
                (rel_path,),
            ).fetchone()
        return row[0] if row else None

    def _set_stored_hash(self, rel_path: str, content_hash: str) -> None:
        with sqlite3.connect(self._hash_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO file_hashes (file_path, content_hash) VALUES (?, ?)",
                (rel_path, content_hash),
            )

    def _should_index_path(self, path: Path) -> bool:
        if not path.is_file():
            return False
        if path.suffix.lower() not in INDEXABLE_EXTENSIONS:
            return False
        if path.suffix == ".min.js" or path.name.endswith(".min.js"):
            return False
        if any(part in IGNORED_DIRS for part in path.parts):
            return False
        try:
            rel = str(path.resolve().relative_to(self.workspace_root)).replace("\\", "/")
        except ValueError:
            return False
        if self._gitignore.is_ignored(rel):
            return False
        try:
            if path.stat().st_size > MAX_FILE_SIZE:
                return False
        except OSError:
            return False
        return True

    def _iter_workspace_files(self, root: str | None = None) -> Iterator[Path]:
        base = Path(root or self.workspace_root)
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
            for name in filenames:
                path = Path(dirpath) / name
                if self._should_index_path(path):
                    yield path

    def index_file(self, file_path: str, force: bool = False) -> int:
        """Extract, embed, and upsert chunks for a single file. Returns chunk count."""
        path = Path(file_path)
        if not path.is_absolute():
            path = Path(self.workspace_root) / path

        if not self._should_index_path(path):
            self.delete_file(str(path))
            return 0

        try:
            rel_path = str(path.resolve().relative_to(self.workspace_root)).replace("\\", "/")
        except ValueError:
            return 0

        content_hash = self._file_hash(str(path))
        if not force and self._get_stored_hash(rel_path) == content_hash:
            return 0

        self.delete_file(str(path))
        chunks = extract_chunks(str(path), self.workspace_root)
        if not chunks:
            self._set_stored_hash(rel_path, content_hash)
            return 0

        texts = [c["text"] for c in chunks]
        vectors = self.embedder.embed_batch(texts)

        records = []
        for chunk, vector in zip(chunks, vectors):
            records.append({
                "id": _chunk_id(chunk["file"], chunk["name"], chunk["start_line"]),
                "file": chunk["file"],
                "name": chunk["name"],
                "type": chunk["type"],
                "start_line": int(chunk["start_line"]),
                "end_line": int(chunk["end_line"]),
                "text": chunk["text"],
                "language": chunk["language"],
                "vector": vector,
            })

        if records:
            self.table.add(records)

        self._set_stored_hash(rel_path, content_hash)
        return len(records)

    def index_workspace(self, root: str | None = None) -> dict[str, int]:
        """Index all eligible files, skipping unchanged ones."""
        indexed = 0
        skipped = 0
        total_chunks = 0

        for path in self._iter_workspace_files(root):
            before = self._get_stored_hash(
                str(path.resolve().relative_to(self.workspace_root)).replace("\\", "/")
            )
            count = self.index_file(str(path))
            if count == 0 and before:
                skipped += 1
            else:
                indexed += 1
                total_chunks += count

        return {"files_indexed": indexed, "files_skipped": skipped, "chunks_added": total_chunks}

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Embed query and run hybrid vector + FTS search."""
        if self.table.count_rows() == 0:
            return []

        # 1. Vector ANN Search
        query_vec = self.embedder.embed_batch([query])[0]
        vector_results = (
            self.table.search(np.array(query_vec, dtype=np.float32))
            .limit(top_k)
            .to_list()
        )

        # 2. FTS Keyword Search
        fts_results = []
        try:
            fts_results = (
                self.table.search(query, query_type="fts")
                .limit(top_k)
                .to_list()
            )
        except Exception as exc:
            print(f"[sidecar] FTS search failed: {exc}")

        # Combine results by ID
        seen_ids = set()
        combined = []

        for row in vector_results:
            row_id = row["id"]
            seen_ids.add(row_id)
            combined.append({
                "id": row_id,
                "file": row["file"],
                "name": row["name"],
                "type": row["type"],
                "start_line": int(row["start_line"]),
                "end_line": int(row["end_line"]),
                "text": row["text"],
                "language": row["language"],
                "_score": float(row.get("_distance", 0.0)),
                "_fts_score": 0.0,
            })

        for row in fts_results:
            row_id = row["id"]
            if row_id in seen_ids:
                for item in combined:
                    if item["id"] == row_id:
                        item["_fts_score"] = float(row.get("_score", 0.0))
                        break
            else:
                seen_ids.add(row_id)
                combined.append({
                    "id": row_id,
                    "file": row["file"],
                    "name": row["name"],
                    "type": row["type"],
                    "start_line": int(row["start_line"]),
                    "end_line": int(row["end_line"]),
                    "text": row["text"],
                    "language": row["language"],
                    "_score": 1.0,  # Default distance score for FTS-only results
                    "_fts_score": float(row.get("_score", 0.0)),
                })

        return combined

    def delete_file(self, file_path: str) -> None:
        """Remove all chunks belonging to a file."""
        path = Path(file_path)
        if path.is_absolute():
            try:
                rel_path = str(path.resolve().relative_to(self.workspace_root)).replace("\\", "/")
            except ValueError:
                rel_path = str(path)
        else:
            rel_path = file_path.replace("\\", "/")

        safe = rel_path.replace("'", "''")
        try:
            if self.table.count_rows() > 0:
                self.table.delete(f"file = '{safe}'")
        except Exception:
            pass

        with sqlite3.connect(self._hash_db_path) as conn:
            conn.execute("DELETE FROM file_hashes WHERE file_path = ?", (rel_path,))


def build_context(
    query: str,
    index: CodeIndex,
    max_tokens: int = 8000,
    open_files: list[str] | None = None,
) -> tuple[str, list[dict]]:
    """Retrieve, re-rank, and format relevant code context for LLM prompts."""
    import re
    open_files = open_files or []
    open_set = {f.replace("\\", "/") for f in open_files}
    results = index.search(query, top_k=20)

    def score(chunk: dict) -> float:
        # Base vector distance (lower is better, so negate it)
        base = -float(chunk.get("_score", 1.0))
        
        # Add FTS BM25 score if available (higher is better)
        fts_val = float(chunk.get("_fts_score", 0.0))
        base += fts_val * 0.1
        
        file_path = chunk["file"]
        full_path = str(Path(index.workspace_root) / file_path)
        try:
            mtime = os.path.getmtime(full_path)
            import time
            age_hours = (time.time() - mtime) / 3600
            base += max(0, 2.0 - age_hours * 0.01)
        except OSError:
            pass
        if file_path in open_set:
            base += 3.0
            
        # Boost exact matches over chunk names
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        chunk_name_lower = chunk["name"].lower()
        if chunk_name_lower in query_words or query.lower() == chunk_name_lower:
            base += 5.0
            
        return base

    ranked = sorted(results, key=score, reverse=True)

    parts: list[str] = []
    used_chunks: list[dict] = []
    used_tokens = 0

    for chunk in ranked:
        text = chunk["text"]
        est = len(text) // 4
        if used_tokens + est > max_tokens:
            continue
        header = f"// {chunk['file']}:{chunk['start_line']}-{chunk['end_line']} ({chunk['name']})"
        block = f"{header}\n```{chunk.get('language', '')}\n{text}\n```"
        parts.append(block)
        used_tokens += est
        used_chunks.append({
            "file": chunk["file"],
            "name": chunk["name"],
            "lines": f"{chunk['start_line']}-{chunk['end_line']}"
        })

    return "\n\n".join(parts), used_chunks


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m sidecar.indexer <file_path>")
        sys.exit(1)

    for chunk in extract_chunks(sys.argv[1]):
        print(f"{chunk['name']} ({chunk['type']}) lines {chunk['start_line']}-{chunk['end_line']}")
