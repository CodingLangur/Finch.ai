"""Local document indexing, chunking, and embedding pipeline for Finch.ai RAG."""
import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..storage.sqlite_archive import SQLiteArchive
from .embeddings import BaseEmbedder

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
}

INDEXABLE_EXTENSIONS = {
    ".md",
    ".txt",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".rst",
    ".tex",
    ".sh",
    ".sql",
    ".html",
    ".css",
    ".pdf",
}


def chunk_text(
    text: str,
    target_chars: int = 1800,
    overlap_chars: int = 250,
) -> List[Dict[str, Any]]:
    """Split text into overlapping chunks along line boundaries."""
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= target_chars:
        return [{"content": clean, "tokens": max(1, len(clean) // 4)}]

    lines = clean.splitlines(keepends=True)
    chunks: List[Dict[str, Any]] = []
    current: List[str] = []
    current_len = 0

    for line in lines:
        if current_len + len(line) > target_chars and current:
            chunk_str = "".join(current).strip()
            if chunk_str:
                chunks.append(
                    {"content": chunk_str, "tokens": max(1, len(chunk_str) // 4)}
                )
            # Retain trailing lines up to overlap_chars
            overlap_buf: List[str] = []
            overlap_len = 0
            for prev_line in reversed(current):
                if overlap_len + len(prev_line) > overlap_chars:
                    break
                overlap_buf.insert(0, prev_line)
                overlap_len += len(prev_line)
            current = overlap_buf
            current_len = overlap_len

        current.append(line)
        current_len += len(line)

    if current:
        tail = "".join(current).strip()
        if tail:
            chunks.append({"content": tail, "tokens": max(1, len(tail) // 4)})

    return chunks


def _extract_file_text(path: Path) -> str:
    """Extract UTF-8 text or PDF text (with graceful fallback if pypdf is absent)."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PDF indexing requires 'pypdf' (pip install pypdf)."
            ) from exc
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())

    return path.read_text(encoding="utf-8", errors="replace")


class DocumentIndexer:
    """Indexes local files and directories into SQLite FTS5 and sqlite-vec."""

    def __init__(
        self,
        archive: SQLiteArchive,
        embedder: Optional[BaseEmbedder] = None,
        target_chars: int = 1800,
        overlap_chars: int = 250,
    ):
        self.archive = archive
        self.embedder = embedder
        self.target_chars = target_chars
        self.overlap_chars = overlap_chars

    def discover_files(self, target_path: str) -> List[Path]:
        """Discover indexable files under a file or directory path."""
        root = Path(target_path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Path not found: {target_path}")
        if root.is_file():
            return [root]

        files: List[Path] = []
        for item in sorted(root.rglob("*")):
            if any(part in SKIP_DIRS for part in item.parts):
                continue
            if item.is_file() and (
                item.suffix.lower() in INDEXABLE_EXTENSIONS or item.name in {"README", "LICENSE"}
            ):
                files.append(item)
        return files

    async def index_file(self, file_path: Path, force: bool = False) -> str:
        """Index a single file, skipping if unchanged. Returns 'indexed', 'skipped', or 'error'."""
        resolved = str(file_path.resolve())
        try:
            raw_bytes = file_path.read_bytes()
        except Exception:
            return "error"

        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        existing = self.archive.get_document_by_path(resolved)
        if existing and not force and existing.get("content_hash") == content_hash:
            return "skipped"

        text = _extract_file_text(file_path)
        chunks = chunk_text(
            text,
            target_chars=self.target_chars,
            overlap_chars=self.overlap_chars,
        )
        if not chunks:
            return "skipped"

        embeddings: Optional[List[List[float]]] = None
        if self.embedder is not None and self.archive.has_vec_support():
            try:
                embeddings = await self.embedder.embed_batch(
                    [c["content"] for c in chunks]
                )
            except Exception:
                embeddings = None

        self.archive.upsert_document(
            path=resolved,
            title=file_path.name,
            content_hash=content_hash,
            chunks=chunks,
            embeddings=embeddings,
            metadata={"extension": file_path.suffix.lower(), "size_bytes": len(raw_bytes)},
        )
        return "indexed"

    async def index_path(
        self,
        target_path: str,
        force: bool = False,
        progress_cb: Optional[Callable[[int, int, Path], None]] = None,
    ) -> Dict[str, int]:
        """Index a file or directory recursively."""
        files = self.discover_files(target_path)
        stats = {"total": len(files), "indexed": 0, "skipped": 0, "errors": 0}

        for idx, fpath in enumerate(files, start=1):
            if progress_cb:
                progress_cb(idx, len(files), fpath)
            try:
                status = await self.index_file(fpath, force=force)
                if status == "indexed":
                    stats["indexed"] += 1
                elif status == "skipped":
                    stats["skipped"] += 1
                else:
                    stats["errors"] += 1
            except Exception:
                stats["errors"] += 1

        return stats
