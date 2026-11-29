"""Chat message representation and multimodal attachment loading."""
import base64
import mimetypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Attachment:
    """Represents a file or image attached to a user turn."""
    kind: str  # "image", "document", or "code"
    path: str
    mime_type: str
    data_b64: Optional[str] = None
    extracted_text: Optional[str] = None
    size_bytes: int = 0

    def to_metadata(self) -> Dict[str, Any]:
        """Return lightweight metadata safe for SQLite persistence (omits raw base64)."""
        return {
            "kind": self.kind,
            "path": self.path,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
        }

    def to_payload_dict(self) -> Dict[str, Any]:
        """Serialize for provider adapters."""
        return {
            "kind": self.kind,
            "path": self.path,
            "mime_type": self.mime_type,
            "data_b64": self.data_b64,
            "extracted_text": self.extracted_text,
            "size_bytes": self.size_bytes,
        }


def load_attachment(file_path: str) -> Attachment:
    """Load an image, PDF, or text/code file into an Attachment."""
    p = Path(file_path).expanduser().resolve()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Attachment not found: {file_path}")

    size_bytes = p.stat().st_size
    ext = p.suffix.lower()
    mime_type, _ = mimetypes.guess_type(str(p))

    if ext in IMAGE_EXTENSIONS:
        raw = p.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        return Attachment(
            kind="image",
            path=str(p),
            mime_type=mime_type or f"image/{ext.lstrip('.') or 'png'}",
            data_b64=b64,
            size_bytes=size_bytes,
        )

    if ext == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PDF attachment support requires 'pypdf'. Install it with: pip install pypdf"
            ) from exc
        reader = PdfReader(str(p))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(pg.strip() for pg in pages if pg.strip())
        return Attachment(
            kind="document",
            path=str(p),
            mime_type="application/pdf",
            extracted_text=text,
            size_bytes=size_bytes,
        )

    # Fallback: UTF-8 text / code
    text = p.read_text(encoding="utf-8", errors="replace")
    kind = "code" if ext in {".py", ".js", ".ts", ".rs", ".go", ".java", ".c", ".cpp", ".sh"} else "document"
    return Attachment(
        kind=kind,
        path=str(p),
        mime_type=mime_type or "text/plain",
        extracted_text=text,
        size_bytes=size_bytes,
    )


@dataclass
class ChatMessage:
    """Represents a single conversational turn."""
    role: Role
    content: str
    thinking: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = field(default_factory=dict)
    attachments: List[Attachment] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert message to provider-compatible dictionary (role + content + optional attachments)."""
        payload: Dict[str, Any] = {
            "role": self.role.value,
            "content": self.content,
        }
        if self.attachments:
            payload["attachments"] = [a.to_payload_dict() for a in self.attachments]
        return payload

    @classmethod
    def system(cls, content: str) -> "ChatMessage":
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str, attachments: Optional[List[Attachment]] = None) -> "ChatMessage":
        return cls(role=Role.USER, content=content, attachments=list(attachments or []))

    @classmethod
    def assistant(cls, content: str, thinking: Optional[str] = None) -> "ChatMessage":
        return cls(role=Role.ASSISTANT, content=content, thinking=thinking)


# Alias for backward compatibility
Message = ChatMessage
