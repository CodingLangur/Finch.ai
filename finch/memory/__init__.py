"""Memory subsystem for Finch.ai: user_facts manager, personality.md parser, and sliding window buffer."""
from .facts import FactsManager
from .consolidator import FactConsolidator
from .persona import PersonaManager, DEFAULT_PERSONA_TEMPLATE, TAG_PATTERN
from .message import Attachment, Message, load_attachment
from .sliding_window import SlidingWindowBuffer

__all__ = [
    "Attachment",
    "load_attachment",
    "FactsManager",
    "FactConsolidator",
    "PersonaManager",
    "DEFAULT_PERSONA_TEMPLATE",
    "TAG_PATTERN",
    "Message",
    "SlidingWindowBuffer",
]
