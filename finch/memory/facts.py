"""Long-term user facts manager for Finch.ai."""
from typing import Any, Dict, List, Optional, Protocol


class FactStorageProtocol(Protocol):
    """Protocol for storage engines supporting user facts."""
    def add_fact(
        self,
        fact: str,
        category: str = "general",
        source_session_id: Optional[str] = None,
        confidence: float = 1.0,
        expires_at: Optional[str] = None,
    ) -> int: ...
    def list_facts(
        self, category: Optional[str] = None, limit: int = 100, include_expired: bool = False
    ) -> List[Dict[str, Any]]: ...
    def update_fact(
        self,
        fact_id: int,
        fact: Optional[str] = None,
        category: Optional[str] = None,
        confidence: Optional[float] = None,
        expires_at: Optional[str] = None,
        touch: bool = True,
    ) -> bool: ...
    def prune_expired_facts(self) -> int: ...
    def delete_fact(self, fact_id: int) -> bool: ...
    def wipe_all_facts(self) -> int: ...
    def import_facts(self, facts: List[Dict[str, Any]]) -> int: ...


class FactsManager:
    """Manages storing, retrieving, deleting, and injecting long-term verified user facts and preferences."""

    def __init__(self, storage: Optional[FactStorageProtocol] = None):
        self.storage = storage

    def set_storage(self, storage: FactStorageProtocol) -> None:
        """Bind or update the underlying storage engine."""
        self.storage = storage

    def add_fact(
        self,
        fact: str,
        category: str = "general",
        source_session_id: Optional[str] = None,
        confidence: float = 1.0,
        expires_at: Optional[str] = None,
    ) -> int:
        """Store a verified fact in long-term memory.
        
        Args:
            fact: Fact statement.
            category: Optional classification tag (e.g. 'preference', 'tech_stack', 'project').
            source_session_id: Optional session ID where the fact was extracted.
            confidence: Confidence score (1.0 for explicit user facts).
            expires_at: Optional ISO-8601 UTC expiry timestamp.
            
        Returns:
            The integer ID of the inserted fact.
        """
        if not self.storage:
            raise RuntimeError("FactsManager has no active storage backend bound.")
        clean_fact = fact.strip()
        if not clean_fact:
            raise ValueError("Fact content cannot be empty.")
        return self.storage.add_fact(
            fact=clean_fact,
            category=category.strip() or "general",
            source_session_id=source_session_id,
            confidence=confidence,
            expires_at=expires_at,
        )

    def list_facts(
        self,
        category: Optional[str] = None,
        limit: int = 100,
        include_expired: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve verified user facts from storage."""
        if not self.storage:
            return []
        return self.storage.list_facts(
            category=category, limit=limit, include_expired=include_expired
        )

    def update_fact(
        self,
        fact_id: int,
        fact: Optional[str] = None,
        category: Optional[str] = None,
        confidence: Optional[float] = None,
        expires_at: Optional[str] = None,
        touch: bool = True,
    ) -> bool:
        """Update an existing fact by ID."""
        if not self.storage:
            return False
        return self.storage.update_fact(
            fact_id=fact_id,
            fact=fact,
            category=category,
            confidence=confidence,
            expires_at=expires_at,
            touch=touch,
        )

    def prune_expired_facts(self) -> int:
        """Delete expired temporal facts from storage."""
        if not self.storage:
            return 0
        return self.storage.prune_expired_facts()

    def delete_fact(self, fact_id: int) -> bool:
        """Remove a fact by its identifier."""
        if not self.storage:
            return False
        return self.storage.delete_fact(fact_id)

    def wipe_all_facts(self) -> int:
        """Wipe all facts from long-term memory."""
        if not self.storage:
            return 0
        return self.storage.wipe_all_facts()

    def import_facts(self, facts: List[Dict[str, Any]]) -> int:
        """Import a batch of facts into memory."""
        if not self.storage:
            return 0
        return self.storage.import_facts(facts)

    def format_facts_for_prompt(self, category: Optional[str] = None) -> str:
        """Format verified user facts into a markdown section suitable for system prompt injection."""
        facts = self.list_facts(category=category)
        if not facts:
            return ""

        lines = [
            "---",
            "### Verified User Facts & Long-Term Memory",
            "The following verified facts and preferences about the user and their environment are stored in long-term memory:",
        ]
        for f in facts:
            cat = f.get("category", "general")
            lines.append(f"- [Fact #{f['id']}] ({cat}): {f['fact']}")

        return "\n".join(lines)
