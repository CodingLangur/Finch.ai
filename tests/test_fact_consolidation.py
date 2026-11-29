"""Tests for automatic fact extraction, memory consolidation, and temporal expiry."""
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from finch.config import AppConfig
from finch.memory.consolidator import FactConsolidator
from finch.memory.facts import FactsManager
from finch.providers.base import BaseLLMProvider, ModelInfo, StreamChunk
from finch.storage.sqlite_archive import SQLiteArchive


class _MockConsolidationProvider(BaseLLMProvider):
    def __init__(self, responses: List[str]):
        self._responses = list(responses)
        self.calls: int = 0

    @property
    def name(self) -> str:
        return "mock"

    async def health_check(self) -> bool:
        return True

    async def list_models(self) -> List[ModelInfo]:
        return []

    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        options: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        yield StreamChunk(delta=self._responses[idx], is_done=True)


class TestFactConsolidation(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "test_facts.db")
        self.archive = SQLiteArchive(db_path=self.db_path)
        self.facts_manager = FactsManager(storage=self.archive)

    def tearDown(self) -> None:
        self.archive.close()
        self.tmpdir.cleanup()

    def test_auto_extract_defaults_to_true(self) -> None:
        cfg = AppConfig(db_path=self.db_path)
        self.assertTrue(cfg.auto_extract_facts)

    def test_temporal_expiry_filtering_and_pruning(self) -> None:
        expired_id = self.facts_manager.add_fact(
            "Dentist appointment", category="deadline", expires_at="2020-01-01T00:00:00+00:00"
        )
        valid_id = self.facts_manager.add_fact(
            "Prefers FastAPI over Flask", category="preference", expires_at=None
        )
        active = self.facts_manager.list_facts()
        self.assertEqual([f["id"] for f in active], [valid_id])

        all_facts = self.facts_manager.list_facts(include_expired=True)
        self.assertEqual({f["id"] for f in all_facts}, {expired_id, valid_id})

        pruned = self.facts_manager.prune_expired_facts()
        self.assertEqual(pruned, 1)
        self.assertEqual(len(self.facts_manager.list_facts(include_expired=True)), 1)

    async def test_consolidate_add_update_and_touch(self) -> None:
        existing_id = self.facts_manager.add_fact("User uses Flask for APIs", category="tech_stack")
        exact_id = self.facts_manager.add_fact("User prefers dark mode", category="preference")

        extract_json = json.dumps({
            "candidates": [
                {"fact": "User prefers dark mode", "category": "preference", "confidence": 0.95, "expires_at": None},
                {"fact": "User switched from Flask to FastAPI", "category": "tech_stack", "confidence": 0.9, "expires_at": None},
                {"fact": "Project uses SQLite WAL", "category": "project", "confidence": 0.85, "expires_at": None},
                {"fact": "Low confidence noise", "category": "general", "confidence": 0.3, "expires_at": None},
            ]
        })
        consolidate_json = json.dumps({
            "actions": [
                {"action": "UPDATE", "target_id": existing_id, "fact": "User uses FastAPI for APIs", "category": "tech_stack", "confidence": 0.9},
                {"action": "ADD", "target_id": None, "fact": "Project uses SQLite WAL", "category": "project", "confidence": 0.85},
            ]
        })

        provider = _MockConsolidationProvider([extract_json, consolidate_json])
        consolidator = FactConsolidator(self.facts_manager, min_confidence=0.7)

        turns = [
            {"role": "user", "content": "I switched from Flask to FastAPI and we use SQLite WAL. Also I prefer dark mode."},
            {"role": "assistant", "content": "Got it!"},
        ]
        stats = await consolidator.consolidate(turns=turns, provider=provider, model="mock", source_session_id="sess_1")

        self.assertEqual(stats["touched"], 1)
        self.assertEqual(stats["updated"], 1)
        self.assertEqual(stats["added"], 1)

        stored = {f["id"]: f for f in self.facts_manager.list_facts()}
        self.assertEqual(stored[existing_id]["fact"], "User uses FastAPI for APIs")
        self.assertIn(exact_id, stored)
        self.assertEqual(len(stored), 3)


if __name__ == "__main__":
    unittest.main()
