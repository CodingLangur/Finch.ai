"""Tests for session resumption and branching (/resume, /fork)."""
import tempfile
import unittest
from pathlib import Path

from finch.config import AppConfig
from finch.core.assistant import AIAssistant
from finch.storage.sqlite_archive import SQLiteArchive


class TestSessionResumeAndFork(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "test_resume_fork.db")
        self.personality_path = str(Path(self.tmpdir.name) / "personality.md")
        Path(self.personality_path).write_text("You are Finch.", encoding="utf-8")

        self.config = AppConfig(
            db_path=self.db_path,
            personality_path=self.personality_path,
            window_size=4,
            compression_enabled=False,
        )
        self.assistant = AIAssistant(config=self.config)

    def tearDown(self) -> None:
        self.assistant.close()
        self.tmpdir.cleanup()

    def test_resume_session_loads_recent_turns_and_summary(self) -> None:
        sess1 = self.assistant.current_session
        for i in range(1, 7):
            self.assistant.archive.add_message(sess1.id, "user", f"User turn {i}")
            self.assistant.archive.add_message(sess1.id, "assistant", f"Assistant turn {i}")
        self.assistant.archive.update_session_summary(
            sess1.id, title="Milestones", summary="Discussed project milestones"
        )

        # Start a new session
        sess2 = self.assistant.new_session("Fresh Session")
        self.assertNotEqual(sess1.id, sess2.id)

        # Resume sess1 by prefix
        resumed = self.assistant.resume_session(sess1.id[:10])
        self.assertEqual(resumed.id, sess1.id)
        self.assertEqual(self.assistant.current_session.id, sess1.id)

        msgs = [m for m in self.assistant.memory.get_messages() if m.role.value != "system"]
        # Window size is 4: 1 summary + last 3 turns
        self.assertEqual(len(msgs), 4)
        self.assertIn("Prior Session Summary", msgs[0].content)
        self.assertIn("Discussed project milestones", msgs[0].content)
        self.assertEqual(msgs[-1].content, "Assistant turn 6")
        self.assertEqual(resumed.metadata.get("resumed_count"), 1)

    def test_fork_session_up_to_turn_preserves_original(self) -> None:
        orig = self.assistant.current_session
        self.assistant.archive.add_message(orig.id, "user", "Turn 1 user")
        self.assistant.archive.add_message(orig.id, "assistant", "Turn 2 assistant")
        self.assistant.archive.add_message(orig.id, "user", "Turn 3 user")
        self.assistant.archive.add_message(orig.id, "assistant", "Turn 4 assistant")

        forked = self.assistant.fork_session(up_to_turn=2)
        self.assertNotEqual(forked.id, orig.id)
        self.assertEqual(forked.metadata.get("parent_session_id"), orig.id)
        self.assertEqual(forked.metadata.get("forked_from_turn"), 2)

        forked_msgs = self.assistant.archive.get_messages(forked.id, include_system=False)
        self.assertEqual([m.content for m in forked_msgs], ["Turn 1 user", "Turn 2 assistant"])

        orig_msgs = self.assistant.archive.get_messages(orig.id, include_system=False)
        self.assertEqual(len(orig_msgs), 4)


if __name__ == "__main__":
    unittest.main()
