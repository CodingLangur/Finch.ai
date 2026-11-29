"""Tests for multimodal attachments, provider serialization, and local document RAG."""
import tempfile
import unittest
from pathlib import Path

from finch.config import AppConfig
from finch.core.assistant import AIAssistant, AssistantMode
from finch.memory.message import Attachment, ChatMessage, load_attachment
from finch.providers.gemini_provider import GeminiProvider
from finch.providers.openai_provider import OpenAICompatibleProvider
from finch.retrieval.embeddings import MockEmbedder
from finch.retrieval.indexer import DocumentIndexer, chunk_text
from finch.retrieval.search import search_documents_hybrid
from finch.storage.sqlite_archive import SQLiteArchive


class TestMultimodalAttachments(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_load_image_and_code_attachments(self) -> None:
        img_path = Path(self.tmpdir.name) / "sample.png"
        # Minimal 1x1 PNG bytes
        img_path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        img_att = load_attachment(str(img_path))
        self.assertEqual(img_att.kind, "image")
        self.assertEqual(img_att.mime_type, "image/png")
        self.assertIsNotNone(img_att.data_b64)

        py_path = Path(self.tmpdir.name) / "hello.py"
        py_path.write_text("print('hello finch')\n", encoding="utf-8")
        code_att = load_attachment(str(py_path))
        self.assertEqual(code_att.kind, "code")
        self.assertIn("hello finch", code_att.extracted_text or "")

    def test_provider_payload_conversion(self) -> None:
        att = Attachment(
            kind="image",
            path="/tmp/test.png",
            mime_type="image/png",
            data_b64="AAAA",
            size_bytes=4,
        )
        msg = ChatMessage.user("Describe this image", attachments=[att]).to_dict()

        # Gemini
        gemini = GeminiProvider(api_key="test")
        _, contents = gemini._convert_messages([msg])
        parts = contents[0]["parts"]
        self.assertEqual(parts[0], {"text": "Describe this image"})
        self.assertEqual(parts[1], {"inline_data": {"mime_type": "image/png", "data": "AAAA"}})

        # OpenAI
        openai_prov = OpenAICompatibleProvider(api_key="test")
        sanitized = openai_prov._sanitize_messages([msg])
        self.assertIsInstance(sanitized[0]["content"], list)
        self.assertEqual(sanitized[0]["content"][1]["type"], "image_url")
        self.assertEqual(
            sanitized[0]["content"][1]["image_url"]["url"],
            "data:image/png;base64,AAAA",
        )


class TestLocalDocumentRAG(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "test_rag.db")
        self.docs_dir = Path(self.tmpdir.name) / "docs"
        self.docs_dir.mkdir()
        self.personality_path = str(Path(self.tmpdir.name) / "personality.md")
        Path(self.personality_path).write_text("You are Finch.", encoding="utf-8")

        self.archive = SQLiteArchive(db_path=self.db_path, embedding_dim=768)
        self.embedder = MockEmbedder(dimension=768)

    def tearDown(self) -> None:
        self.archive.close()
        self.tmpdir.cleanup()

    def test_chunk_text_overlap(self) -> None:
        text = "\n".join(f"Line {i}: some sample content for chunking" for i in range(60))
        chunks = chunk_text(text, target_chars=500, overlap_chars=100)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(c["content"] for c in chunks))

    async def test_index_incremental_and_hybrid_search(self) -> None:
        doc1 = self.docs_dir / "architecture.md"
        doc1.write_text(
            "# Finch Architecture\nFinch uses SQLite WAL mode with Zstandard level 3 compression.\n",
            encoding="utf-8",
        )
        doc2 = self.docs_dir / "cooking.txt"
        doc2.write_text("Boil pasta for 9 minutes with salt.\n", encoding="utf-8")

        indexer = DocumentIndexer(archive=self.archive, embedder=self.embedder)
        stats1 = await indexer.index_path(str(self.docs_dir))
        self.assertEqual(stats1["indexed"], 2)
        self.assertEqual(stats1["skipped"], 0)

        # Re-indexing unchanged directory skips both
        stats2 = await indexer.index_path(str(self.docs_dir))
        self.assertEqual(stats2["indexed"], 0)
        self.assertEqual(stats2["skipped"], 2)

        # Modify doc1 -> only 1 re-indexed
        doc1.write_text(
            "# Finch Architecture\nFinch uses SQLite WAL mode, Zstandard compression, and FTS5.\n",
            encoding="utf-8",
        )
        stats3 = await indexer.index_path(str(self.docs_dir))
        self.assertEqual(stats3["indexed"], 1)
        self.assertEqual(stats3["skipped"], 1)

        hits = await search_documents_hybrid(
            query="Zstandard compression",
            limit=3,
            archive=self.archive,
            embedder=self.embedder,
        )
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].title, "architecture.md")

    async def test_agent_search_docs_tool(self) -> None:
        doc = self.docs_dir / "guide.md"
        doc.write_text("Use /resume to continue an archived session.", encoding="utf-8")

        cfg = AppConfig(db_path=self.db_path, personality_path=self.personality_path)
        assistant = AIAssistant(config=cfg, archive=self.archive, embedder=self.embedder)
        assistant.set_mode(AssistantMode.AGENT)
        try:
            await assistant.index_documents(str(self.docs_dir))
            # Verify search_docs is only in agent tools, not chat tools
            chat_tools = assistant.get_active_tools()
            assistant.set_mode(AssistantMode.CHAT)
            chat_tool_names = {t["function"]["name"] for t in (assistant.get_active_tools() or [])}
            self.assertNotIn("search_docs", chat_tool_names)

            assistant.set_mode(AssistantMode.AGENT)
            agent_tool_names = {t["function"]["name"] for t in (assistant.get_active_tools() or [])}
            self.assertIn("search_docs", agent_tool_names)

            out = await assistant.tool_dispatcher.execute("search_docs", {"query": "resume"})
            self.assertIn("guide.md", out)
            self.assertIn("/resume", out)
        finally:
            assistant.close()


if __name__ == "__main__":
    unittest.main()
