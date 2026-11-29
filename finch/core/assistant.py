import asyncio
import logging
import re
from enum import Enum
from typing import Any, AsyncGenerator, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

from .temporal import (
    TEMPORAL_PATTERN,
    TEMPORAL_TRIGGER_PATTERN,
    is_temporal_trigger,
    get_temporal_context,
    inject_temporal_context,
    extract_temporal_context,
    strip_temporal_context,
    format_prefetched_memories,
    extract_prefetched_memories,
    strip_prefetched_memories,
)

from ..config import AppConfig, config as default_config
from ..compression import ContextCompressionPipeline, CompressionStats
from ..memory import SlidingWindowBuffer, PersonaManager, FactsManager, FactConsolidator, Attachment
from ..providers.base import BaseLLMProvider, ModelInfo, StreamChunk
from ..providers.ollama_provider import OllamaProvider
from ..providers.gemini_provider import GeminiProvider
from ..providers.openai_provider import OpenAICompatibleProvider
from ..storage import (
    SQLiteArchive,
    SessionRecord,
    MessageRecord,
    SessionSummarizer,
    export_backup_bundle,
    import_backup_bundle,
    export_transcript_markdown,
    export_transcript_html,
)
from ..retrieval import (
    BaseEmbedder,
    DocumentIndexer,
    DocumentSearchResult,
    get_embedder,
    HybridSearchResult,
    SearchResult,
    SessionTranscript,
    load_session_transcript,
    search_documents_hybrid,
    search_hybrid,
    search_keyword,
)
from ..agent import (
    AGENT_ACTION_TOOLS,
    AGENT_TOOLS,
    ALL_AGENT_TOOLS,
    CHAT_TOOLS,
    FETCH_WEB_PAGE_TOOL,
    LIST_DIRECTORY_TOOL,
    LOAD_SESSION_TRANSCRIPT_TOOL,
    PYTHON_INTERPRETER_TOOL,
    READ_FILE_TOOL,
    RUN_TERMINAL_COMMAND_TOOL,
    SEARCH_DOCS_TOOL,
    SEARCH_PAST_CONVERSATIONS_TOOL,
    TOOL_CATEGORIES,
    TOOL_NAME_TO_CATEGORY,
    WEB_SEARCH_TOOL,
    WEB_TOOLS,
    WRITE_FILE_TOOL,
    ToolDispatcher,
    ToolPermissionMode,
)


class AssistantMode(str, Enum):
    CHAT = "chat"
    AGENT = "agent"

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str):
            val = value.strip().lower()
            if val in ("chat", "chatbot"):
                return cls.CHAT
            if val == "agent":
                return cls.AGENT
        return super()._missing_(value)


# Backward-compatibility alias
AssistantMode.CHATBOT = AssistantMode.CHAT


class ToolPermissionMode(str):
    """3-state tool permission mode ('off', 'ask', 'auto') with boolean evaluation support.

    Evaluates to False if 'off', and True if 'ask' or 'auto', preserving backward-compatibility
    with binary boolean checks.
    """

    OFF = "off"
    ASK = "ask"
    AUTO = "auto"

    def __bool__(self) -> bool:
        return self.lower() not in ("off", "disabled", "false", "0")


class AIAssistant:
    """Central orchestrator for local LLM chat, context compression, and future agentic flows."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        provider: Optional[BaseLLMProvider] = None,
        model: Optional[str] = None,
        archive: Optional[SQLiteArchive] = None,
        embedder: Optional[BaseEmbedder] = None,
    ):
        self.config = config or default_config
        self.embedder = embedder or get_embedder(self.config)
        if provider:
            self.provider = provider
        elif self.config.provider.lower() == "gemini":
            self.provider = GeminiProvider(
                api_key=self.config.gemini_api_key or "",
                timeout=self.config.request_timeout,
            )
        elif self.config.provider.lower() in ("openai", "openai_compatible", "compatible"):
            self.provider = OpenAICompatibleProvider(
                api_key=self.config.openai_api_key,
                base_url=self.config.openai_base_url,
                timeout=self.config.request_timeout,
                default_model=self.config.openai_default_model,
            )
        else:
            self.provider = OllamaProvider(
                base_url=self.config.ollama_host,
                timeout=self.config.request_timeout,
            )
        self.active_model = model or self.config.effective_model
        self.mode = AssistantMode(self.config.default_mode)

        # Initialize SQLite Archive & Session Logging first (needed for facts & memory)
        self.archive = archive or SQLiteArchive(
            db_path=self.config.db_path,
            embedding_dim=self.config.embedding_dim,
            compress_large_messages=getattr(self.config, "compress_message_bodies", False),
            compression_threshold_bytes=getattr(self.config, "message_compression_threshold", 1024),
        )
        self.summarizer = SessionSummarizer(archive=self.archive, provider=self.provider)

        # Initialize PersonaManager and inject combined persona + user facts as system prompt
        self.persona_manager = PersonaManager(file_path=self.config.personality_path)
        system_prompt = self.build_effective_system_prompt()

        self.memory = SlidingWindowBuffer(
            max_messages=self.config.window_size,
            system_prompt=system_prompt,
        )

        # Initialize Headroom Context Compression Pipeline
        self.compression_pipeline = ContextCompressionPipeline(
            enabled=self.config.compression_enabled,
            compress_user_messages=self.config.compress_user_messages,
            compress_system_messages=self.config.compress_system_messages,
            protect_recent=self.config.compression_protect_recent,
            min_tokens_to_compress=self.config.compression_min_tokens,
        )

        # Agent mode tool permission policy: 3-state control ('off', 'ask', 'auto')
        def _resolve_tool_mode(flag: Any) -> ToolPermissionMode:
            if isinstance(flag, str):
                v = flag.strip().lower()
                if v in ("auto", "full", "ai_control", "true", "1", "yes"):
                    return ToolPermissionMode("auto")
                if v in ("ask", "confirm", "prompt"):
                    return ToolPermissionMode("ask")
                return ToolPermissionMode("off")
            return ToolPermissionMode("auto" if bool(flag) else "off")

        self.tool_permissions: Dict[str, ToolPermissionMode] = {
            "terminal": _resolve_tool_mode(getattr(self.config, "enable_terminal_tool", True)),
            "python": _resolve_tool_mode(getattr(self.config, "enable_python_tool", True)),
            "web": _resolve_tool_mode(getattr(self.config, "enable_web_tool", False)),
            "files": _resolve_tool_mode(getattr(self.config, "enable_file_tools", True)),
        }
        self.tool_dispatcher = ToolDispatcher(self)
        self.tool_confirmation_callback = None

        self.facts_manager = FactsManager(storage=self.archive)
        self.consolidator = FactConsolidator(
            facts_manager=self.facts_manager,
            min_confidence=getattr(self.config, "fact_extraction_min_confidence", 0.7),
        )
        self._turns_since_fact_extraction: int = 0
        self._bg_fact_tasks: Set[asyncio.Task] = set()

        # Create the initial active session in SQLite
        self.current_session: SessionRecord = self.archive.create_session(
            model=self.active_model,
            mode=self.mode.value,
        )
        if system_prompt:
            self.archive.add_message(
                session_id=self.current_session.id,
                role="system",
                content=system_prompt,
            )

    def get_tool_permission_mode(self, category: str) -> str:
        """Get the current permission mode ('off', 'ask', 'auto') for a category."""
        return str(self.tool_permissions.get(category.lower(), ToolPermissionMode("off")))

    def is_tool_category_enabled(self, category: str) -> bool:
        """Check if a tool category is enabled (either 'ask' or 'auto')."""
        return self.get_tool_permission_mode(category) in ("ask", "auto")

    def set_tool_permission(self, category: str, mode: Any) -> ToolPermissionMode:
        """Set permission mode ('off', 'ask', 'auto') for a tool category."""
        cat = category.lower()
        if cat not in self.tool_permissions:
            raise ValueError(f"Unknown tool category '{category}'. Available: {list(self.tool_permissions.keys())}")

        if isinstance(mode, bool):
            normalized = "auto" if mode else "off"
        elif isinstance(mode, str):
            v = mode.strip().lower()
            if v in ("auto", "full", "ai_control", "on", "enable", "true", "1"):
                normalized = "auto"
            elif v in ("ask", "confirm", "prompt"):
                normalized = "ask"
            elif v in ("off", "disable", "disabled", "false", "0"):
                normalized = "off"
            else:
                normalized = "ask"
        else:
            normalized = "auto" if bool(mode) else "off"

        perm = ToolPermissionMode(normalized)
        self.tool_permissions[cat] = perm
        return perm

    def toggle_tool_permission(self, category: str) -> ToolPermissionMode:
        """Toggle permission for a category cycling through: off -> ask -> auto -> off."""
        cat = category.lower()
        if cat not in self.tool_permissions:
            raise ValueError(f"Unknown tool category '{category}'. Available: {list(self.tool_permissions.keys())}")

        current = str(self.tool_permissions[cat]).lower()
        cycle = {"off": "ask", "ask": "auto", "auto": "off"}
        new_mode = cycle.get(current, "ask")
        perm = ToolPermissionMode(new_mode)
        self.tool_permissions[cat] = perm
        return perm

    def get_tool_permissions(self) -> Dict[str, ToolPermissionMode]:
        """Return a copy of the current tool permissions dict."""
        return dict(self.tool_permissions)

    def get_tool_category(self, tool_name: str) -> str:
        """Return the category name for a given tool."""
        return TOOL_NAME_TO_CATEGORY.get(tool_name, "other")

    def get_active_tools(self, enable_tools: bool = True) -> Optional[List[Dict[str, Any]]]:
        """Resolve active tool definitions based on mode and enabled category toggles."""
        if not enable_tools:
            return None

        if self.mode == AssistantMode.CHAT:
            return list(CHAT_TOOLS)

        # In Agent Mode: dynamically assemble enabled tool categories
        tools: List[Dict[str, Any]] = list(CHAT_TOOLS)
        if self.is_tool_category_enabled("terminal"):
            tools.append(RUN_TERMINAL_COMMAND_TOOL)
        if self.is_tool_category_enabled("python"):
            tools.append(PYTHON_INTERPRETER_TOOL)
        if self.is_tool_category_enabled("web"):
            tools.extend(WEB_TOOLS)
        if self.is_tool_category_enabled("files"):
            tools.extend([READ_FILE_TOOL, WRITE_FILE_TOOL, LIST_DIRECTORY_TOOL, SEARCH_DOCS_TOOL])
        return tools

    def build_effective_system_prompt(self, include_temporal: bool = False) -> str:
        """Compose the complete system prompt including persona guidelines and user memory facts."""
        base_prompt = self.persona_manager.build_system_prompt()
        if hasattr(self, "archive") and hasattr(self.archive, "list_facts"):
            facts = self.archive.list_facts()
            if facts:
                facts_lines = [
                    "\n\n---\n### Verified User Facts & Long-Term Memory",
                    "The following verified facts and preferences about the user and their environment are stored in long-term memory:",
                ]
                for f in facts:
                    cat = f.get("category", "general")
                    facts_lines.append(f"- [Fact #{f['id']}] ({cat}): {f['fact']}")
                base_prompt = base_prompt + "\n" + "\n".join(facts_lines)
        if include_temporal:
            return inject_temporal_context(base_prompt)
        return base_prompt

    def build_messages_payload(
        self,
        prefetched_context: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Construct the provider message payload with dynamic runtime temporal injection.

        Retrieves conversation turns from sliding-window memory, dynamically computes
        the current local time/weekday/timezone, and appends the [Temporal Context] block
        (along with any optional zero-turn prefetched memory block) to the active system prompt
        (or prepends a system turn if missing).

        Evaluated per request turn at runtime to prevent stale timestamp caching.
        """
        payload = [dict(msg) for msg in self.memory.to_provider_payload()]
        temporal_context = get_temporal_context()

        if payload and payload[0].get("role") == "system":
            base_content = payload[0].get("content", "")
            system_content = inject_temporal_context(base_content, temporal_context)
            if prefetched_context:
                system_content = f"{system_content}\n\n{prefetched_context.strip()}"
            payload[0]["content"] = system_content
        else:
            full_system = temporal_context
            if prefetched_context:
                full_system = f"{full_system}\n\n{prefetched_context.strip()}"
            payload.insert(0, {
                "role": "system",
                "content": full_system,
            })

        return payload

    async def prefetch_temporal_memories(
        self,
        user_prompt: str,
        limit: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Perform zero-turn implicit memory prefetch using hybrid search and user facts.

        Triggered when incoming user prompt matches planning/scheduling temporal patterns.
        Queries SQLite archive (conversations.db) via hybrid search and user facts,
        formats the results into a bounded markdown block, and applies token guardrails.

        Args:
            user_prompt: Incoming user text.
            limit: Maximum past conversation sessions to retrieve (default from config: 3).
            max_tokens: Maximum token budget for the formatted injection block (default from config: 350).

        Returns:
            Formatted context injection string or None if no relevant memories found.
        """
        if not user_prompt or not is_temporal_trigger(user_prompt):
            return None

        effective_limit = limit if limit is not None else getattr(self.config, "prefetch_limit", 3)
        effective_max_tokens = max_tokens if max_tokens is not None else getattr(self.config, "prefetch_max_tokens", 350)

        # 1. Execute hybrid search against SQLite archive (conversations.db)
        past_sessions: List[Any] = []
        try:
            current_id = getattr(self.current_session, "id", None)
            results = await search_hybrid(
                query=user_prompt,
                limit=effective_limit + 3,
                archive=self.archive,
                embedder=self.embedder,
            )
            past_sessions = [r for r in results if r.session_id != current_id][:effective_limit]

            # If conversational query yielded no past sessions, clean conversational noise/stopwords for FTS5
            if not past_sessions:
                STOPWORDS = {
                    "what", "was", "is", "are", "were", "my", "our", "the", "a", "an",
                    "for", "to", "in", "on", "of", "and", "or", "do", "can", "could",
                    "would", "we", "i", "you", "me", "please", "tell", "show", "check", "about",
                    "have", "coming", "up", "any", "some",
                }
                tokens = [w for w in re.findall(r"\b[A-Za-z0-9_]+\b", user_prompt.lower()) if w not in STOPWORDS]
                if tokens:
                    cleaned_query = " ".join(tokens)
                    results2 = await search_hybrid(
                        query=cleaned_query,
                        limit=effective_limit + 3,
                        archive=self.archive,
                        embedder=self.embedder,
                    )
                    past_sessions = [r for r in results2 if r.session_id != current_id][:effective_limit]

                # If still empty, search with matched temporal trigger keywords or deadline/schedule synonyms
                if not past_sessions:
                    trigger_matches = [m.group(0) for m in TEMPORAL_PATTERN.finditer(user_prompt)]
                    prompt_lower = user_prompt.lower()
                    synonym_queries = []
                    if any(w in prompt_lower for w in ("deadline", "deadlines", "due", "submission")):
                        synonym_queries.extend(["deadline", "submission", "due", "assignment", "report"])
                    if any(w in prompt_lower for w in ("schedule", "calendar", "agenda", "plan", "appointment")):
                        synonym_queries.extend(["schedule", "meeting", "plan", "calendar", "agenda"])

                    candidate_queries = []
                    if trigger_matches:
                        candidate_queries.append(" ".join(trigger_matches))
                    candidate_queries.extend(synonym_queries)

                    for cq in candidate_queries:
                        results3 = await search_hybrid(
                            query=cq,
                            limit=effective_limit + 3,
                            archive=self.archive,
                            embedder=self.embedder,
                        )
                        past_sessions = [r for r in results3 if r.session_id != current_id][:effective_limit]
                        if past_sessions:
                            break
        except Exception as e:
            logger.debug("Implicit hybrid search failed during prefetch: %s", e)
            past_sessions = []

        # 2. Query user_facts for relevant facts matching user prompt or planning categories
        matching_facts: List[Dict[str, Any]] = []
        if hasattr(self, "archive") and hasattr(self.archive, "list_facts"):
            try:
                facts = self.archive.list_facts()
                if facts:
                    seen_facts = set()
                    query_terms = set(re.findall(r"\w{3,}", user_prompt.lower()))
                    planning_categories = {
                        "schedule", "routine", "goal", "plan", "preference",
                        "deadline", "deadlines", "assignment", "todo", "milestone", "submission",
                    }
                    planning_keywords = (
                        "deadline", "submission", "due", "schedule", "assignment",
                        "report", "milestone", "exam", "meeting", "agenda",
                    )
                    for f in facts:
                        f_text = f.get("fact", "").strip()
                        f_cat = f.get("category", "").lower()
                        if f_text in seen_facts:
                            continue
                        if (
                            any(term in f_text.lower() for term in query_terms)
                            or f_cat in planning_categories
                            or any(term in f_text.lower() for term in planning_keywords)
                        ):
                            seen_facts.add(f_text)
                            matching_facts.append(f)
                            if len(matching_facts) >= 3:
                                break
            except Exception as e:
                logger.debug("Fact retrieval failed during prefetch: %s", e)

        # 3. Format and apply token guardrail limits
        return format_prefetched_memories(
            past_sessions=past_sessions,
            user_facts=matching_facts,
            max_tokens=effective_max_tokens,
        )

    def refresh_system_prompt(self) -> str:
        """Re-synthesize system prompt with persona and facts, and update sliding-window memory."""
        prompt = self.build_effective_system_prompt()
        self.memory.set_system_prompt(prompt)
        return prompt

    def reload_persona(self) -> str:
        """Reload personality.md from disk and refresh the pinned system prompt with user facts."""
        content = self.persona_manager.load_persona()
        self.refresh_system_prompt()
        return content

    def add_user_fact(self, fact: str, category: str = "general") -> int:
        """Store a verified user fact in long-term memory and refresh system prompt."""
        fact_id = self.archive.add_fact(fact=fact, category=category)
        self.refresh_system_prompt()
        return fact_id

    def list_user_facts(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve stored user facts from long-term memory."""
        return self.archive.list_facts(category=category)

    def delete_user_fact(self, fact_id: int) -> bool:
        """Delete a user fact by ID and refresh system prompt."""
        deleted = self.archive.delete_fact(fact_id)
        if deleted:
            self.refresh_system_prompt()
        return deleted

    def wipe_user_facts(self) -> int:
        """Wipe all user facts from long-term memory and refresh system prompt."""
        count = self.archive.wipe_all_facts()
        self.refresh_system_prompt()
        return count

    def prune_facts(self) -> int:
        """Delete expired temporal facts and refresh system prompt if any were removed."""
        count = self.facts_manager.prune_expired_facts()
        if count > 0:
            self.refresh_system_prompt()
        return count

    async def consolidate_facts(
        self, session_id: Optional[str] = None, recent_turns: int = 8
    ) -> Dict[str, int]:
        """Extract durable facts from recent session turns and consolidate into memory."""
        target_id = session_id or self.current_session.id
        msgs = self.archive.get_messages(target_id, include_system=False)
        turns = [
            {"role": m.role, "content": m.content}
            for m in msgs[-recent_turns:]
            if m.role in ("user", "assistant")
        ]
        stats = await self.consolidator.consolidate(
            turns=turns,
            provider=self.provider,
            model=self.active_model,
            source_session_id=target_id,
        )
        if stats.get("added", 0) or stats.get("updated", 0) or stats.get("pruned", 0):
            self.refresh_system_prompt()
        return stats

    async def _background_consolidate(self, session_id: str) -> None:
        """Run background fact extraction without interrupting the user."""
        try:
            await self.consolidate_facts(session_id=session_id)
        except Exception as e:
            logger.debug("Background fact consolidation skipped: %s", e)

    def export_transcript_markdown(
        self, session_id: Optional[str] = None, output_path: Optional[str] = None
    ) -> str:
        """Export session transcript to a GitHub-flavored Markdown file."""
        target_id = session_id or self.current_session.id
        return export_transcript_markdown(
            archive=self.archive,
            session_id=target_id,
            output_path=output_path,
        )

    def export_transcript_html(
        self, session_id: Optional[str] = None, output_path: Optional[str] = None
    ) -> str:
        """Export session transcript to a standalone, responsive HTML file."""
        target_id = session_id or self.current_session.id
        return export_transcript_html(
            archive=self.archive,
            session_id=target_id,
            output_path=output_path,
        )

    def set_mode(self, mode: AssistantMode | str) -> AssistantMode:
        """Switch between Chat and Agent modes."""
        if isinstance(mode, str):
            self.mode = AssistantMode(mode)
        else:
            self.mode = mode
        try:
            self.archive.update_session_mode(self.current_session.id, self.mode.value)
        except Exception:
            pass
        return self.mode

    def toggle_mode(self) -> AssistantMode:
        """Toggle between Chat and Agent modes."""
        if self.mode == AssistantMode.AGENT:
            return self.set_mode(AssistantMode.CHAT)
        else:
            return self.set_mode(AssistantMode.AGENT)

    def _format_tool_notice(self, tool_name: str, tool_args: Any) -> str:
        """Format a human-readable argument preview for tool execution notices."""
        if not isinstance(tool_args, dict):
            return ""
        if "query" in tool_args:
            return f": '{tool_args['query']}'"
        if "session_id" in tool_args:
            return f": session='{tool_args['session_id']}'"
        if "command" in tool_args:
            cmd = str(tool_args["command"]).strip()
            if len(cmd) > 30:
                cmd = cmd[:27] + "..."
            return f": '{cmd}'"
        if "file_path" in tool_args:
            return f": '{tool_args['file_path']}'"
        if "directory_path" in tool_args:
            return f": '{tool_args['directory_path']}'"
        if "url" in tool_args:
            u = str(tool_args["url"]).strip()
            if len(u) > 35:
                u = u[:32] + "..."
            return f": '{u}'"
        if "code" in tool_args:
            first_line = str(tool_args["code"]).strip().splitlines()[0] if tool_args["code"] else ""
            if len(first_line) > 30:
                first_line = first_line[:27] + "..."
            return f": {first_line}"
        return ""

    def set_model(self, model_name: str) -> None:
        """Switch the active generation model."""
        self.active_model = model_name.strip()

    def set_request_timeout(self, timeout: float) -> float:
        """Update the active LLM request timeout in seconds."""
        timeout_val = max(5.0, float(timeout))
        self.config.request_timeout = timeout_val
        if hasattr(self.provider, "timeout"):
            self.provider.timeout = timeout_val
        if hasattr(self, "summarizer") and hasattr(self.summarizer, "provider") and hasattr(self.summarizer.provider, "timeout"):
            self.summarizer.provider.timeout = timeout_val
        return timeout_val

    def switch_provider(
        self,
        provider_name: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Dynamically switch the active LLM provider.

        Args:
            provider_name: 'ollama' or 'gemini' (or 'openai', 'openai_compatible')
            api_key: Optional API key override
            base_url: Optional endpoint URL override
            model: Optional model to activate after switching

        Returns:
            (success: bool, message: str)
        """
        prov_key = provider_name.strip().lower()
        if prov_key == "gemini":
            key_to_use = api_key or self.config.gemini_api_key
            if not key_to_use:
                return False, "Gemini API key is required. Run: /provider gemini <api_key>"
            self.config.gemini_api_key = key_to_use
            self.config.provider = "gemini"
            self.provider = GeminiProvider(
                api_key=key_to_use,
                timeout=self.config.request_timeout,
            )
            self.summarizer.provider = self.provider

            if model:
                self.active_model = model.strip()
            elif not self.active_model.lower().startswith("gemini"):
                self.active_model = self.config.gemini_default_model or "gemini-2.5-flash"

            return True, f"Switched to Google Gemini (Active Model: {self.active_model})"

        elif prov_key == "ollama":
            if base_url:
                self.config.ollama_host = base_url.strip()
            self.config.provider = "ollama"
            self.provider = OllamaProvider(
                base_url=self.config.ollama_host,
                timeout=self.config.request_timeout,
            )
            self.summarizer.provider = self.provider

            if model:
                self.active_model = model.strip()
            elif any(k in self.active_model.lower() for k in ("gemini", "gpt")):
                import os
                self.active_model = os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.2:latest")

            return True, f"Switched to Ollama (Active Model: {self.active_model})"

        elif prov_key in ("openai", "openai_compatible", "compatible"):
            key_to_use = api_key or self.config.openai_api_key
            url_to_use = base_url or self.config.openai_base_url
            self.config.provider = "openai"
            if key_to_use:
                self.config.openai_api_key = key_to_use
            if url_to_use:
                self.config.openai_base_url = url_to_use
            self.provider = OpenAICompatibleProvider(
                api_key=key_to_use,
                base_url=url_to_use,
                timeout=self.config.request_timeout,
                default_model=self.config.openai_default_model,
            )
            self.summarizer.provider = self.provider

            if model:
                self.active_model = model.strip()
            elif any(k in self.active_model.lower() for k in ("gemini", "llama", "gemma")):
                self.active_model = self.config.openai_default_model or "gpt-4o-mini"
            elif not self.active_model:
                self.active_model = self.config.openai_default_model or "gpt-4o-mini"

            return True, f"Switched to OpenAI-compatible provider (Active Model: {self.active_model})"

        else:
            return False, f"Unknown provider '{provider_name}'. Supported: ollama, gemini, openai"

    def clear_history(self) -> None:
        """Reset conversation memory while preserving system prompt."""
        self.memory.clear(keep_system=True)

    def wipe_persona(self) -> str:
        """Reset personality.md back to default template and refresh in-memory system prompt."""
        content = self.persona_manager.wipe_persona()
        new_system_prompt = self.persona_manager.build_system_prompt()
        self.memory.set_system_prompt(new_system_prompt)
        return content

    def wipe_conversation(self, all_sessions: bool = False) -> Dict[str, Any]:
        """Wipe conversation history.

        Args:
            all_sessions: If True, wipes all sessions and messages across the entire database.
                          If False, wipes only the messages of the current active session.
        """
        self.clear_history()
        if all_sessions:
            stats = self.archive.wipe_all_conversations()
            self.new_session(title="Fresh Session")
            return {"all_sessions": True, **stats}
        else:
            wiped_count = self.archive.wipe_session_messages(self.current_session.id)
            return {
                "all_sessions": False,
                "session_id": self.current_session.id,
                "messages_wiped": wiped_count,
            }

    def wipe_current_conversation(self) -> Dict[str, Any]:
        """Wipe messages from the current active session in SQLite and clear memory buffer."""
        return self.wipe_conversation(all_sessions=False)

    def wipe_all_conversations(self) -> Dict[str, Any]:
        """Wipe all sessions and messages across the entire SQLite database and start a fresh session."""
        return self.wipe_conversation(all_sessions=True)

    def export_backup(self, output_path: Optional[str] = None) -> str:
        """Export conversation data and personality.md into a zip backup bundle."""
        backup_dir = getattr(self.config, "backup_dir", "backups")
        return export_backup_bundle(
            archive=self.archive,
            personality_path=self.config.personality_path,
            output_path=output_path,
            backup_dir=backup_dir,
        )

    def import_backup(self, backup_path: str, mode: str = "replace") -> Dict[str, Any]:
        """Restore conversation data and personality.md from a zip backup bundle."""
        result = import_backup_bundle(
            archive=self.archive,
            personality_path=self.config.personality_path,
            backup_path=backup_path,
            mode=mode,
        )
        self.reload_persona()
        if mode == "replace":
            recent = self.archive.list_sessions(limit=1)
            if recent:
                self.current_session = recent[0]
            else:
                self.new_session(title="Restored Session")
        self.clear_history()
        return result

    async def adapt_persona(
        self, session_ids: Optional[List[str]] = None, lookback_sessions: int = 5
    ) -> Tuple[bool, str]:
        """Analyze recent conversation summaries and adapt personality.md to user preferences."""
        if session_ids:
            sessions = [
                s for sid in session_ids
                if (s := self.archive.get_session(sid)) is not None
            ]
        else:
            sessions = self.archive.list_sessions(limit=lookback_sessions)

        if not sessions:
            return False, "No sessions found in the archive to adapt from."

        summaries_data: List[Dict[str, str]] = []
        for s in sessions:
            title = s.title
            summary = s.summary
            if not summary:
                msgs = self.archive.get_messages(s.id, include_system=False)
                if any(m.role.lower() == "user" for m in msgs):
                    try:
                        title, summary = await self.summarize_session(s.id)
                    except Exception:
                        summary = None
            if summary:
                summaries_data.append({"title": title, "summary": summary})

        if not summaries_data:
            msgs = self.archive.get_messages(self.current_session.id, include_system=False)
            user_msgs = [m for m in msgs if m.role.lower() == "user"]
            if user_msgs:
                sample = "\n".join(f"{m.role}: {m.content[:200]}" for m in msgs[-6:])
                summaries_data.append({"title": "Current Session Context", "summary": sample})
            else:
                return False, "No conversational interactions with user turns found to adapt persona."

        current_persona = self.persona_manager.load_persona()
        prompt = self.persona_manager.build_adaptation_prompt(current_persona, summaries_data)

        messages_payload = [
            {
                "role": "system",
                "content": (
                    "You are an AI persona adaptation specialist. Analyze conversation history and refine "
                    "personality.md to better match the user's communication style, interests, and domain preferences. "
                    "Ensure you emit the complete updated persona inside <personality_update>...</personality_update> tags."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        accumulated: List[str] = []
        try:
            async for chunk in self.provider.stream_chat(
                messages=messages_payload,
                model=self.active_model,
                tools=None,
            ):
                if chunk.delta:
                    accumulated.append(chunk.delta)
        except Exception as e:
            return False, f"LLM provider error during persona adaptation: {e}"

        raw_response = "".join(accumulated).strip()
        clean_text, updated, new_content = self.persona_manager.process_response(raw_response)

        if updated and new_content:
            self.reload_persona()
            return True, "Persona successfully adapted to user interactions and updated on disk!"

        if "# Assistant Persona" in raw_response:
            self.persona_manager.save_persona(raw_response)
            self.reload_persona()
            return True, "Persona updated from model markdown output."

        return False, "Model did not produce an updated persona inside <personality_update> tags."

    async def list_available_models(
        self, provider_name: Optional[str] = None
    ) -> List[ModelInfo]:
        """Query available models from the active or specified provider."""
        if not provider_name or provider_name.strip().lower() in (
            "current",
            "active",
            self.provider.name.lower(),
        ):
            return await self.provider.list_models()

        prov_key = provider_name.strip().lower()
        if prov_key == "gemini":
            if not self.config.gemini_api_key:
                raise RuntimeError(
                    "Gemini API key is not configured. Provide it via: /provider gemini <api_key>"
                )
            prov = GeminiProvider(
                api_key=self.config.gemini_api_key,
                timeout=self.config.request_timeout,
            )
            return await prov.list_models()

        elif prov_key == "ollama":
            prov = OllamaProvider(
                base_url=self.config.ollama_host,
                timeout=self.config.request_timeout,
            )
            return await prov.list_models()

        elif prov_key in ("openai", "openai_compatible", "compatible"):
            prov = (
                self.provider
                if self.provider.name in ("OpenAI-Compatible", "OpenAI")
                else OpenAICompatibleProvider(
                    api_key=self.config.openai_api_key,
                    base_url=self.config.openai_base_url,
                    timeout=self.config.request_timeout,
                    default_model=self.config.openai_default_model,
                )
            )
            return await prov.list_models()

        else:
            raise ValueError(f"Unknown provider '{provider_name}'. Supported: ollama, gemini, openai")

    async def list_models_all_providers(self) -> Dict[str, Dict[str, Any]]:
        """Fetch models across all configured providers concurrently."""
        results: Dict[str, Dict[str, Any]] = {}

        # 1. Ollama
        try:
            ollama_prov = (
                self.provider
                if self.provider.name == "Ollama"
                else OllamaProvider(base_url=self.config.ollama_host, timeout=5.0)
            )
            ollama_models = await ollama_prov.list_models()
            results["Ollama"] = {
                "models": ollama_models,
                "error": None,
                "active": self.provider.name == "Ollama",
                "endpoint": self.config.ollama_host,
            }
        except Exception as e:
            results["Ollama"] = {
                "models": [],
                "error": str(e),
                "active": self.provider.name == "Ollama",
                "endpoint": self.config.ollama_host,
            }

        # 2. Gemini
        try:
            if not self.config.gemini_api_key:
                results["Gemini"] = {
                    "models": [],
                    "error": "API key not configured",
                    "active": self.provider.name == "Gemini",
                    "endpoint": "generativelanguage.googleapis.com",
                }
            else:
                gemini_prov = (
                    self.provider
                    if self.provider.name == "Gemini"
                    else GeminiProvider(api_key=self.config.gemini_api_key, timeout=10.0)
                )
                gemini_models = await gemini_prov.list_models()
                results["Gemini"] = {
                    "models": gemini_models,
                    "error": None,
                    "active": self.provider.name == "Gemini",
                    "endpoint": "generativelanguage.googleapis.com",
                }
        except Exception as e:
            results["Gemini"] = {
                "models": [],
                "error": str(e),
                "active": self.provider.name == "Gemini",
                "endpoint": "generativelanguage.googleapis.com",
            }

        # 3. OpenAI-Compatible
        try:
            is_openai_active = self.provider.name in ("OpenAI-Compatible", "OpenAI")
            has_key = bool(self.config.openai_api_key)
            base_url = self.config.openai_base_url or "https://api.openai.com/v1"
            is_local = any(h in base_url for h in ("localhost", "127.0.0.1", "0.0.0.0"))

            if not has_key and not is_local and "api.openai.com" in base_url:
                results["OpenAI-Compatible"] = {
                    "models": [],
                    "error": "API key not configured",
                    "active": is_openai_active,
                    "endpoint": base_url,
                }
            else:
                openai_prov = (
                    self.provider
                    if is_openai_active
                    else OpenAICompatibleProvider(
                        api_key=self.config.openai_api_key,
                        base_url=base_url,
                        timeout=10.0,
                        default_model=self.config.openai_default_model,
                    )
                )
                openai_models = await openai_prov.list_models()
                results["OpenAI-Compatible"] = {
                    "models": openai_models,
                    "error": None,
                    "active": is_openai_active,
                    "endpoint": base_url,
                }
        except Exception as e:
            results["OpenAI-Compatible"] = {
                "models": [],
                "error": str(e),
                "active": self.provider.name in ("OpenAI-Compatible", "OpenAI"),
                "endpoint": self.config.openai_base_url or "https://api.openai.com/v1",
            }

        return results

    async def verify_provider_health(self) -> bool:
        """Check provider connectivity."""
        return await self.provider.health_check()

    async def chat_stream(
        self,
        user_input: str,
        enable_tools: bool = True,
        max_turns: Optional[int] = None,
        prefetched_context: Optional[str] = None,
        attachments: Optional[List[Attachment]] = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Process user input, stream model response, execute tools, and persist turn.
        
        In Chat mode: Restricts tools strictly to memory retrieval and enforces a single retrieval cycle.
        In Agent mode: Executes sequential tool calls in a multi-turn while loop until completion.
        """
        effective_input = user_input
        image_attachments: List[Attachment] = []
        if attachments:
            from pathlib import Path

            text_blocks: List[str] = []
            for att in attachments:
                if att.kind == "image":
                    image_attachments.append(att)
                elif att.extracted_text is not None:
                    fname = Path(att.path).name
                    text_blocks.append(f"[Attached file: {fname}]\n```\n{att.extracted_text}\n```")
            if text_blocks:
                effective_input = f"{user_input}\n\n" + "\n\n".join(text_blocks)

        # 1. Add user message to sliding-window memory and persist to SQLite
        self.memory.add_user_message(effective_input, attachments=image_attachments or None)
        user_msg_meta = (
            {"attachments": [a.to_metadata() for a in attachments]}
            if attachments
            else None
        )
        user_msg_id = self.archive.add_message(
            session_id=self.current_session.id,
            role="user",
            content=effective_input,
            metadata=user_msg_meta,
        )

        # 2. Zero-Turn Implicit Memory Prefetch: if triggered and not pre-supplied
        if prefetched_context is None and getattr(self.config, "prefetch_enabled", True):
            if is_temporal_trigger(user_input):
                prefetched_context = await self.prefetch_temporal_memories(user_input)

        # 3. Build provider message payload with dynamic runtime temporal context and prefetch
        messages_payload = self.build_messages_payload(prefetched_context=prefetched_context)

        # 4. Compress messages via Headroom pipeline before sending to LLM
        effective_payload, compression_stats = self.compression_pipeline.compress_messages(
            messages=messages_payload,
            model=self.active_model,
        )

        # 4. Determine execution flow based on mode
        is_agent_mode = self.mode == AssistantMode.AGENT
        accumulated_tool_calls: List[Dict[str, Any]] = []
        all_tools_executed: List[str] = []
        final_content: str = ""
        final_thinking: Optional[str] = None
        last_chunk: Optional[StreamChunk] = None
        total_eval_tokens = 0
        agent_turns = 1
        effective_max_turns = max_turns if max_turns is not None else getattr(self.config, "agent_max_turns", 10)

        try:
            if not is_agent_mode:
                # =========================================================================
                # CHAT MODE: Strict Single-Hop Retrieval Cycle
                # User Query -> LLM Tool Call -> DB Fetch -> Final Answer
                # =========================================================================
                active_tools = CHAT_TOOLS if enable_tools else None
                pass1_content: List[str] = []
                pass1_thinking: List[str] = []
                pass1_tool_calls: List[Dict[str, Any]] = []
                pass1_last_chunk: Optional[StreamChunk] = None

                async for chunk in self.provider.stream_chat(
                    messages=effective_payload,
                    model=self.active_model,
                    tools=active_tools,
                ):
                    if chunk.delta:
                        pass1_content.append(chunk.delta)
                    if chunk.thinking_delta:
                        pass1_thinking.append(chunk.thinking_delta)
                    if chunk.tool_calls:
                        pass1_tool_calls.extend(chunk.tool_calls)

                    pass1_last_chunk = chunk

                    # Stream out real-time thinking and text as long as no tool calls are triggered
                    if not pass1_tool_calls:
                        if chunk.is_done:
                            chunk.compression_stats = compression_stats
                        yield chunk

                if pass1_last_chunk and pass1_last_chunk.stats:
                    total_eval_tokens += pass1_last_chunk.stats.eval_count

                if pass1_tool_calls:
                    accumulated_tool_calls.extend(pass1_tool_calls)
                    first_tool = pass1_tool_calls[0].get("function", {})
                    tool_name = first_tool.get("name", "tool")
                    tool_args = first_tool.get("arguments", {})
                    arg_desc = self._format_tool_notice(tool_name, tool_args)

                    notice_text = f"Accessing conversation archive via {tool_name}{arg_desc}..."
                    yield StreamChunk(
                        tool_calls=pass1_tool_calls,
                        tool_call_notice=notice_text,
                    )

                    # Execute requested tools via ToolDispatcher
                    tool_results: List[Dict[str, Any]] = []
                    for tc in pass1_tool_calls:
                        fn_name = tc.get("function", {}).get("name", "")
                        fn_args = tc.get("function", {}).get("arguments", {})
                        all_tools_executed.append(fn_name)
                        output = await self.tool_dispatcher.execute(fn_name, fn_args)
                        tool_results.append({
                            "name": fn_name,
                            "output": output,
                            "id": tc.get("id"),
                        })

                    # Build Pass 2 message payload
                    pass2_messages = list(effective_payload)
                    assistant_msg = {
                        "role": "assistant",
                        "content": "".join(pass1_content) or "",
                        "tool_calls": pass1_tool_calls,
                    }
                    pass2_messages.append(assistant_msg)

                    for tr in tool_results:
                        tool_msg: Dict[str, Any] = {
                            "role": "tool",
                            "name": tr["name"],
                            "content": tr["output"],
                        }
                        if tr.get("id"):
                            tool_msg["tool_call_id"] = tr["id"]
                        pass2_messages.append(tool_msg)

                    # Pass 2: Stream final answer with tools=None (strict single-hop enforcement)
                    pass2_content: List[str] = []
                    pass2_thinking: List[str] = []
                    pass2_last_chunk: Optional[StreamChunk] = None

                    async for chunk in self.provider.stream_chat(
                        messages=pass2_messages,
                        model=self.active_model,
                        tools=None,
                    ):
                        if chunk.delta:
                            pass2_content.append(chunk.delta)
                        if chunk.thinking_delta:
                            pass2_thinking.append(chunk.thinking_delta)

                        if chunk.is_done:
                            chunk.compression_stats = compression_stats

                        pass2_last_chunk = chunk
                        yield chunk

                    if pass2_last_chunk and pass2_last_chunk.stats:
                        total_eval_tokens += pass2_last_chunk.stats.eval_count

                    final_content = "".join(pass2_content).strip()
                    final_thinking = "".join(pass2_thinking).strip() or None
                    last_chunk = pass2_last_chunk
                else:
                    final_content = "".join(pass1_content).strip()
                    final_thinking = "".join(pass1_thinking).strip() or None
                    last_chunk = pass1_last_chunk

            else:
                # =========================================================================
                # AGENT MODE: Sequential Multi-Turn While Loop
                # Executes tool calls sequentially until completion or max turns reached
                # =========================================================================
                active_tools = self.get_active_tools(enable_tools=enable_tools)
                running_payload = list(effective_payload)
                turn_count = 0
                turn_tool_calls: List[Dict[str, Any]] = []

                while turn_count < effective_max_turns:
                    turn_count += 1
                    agent_turns = turn_count
                    turn_content: List[str] = []
                    turn_thinking: List[str] = []
                    turn_tool_calls = []
                    turn_last_chunk: Optional[StreamChunk] = None

                    async for chunk in self.provider.stream_chat(
                        messages=running_payload,
                        model=self.active_model,
                        tools=active_tools,
                    ):
                        if chunk.delta:
                            turn_content.append(chunk.delta)
                        if chunk.thinking_delta:
                            turn_thinking.append(chunk.thinking_delta)
                        if chunk.tool_calls:
                            turn_tool_calls.extend(chunk.tool_calls)

                        turn_last_chunk = chunk

                        # If no tool calls in this turn, stream out real-time tokens to user
                        if not turn_tool_calls:
                            if chunk.is_done:
                                chunk.compression_stats = compression_stats
                            yield chunk

                    if turn_last_chunk and turn_last_chunk.stats:
                        total_eval_tokens += turn_last_chunk.stats.eval_count
                    last_chunk = turn_last_chunk

                    if not turn_tool_calls:
                        # Model produced final textual answer without calling any further tools
                        final_content = "".join(turn_content).strip()
                        final_thinking = "".join(turn_thinking).strip() or None
                        break

                    # Tool calls were emitted in this step
                    accumulated_tool_calls.extend(turn_tool_calls)
                    for tc in turn_tool_calls:
                        fn_name = tc.get("function", {}).get("name", "tool")
                        fn_args = tc.get("function", {}).get("arguments", {})
                        arg_desc = self._format_tool_notice(fn_name, fn_args)
                        notice_text = f"Agent Step {turn_count}: Executing {fn_name}{arg_desc}..."
                        yield StreamChunk(
                            tool_calls=[tc],
                            tool_call_notice=notice_text,
                        )

                    # Execute requested tools via ToolDispatcher
                    tool_results: List[Dict[str, Any]] = []
                    for tc in turn_tool_calls:
                        fn_name = tc.get("function", {}).get("name", "")
                        fn_args = tc.get("function", {}).get("arguments", {})
                        all_tools_executed.append(fn_name)
                        output = await self.tool_dispatcher.execute(fn_name, fn_args)
                        tool_results.append({
                            "name": fn_name,
                            "output": output,
                            "id": tc.get("id"),
                        })

                    # Append assistant message with tool calls to running payload
                    running_payload.append({
                        "role": "assistant",
                        "content": "".join(turn_content) or "",
                        "tool_calls": turn_tool_calls,
                    })

                    # Append tool result messages
                    for tr in tool_results:
                        tool_msg: Dict[str, Any] = {
                            "role": "tool",
                            "name": tr["name"],
                            "content": tr["output"],
                        }
                        if tr.get("id"):
                            tool_msg["tool_call_id"] = tr["id"]
                        running_payload.append(tool_msg)

                # If max turns reached and model was still calling tools, synthesize final answer
                if not final_content and turn_tool_calls:
                    synth_content: List[str] = []
                    synth_thinking: List[str] = []
                    synth_last_chunk: Optional[StreamChunk] = None

                    async for chunk in self.provider.stream_chat(
                        messages=running_payload,
                        model=self.active_model,
                        tools=None,
                    ):
                        if chunk.delta:
                            synth_content.append(chunk.delta)
                        if chunk.thinking_delta:
                            synth_thinking.append(chunk.thinking_delta)

                        if chunk.is_done:
                            chunk.compression_stats = compression_stats

                        synth_last_chunk = chunk
                        yield chunk

                    if synth_last_chunk and synth_last_chunk.stats:
                        total_eval_tokens += synth_last_chunk.stats.eval_count
                    last_chunk = synth_last_chunk
                    final_content = "".join(synth_content).strip()
                    final_thinking = "".join(synth_thinking).strip() or None

            # 5. Once finished, inspect response for model-driven persona update
            clean_response, updated, _ = self.persona_manager.process_response(final_content)

            if updated:
                new_sys_prompt = self.persona_manager.build_system_prompt()
                self.memory.set_system_prompt(new_sys_prompt)

                yield StreamChunk(
                    delta="",
                    is_done=True,
                    persona_updated=True,
                    stats=last_chunk.stats if last_chunk else None,
                    compression_stats=compression_stats,
                )

            # Record clean conversational turn in sliding window
            self.memory.add_assistant_message(
                content=clean_response,
                thinking=final_thinking,
            )

            # 6. Persist assistant turn to SQLite archive
            eval_tokens = total_eval_tokens if total_eval_tokens > 0 else (
                last_chunk.stats.eval_count if (last_chunk and last_chunk.stats) else None
            )

            turn_meta: Dict[str, Any] = {
                "mode": self.mode.value,
            }
            if is_agent_mode:
                turn_meta["agent_turns"] = agent_turns
                turn_meta["max_turns"] = effective_max_turns
            if accumulated_tool_calls:
                turn_meta["tool_calls"] = accumulated_tool_calls
                turn_meta["tools_executed"] = all_tools_executed
            if compression_stats and compression_stats.tokens_before > 0:
                turn_meta["compression"] = {
                    "tokens_before": compression_stats.tokens_before,
                    "tokens_after": compression_stats.tokens_after,
                    "tokens_saved": compression_stats.tokens_saved,
                }
            if last_chunk and last_chunk.stats:
                turn_meta["ttft_ms"] = last_chunk.stats.ttft_ms
                turn_meta["tokens_per_second"] = (
                    last_chunk.stats.tokens_per_second
                    if last_chunk.stats.tokens_per_second > 0
                    else last_chunk.stats.client_tokens_per_second
                )

            self.archive.add_message(
                session_id=self.current_session.id,
                role="assistant",
                content=clean_response,
                thinking=final_thinking,
                tokens=eval_tokens,
                metadata=turn_meta,
            )

            if getattr(self.config, "auto_extract_facts", True):
                self._turns_since_fact_extraction += 1
                interval = max(1, int(getattr(self.config, "fact_extraction_interval", 4)))
                if self._turns_since_fact_extraction >= interval:
                    self._turns_since_fact_extraction = 0
                    task = asyncio.create_task(
                        self._background_consolidate(self.current_session.id)
                    )
                    self._bg_fact_tasks.add(task)
                    task.add_done_callback(self._bg_fact_tasks.discard)

        except Exception:
            # If generation fails, remove the last user message from in-memory buffer
            if len(self.memory._messages) > 0 and self.memory._messages[-1].content == user_input:
                self.memory._messages.pop()
            raise

    def new_session(self, title: str = "New Session") -> SessionRecord:
        """Start a fresh session in SQLite and reset the in-memory context buffer."""
        self.clear_history()
        self.current_session = self.archive.create_session(
            title=title,
            model=self.active_model,
            mode=self.mode.value,
        )
        sys_prompt = self.memory.get_system_prompt()
        if sys_prompt:
            self.archive.add_message(
                session_id=self.current_session.id,
                role="system",
                content=sys_prompt,
            )
        return self.current_session

    def resume_session(
        self, session_id: str, keep_current_model: bool = True
    ) -> SessionRecord:
        """Resume an archived session by reloading its recent turns into the sliding window."""
        clean_id = (session_id or "").strip()
        session = self.archive.get_session(clean_id)
        if not session and clean_id and not clean_id.startswith("sess_"):
            session = self.archive.get_session(f"sess_{clean_id}")
        if not session:
            raise ValueError(f"Session '{session_id}' not found.")

        turns = [
            m
            for m in self.archive.get_messages(session.id, include_system=False)
            if m.role in ("user", "assistant")
        ]

        self.clear_history()

        max_msgs = self.memory.max_messages
        if session.summary and len(turns) >= max_msgs:
            self.memory.add_user_message(
                f"[Prior Session Summary]: {session.summary}"
            )
            recent_turns = turns[-(max_msgs - 1) :] if max_msgs > 1 else []
        else:
            recent_turns = turns[-max_msgs:]

        for msg in recent_turns:
            if msg.role == "user":
                self.memory.add_user_message(msg.content)
            elif msg.role == "assistant":
                self.memory.add_assistant_message(msg.content, thinking=msg.thinking)

        resumed_count = int((session.metadata or {}).get("resumed_count", 0)) + 1
        self.archive.update_session_metadata(
            session.id, {"resumed_count": resumed_count}
        )
        refreshed = self.archive.get_session(session.id) or session
        self.current_session = refreshed

        if not keep_current_model and session.model and session.model != "default":
            self.set_model(session.model)

        return self.current_session

    def fork_session(
        self,
        session_id: Optional[str] = None,
        up_to_turn: Optional[int] = None,
        title: Optional[str] = None,
    ) -> SessionRecord:
        """Branch a session (optionally up to a 1-indexed turn) into a new session and resume it."""
        target_id = session_id or self.current_session.id
        cloned = self.archive.clone_session_up_to(
            source_session_id=target_id,
            max_turn=up_to_turn,
            title=title,
        )
        if not cloned:
            raise ValueError(f"Session '{target_id}' not found.")
        return self.resume_session(cloned.id, keep_current_model=True)

    async def summarize_session(
        self, session_id: Optional[str] = None
    ) -> Tuple[str, str]:
        """Summarize conversational turns for a session, persist summary, and generate semantic vector."""
        target_id = session_id or self.current_session.id
        title, summary = await self.summarizer.summarize_session(
            session_id=target_id,
            model=self.active_model,
        )
        # Refresh current session in memory if it was the target
        if target_id == self.current_session.id:
            updated = self.archive.get_session(target_id)
            if updated:
                self.current_session = updated

        # Generate and store summary vector embedding upon session completion
        if summary and self.archive.has_vec_support():
            try:
                emb_text = f"{title}: {summary}" if title else summary
                emb = await self.embedder.embed_text(emb_text)
                self.archive.store_session_embedding(target_id, emb)
            except Exception:
                pass

        return title, summary

    async def embed_session_summary(self, session_id: Optional[str] = None) -> bool:
        """Generate and store embedding for a session's summary in sessions_vec."""
        target_id = session_id or self.current_session.id
        sess = self.archive.get_session(target_id)
        if not sess or not sess.summary:
            return False
        emb_text = f"{sess.title}: {sess.summary}" if sess.title else sess.summary
        emb = await self.embedder.embed_text(emb_text)
        return self.archive.store_session_embedding(target_id, emb)

    async def search_hybrid(
        self,
        query: str,
        limit: int = 10,
        k: Optional[int] = None,
        lexical_weight: float = 1.0,
        semantic_weight: float = 1.0,
    ) -> List[HybridSearchResult]:
        """Execute Hybrid Search using Reciprocal Rank Fusion (RRF)."""
        return await search_hybrid(
            query=query,
            limit=limit,
            k=k or self.config.rrf_k,
            lexical_weight=lexical_weight,
            semantic_weight=semantic_weight,
            archive=self.archive,
            embedder=self.embedder,
        )

    def get_current_session(self) -> Optional[SessionRecord]:
        """Fetch the current session record with updated message counts."""
        return self.archive.get_session(self.current_session.id)

    def list_sessions(self, limit: int = 50, offset: int = 0) -> List[SessionRecord]:
        """Fetch a list of past conversation sessions."""
        return self.archive.list_sessions(limit=limit, offset=offset)

    def search_keyword(
        self,
        query: str,
        session_id: Optional[str] = None,
        limit: int = 10,
        exact_match: bool = True,
    ) -> List[SearchResult]:
        """Execute lexical FTS5 search across archived messages."""
        return search_keyword(
            query=query,
            session_id=session_id,
            limit=limit,
            exact_match=exact_match,
            archive=self.archive,
        )

    def load_session_transcript(
        self, session_id: str, include_system: bool = False
    ) -> Optional[SessionTranscript]:
        """Retrieve full dialogue transcript for an identified session."""
        return load_session_transcript(
            session_id=session_id,
            include_system=include_system,
            archive=self.archive,
        )

    async def index_documents(
        self, path: str, force: bool = False, progress_cb: Optional[Any] = None
    ) -> Dict[str, int]:
        """Index a local file or directory into the RAG document store."""
        indexer = DocumentIndexer(archive=self.archive, embedder=self.embedder)
        return await indexer.index_path(path, force=force, progress_cb=progress_cb)

    async def search_documents(
        self, query: str, limit: int = 5
    ) -> List[DocumentSearchResult]:
        """Execute hybrid FTS5 + sqlite-vec RRF search over indexed local documents."""
        return await search_documents_hybrid(
            query=query,
            limit=limit,
            k=self.config.rrf_k,
            archive=self.archive,
            embedder=self.embedder,
        )

    def list_documents(self, limit: int = 100) -> List[Dict[str, Any]]:
        """List all indexed local documents."""
        return self.archive.list_documents(limit=limit)

    def delete_document(self, doc_id_or_path: str) -> bool:
        """Delete an indexed document by ID or path."""
        return self.archive.delete_document(doc_id_or_path)

    def clear_documents(self) -> int:
        """Remove all indexed local documents."""
        return self.archive.clear_documents()

    def run_maintenance(self, vacuum: bool = True) -> Dict[str, Any]:
        """Perform database health check, WAL checkpoint, query planner optimization, and optional VACUUM."""
        return self.archive.run_maintenance(vacuum=vacuum)

    def vacuum(self) -> Dict[str, Any]:
        """Execute SQLite VACUUM to defragment B-trees and reclaim disk space."""
        return self.archive.vacuum()

    def get_storage_stats(self) -> Dict[str, Any]:
        """Retrieve database disk footprint, page counts, WAL size, and record counts."""
        return self.archive.get_storage_stats()

    def archive_sessions(
        self,
        older_than_days: Optional[int] = None,
        session_ids: Optional[List[str]] = None,
        archive_db_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Archive inactive sessions to an archive database and vacuum main database."""
        return self.archive.archive_sessions(
            older_than_days=older_than_days,
            session_ids=session_ids,
            archive_db_path=archive_db_path,
        )

    def close(self) -> None:
        """Cleanly close the underlying database connection."""
        self.archive.close()
