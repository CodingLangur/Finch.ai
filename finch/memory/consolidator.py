"""Automatic fact extraction and memory consolidation for Finch.ai."""
import json
import re
from typing import Any, Dict, List, Optional

from ..core.temporal import get_temporal_context
from ..providers.base import BaseLLMProvider
from .facts import FactsManager

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

_EXTRACT_SYSTEM_PROMPT = (
    "You are a memory extraction engine. Given recent conversation turns and the current date/time, "
    "extract ONLY durable, verifiable user facts, preferences, technical stack details, project constraints, "
    "or upcoming deadlines. Ignore small talk, transient questions, and assistant speculation.\n"
    "Respond ONLY with valid JSON matching this schema:\n"
    '{"candidates": [{"fact": "...", "category": "preference|project|deadline|environment|general", '
    '"confidence": 0.0-1.0, "expires_at": "ISO-8601 UTC string or null"}]}\n'
    "If nothing durable was stated, return {\"candidates\": []}."
)

_CONSOLIDATE_SYSTEM_PROMPT = (
    "You are a memory consolidation engine. Compare newly extracted candidate facts against existing stored facts.\n"
    "For each candidate, decide ONE action:\n"
    '- "ADD": genuinely new fact not already covered.\n'
    '- "UPDATE": updates or supersedes an existing fact (provide "target_id" and merged/updated "fact").\n'
    '- "TOUCH": already known and still valid (provide "target_id").\n'
    '- "SKIP": redundant, contradictory noise, or trivial.\n'
    "Respond ONLY with valid JSON:\n"
    '{"actions": [{"action": "ADD|UPDATE|TOUCH|SKIP", "target_id": null_or_int, '
    '"fact": "...", "category": "...", "confidence": 0.9, "expires_at": null_or_iso}]}'
)


def _parse_json_payload(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return {}
    match = _JSON_BLOCK_RE.search(text)
    if match:
        text = match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


class FactConsolidator:
    """Extracts durable user facts from dialogue and consolidates them into FactsManager."""

    def __init__(
        self,
        facts_manager: FactsManager,
        min_confidence: float = 0.7,
    ):
        self.facts_manager = facts_manager
        self.min_confidence = min_confidence

    async def _call_llm_json(
        self,
        provider: BaseLLMProvider,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Dict[str, Any]:
        """Run a non-tool, low-temperature completion and parse JSON."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        chunks: List[str] = []
        async for chunk in provider.stream_chat(
            messages=messages,
            model=model,
            options={"temperature": 0.1},
            tools=None,
        ):
            if chunk.delta:
                chunks.append(chunk.delta)
        return _parse_json_payload("".join(chunks))

    async def extract_candidates(
        self,
        turns: List[Dict[str, str]],
        provider: BaseLLMProvider,
        model: str,
    ) -> List[Dict[str, Any]]:
        """Extract candidate facts from recent dialogue turns."""
        if not turns:
            return []

        dialogue_lines = []
        for t in turns:
            role = t.get("role", "user").upper()
            content = (t.get("content") or "").strip()
            if content and role in ("USER", "ASSISTANT"):
                dialogue_lines.append(f"{role}: {content}")

        if not dialogue_lines:
            return []

        temporal_ctx = get_temporal_context()
        user_prompt = (
            f"{temporal_ctx}\n\n"
            "Recent conversation turns:\n"
            + "\n".join(dialogue_lines)
        )
        parsed = await self._call_llm_json(
            provider=provider,
            model=model,
            system_prompt=_EXTRACT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        raw_candidates = parsed.get("candidates", [])
        if not isinstance(raw_candidates, list):
            return []

        valid: List[Dict[str, Any]] = []
        for item in raw_candidates:
            if not isinstance(item, dict):
                continue
            fact_text = str(item.get("fact") or "").strip()
            if not fact_text:
                continue
            try:
                conf = float(item.get("confidence", 0.8))
            except (TypeError, ValueError):
                conf = 0.8
            if conf < self.min_confidence:
                continue
            valid.append(
                {
                    "fact": fact_text,
                    "category": str(item.get("category") or "general").strip().lower(),
                    "confidence": max(0.0, min(1.0, conf)),
                    "expires_at": item.get("expires_at") or None,
                }
            )
        return valid

    async def consolidate(
        self,
        turns: List[Dict[str, str]],
        provider: BaseLLMProvider,
        model: str,
        source_session_id: Optional[str] = None,
    ) -> Dict[str, int]:
        """Extract candidates from turns, merge with existing facts, and prune expired ones."""
        stats = {"added": 0, "updated": 0, "touched": 0, "skipped": 0, "pruned": 0}
        stats["pruned"] = self.facts_manager.prune_expired_facts()

        candidates = await self.extract_candidates(
            turns=turns, provider=provider, model=model
        )
        if not candidates:
            return stats

        existing = self.facts_manager.list_facts(limit=100)
        existing_by_norm = {
            f["fact"].strip().lower(): f for f in existing if f.get("fact")
        }
        existing_ids = {f["id"] for f in existing}

        remaining_candidates: List[Dict[str, Any]] = []
        for cand in candidates:
            norm = cand["fact"].strip().lower()
            if norm in existing_by_norm:
                self.facts_manager.update_fact(
                    fact_id=existing_by_norm[norm]["id"],
                    touch=True,
                )
                stats["touched"] += 1
            else:
                remaining_candidates.append(cand)

        if not remaining_candidates:
            return stats

        if not existing:
            for cand in remaining_candidates:
                self.facts_manager.add_fact(
                    fact=cand["fact"],
                    category=cand["category"],
                    source_session_id=source_session_id,
                    confidence=cand["confidence"],
                    expires_at=cand["expires_at"],
                )
                stats["added"] += 1
            return stats

        existing_summary = "\n".join(
            f"- [ID {f['id']}] ({f.get('category', 'general')}): {f['fact']}"
            for f in existing[:30]
        )
        user_prompt = (
            f"Existing stored facts:\n{existing_summary}\n\n"
            f"New candidate facts:\n{json.dumps(remaining_candidates, indent=2)}"
        )
        parsed = await self._call_llm_json(
            provider=provider,
            model=model,
            system_prompt=_CONSOLIDATE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        actions = parsed.get("actions", [])
        if not isinstance(actions, list) or not actions:
            # Fallback: add remaining candidates directly
            for cand in remaining_candidates:
                self.facts_manager.add_fact(
                    fact=cand["fact"],
                    category=cand["category"],
                    source_session_id=source_session_id,
                    confidence=cand["confidence"],
                    expires_at=cand["expires_at"],
                )
                stats["added"] += 1
            return stats

        for act in actions:
            if not isinstance(act, dict):
                continue
            op = str(act.get("action") or "SKIP").strip().upper()
            target_id = act.get("target_id")
            if op == "ADD":
                fact_text = str(act.get("fact") or "").strip()
                if fact_text:
                    self.facts_manager.add_fact(
                        fact=fact_text,
                        category=str(act.get("category") or "general").strip().lower(),
                        source_session_id=source_session_id,
                        confidence=float(act.get("confidence", 0.85)),
                        expires_at=act.get("expires_at") or None,
                    )
                    stats["added"] += 1
            elif op == "UPDATE" and isinstance(target_id, int) and target_id in existing_ids:
                fact_text = str(act.get("fact") or "").strip()
                if fact_text:
                    self.facts_manager.update_fact(
                        fact_id=target_id,
                        fact=fact_text,
                        category=str(act.get("category") or "general").strip().lower(),
                        confidence=float(act.get("confidence", 0.9)),
                        expires_at=act.get("expires_at") or None,
                        touch=True,
                    )
                    stats["updated"] += 1
                else:
                    stats["skipped"] += 1
            elif op == "TOUCH" and isinstance(target_id, int) and target_id in existing_ids:
                self.facts_manager.update_fact(fact_id=target_id, touch=True)
                stats["touched"] += 1
            else:
                stats["skipped"] += 1

        return stats
