"""Thread-safe in-memory state store for contexts, conversations, and suppression."""

from __future__ import annotations

import asyncio
import copy
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from vera.models import VALID_SCOPES


def utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class StoredContext:
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str
    stored_at: str


@dataclass
class ConversationTurn:
    ts: str
    from_role: str  # "vera" | "merchant" | "customer"
    body: str
    turn_number: int
    action: str = "send"


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: Optional[str]
    customer_id: Optional[str] = None
    send_as: str = "vera"
    trigger_id: Optional[str] = None
    trigger_kind: Optional[str] = None
    suppression_key: Optional[str] = None
    stage: str = "opened"  # opened | qualifying | committed | executing | waiting | ended
    consecutive_auto_replies: int = 0
    total_auto_replies: int = 0
    wait_until_ts: Optional[float] = None
    ended: bool = False
    turns: list[ConversationTurn] = field(default_factory=list)
    sent_bodies: list[str] = field(default_factory=list)
    last_merchant_messages: list[str] = field(default_factory=list)

    def record_bot_send(self, body: str, ts: Optional[str] = None, turn_number: Optional[int] = None) -> None:
        self.turns.append(
            ConversationTurn(
                ts=ts or utc_iso_now(),
                from_role="vera" if self.send_as == "vera" else "merchant_on_behalf",
                body=body,
                turn_number=turn_number if turn_number is not None else len(self.turns) + 1,
                action="send",
            )
        )
        self.sent_bodies.append(body)

    def record_inbound(self, from_role: str, message: str, ts: str, turn_number: int) -> None:
        self.turns.append(
            ConversationTurn(
                ts=ts or utc_iso_now(),
                from_role=from_role,
                body=message,
                turn_number=turn_number,
                action="inbound",
            )
        )
        self.last_merchant_messages.append(message)


class StateStore:
    """Stateful memory store with atomic version replacement and suppression tracking."""

    def __init__(self) -> None:
        self.started_at: float = time.time()
        self._lock = asyncio.Lock()
        self._contexts: dict[tuple[str, str], StoredContext] = {}
        self._conversations: dict[str, ConversationState] = {}
        self._suppressed_keys: set[str] = set()
        self._suppressed_merchants: dict[str, str] = {}  # merchant_id -> reason
        self._suppressed_conversations: set[str] = set()
        self._sent_trigger_ids: set[str] = set()

    async def upsert_context(
        self, scope: str, context_id: str, version: int, payload: dict[str, Any], delivered_at: str
    ) -> tuple[bool, int, str, str]:
        """
        Atomically store or replace context if version is strictly newer.
        Returns (accepted, current_version, reason, stored_at).
        """
        if scope not in VALID_SCOPES:
            return False, 0, "invalid_scope", ""

        async with self._lock:
            key = (scope, context_id)
            cur = self._contexts.get(key)
            if cur is not None and cur.version >= version:
                return False, cur.version, "stale_version", cur.stored_at

            now_str = utc_iso_now()
            self._contexts[key] = StoredContext(
                scope=scope,
                context_id=context_id,
                version=version,
                payload=copy.deepcopy(payload),
                delivered_at=delivered_at,
                stored_at=now_str,
            )
            return True, version, "accepted", now_str

    def get_context(self, scope: str, context_id: Optional[str]) -> Optional[dict[str, Any]]:
        if not context_id:
            return None
        rec = self._contexts.get((scope, context_id))
        return copy.deepcopy(rec.payload) if rec else None

    def get_context_version(self, scope: str, context_id: Optional[str]) -> int:
        if not context_id:
            return 0
        rec = self._contexts.get((scope, context_id))
        return rec.version if rec else 0

    def counts(self) -> dict[str, int]:
        counts = {s: 0 for s in VALID_SCOPES}
        for scope, _ in self._contexts:
            counts[scope] = counts.get(scope, 0) + 1
        return counts

    def get_or_create_conversation(
        self,
        conversation_id: str,
        merchant_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        send_as: str = "vera",
        trigger_id: Optional[str] = None,
        trigger_kind: Optional[str] = None,
        suppression_key: Optional[str] = None,
    ) -> ConversationState:
        conv = self._conversations.get(conversation_id)
        if conv is None:
            conv = ConversationState(
                conversation_id=conversation_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                send_as=send_as,
                trigger_id=trigger_id,
                trigger_kind=trigger_kind,
                suppression_key=suppression_key,
            )
            self._conversations[conversation_id] = conv
        else:
            if merchant_id and not conv.merchant_id:
                conv.merchant_id = merchant_id
            if customer_id and not conv.customer_id:
                conv.customer_id = customer_id
        return conv

    def get_conversation(self, conversation_id: str) -> Optional[ConversationState]:
        return self._conversations.get(conversation_id)

    def has_conversation(self, conversation_id: str) -> bool:
        return conversation_id in self._conversations

    def is_suppressed(self, trigger_id: str, suppression_key: str, merchant_id: str) -> Optional[str]:
        if merchant_id in self._suppressed_merchants:
            return f"merchant_opted_out:{self._suppressed_merchants[merchant_id]}"
        if trigger_id in self._sent_trigger_ids:
            return "trigger_already_sent"
        if suppression_key and suppression_key in self._suppressed_keys:
            return "suppression_key_already_used"
        return None

    def mark_dispatched(self, trigger_id: str, suppression_key: str) -> None:
        if trigger_id:
            self._sent_trigger_ids.add(trigger_id)
        if suppression_key:
            self._suppressed_keys.add(suppression_key)

    def suppress_conversation(self, conversation_id: str) -> None:
        self._suppressed_conversations.add(conversation_id)
        conv = self._conversations.get(conversation_id)
        if conv:
            conv.ended = True
            conv.stage = "ended"

    def suppress_merchant(self, merchant_id: Optional[str], reason: str = "opt_out") -> None:
        if merchant_id:
            self._suppressed_merchants[merchant_id] = reason

    async def teardown(self) -> None:
        async with self._lock:
            self._contexts.clear()
            self._conversations.clear()
            self._suppressed_keys.clear()
            self._suppressed_merchants.clear()
            self._suppressed_conversations.clear()
            self._sent_trigger_ids.clear()
            self.started_at = time.time()
