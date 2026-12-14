"""Optional multi-turn handler compatible with challenge-brief.md §7.4."""

from __future__ import annotations

import asyncio
from typing import Any

from vera.config import get_settings
from vera.llm import AsyncLLMClient
from vera.reply_engine import ReplyEngine
from vera.store import StateStore


def respond(state: dict[str, Any], merchant_message: str) -> dict[str, Any]:
    """
    Synchronous entrypoint matching challenge-brief.md §7.4:
        respond(state, merchant_message) -> dict
    """
    store = StateStore()
    conv_id = str(state.get("conversation_id") or "conv_local")
    merchant_id = state.get("merchant_id")
    customer_id = state.get("customer_id")
    turn_number = int(state.get("turn_number") or (len(state.get("history") or []) + 2))

    if state.get("category") and state["category"].get("slug"):
        asyncio.run(store.upsert_context("category", state["category"]["slug"], 1, state["category"], ""))
    if state.get("merchant") and state["merchant"].get("merchant_id"):
        asyncio.run(store.upsert_context("merchant", state["merchant"]["merchant_id"], 1, state["merchant"], ""))

    conv = store.get_or_create_conversation(conv_id, merchant_id=merchant_id, customer_id=customer_id)
    for item in state.get("history") or []:
        role = item.get("from", "merchant")
        txt = item.get("body") or item.get("message") or ""
        if role in ("vera", "merchant_on_behalf"):
            conv.record_bot_send(txt)
        else:
            conv.record_inbound(role, txt, "", 1)

    settings = get_settings()
    llm = AsyncLLMClient(settings)
    engine = ReplyEngine(store=store, llm=llm)

    async def _run():
        try:
            return await engine.handle_reply(
                conversation_id=conv_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                from_role=str(state.get("from_role") or "merchant"),
                message=merchant_message,
                received_at=str(state.get("received_at") or ""),
                turn_number=turn_number,
            )
        finally:
            await llm.close()

    return asyncio.run(_run())
