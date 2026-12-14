"""
magicpin AI Challenge — Vera Merchant & Customer Engagement Bot
================================================================
Stateful FastAPI server exposing all 5 judge contract endpoints (/v1/healthz,
/v1/metadata, /v1/context, /v1/tick, /v1/reply) plus /v1/teardown, and
exposing the synchronous `compose(category, merchant, trigger, customer)` API.

Run locally:
    uvicorn bot:app --host 0.0.0.0 --port 8080 --workers 1
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from vera.composer import compose_message
from vera.config import Settings, get_settings
from vera.grounding import has_customer_consent, is_trigger_expired
from vera.llm import AsyncLLMClient
from vera.models import (
    VALID_SCOPES,
    ContextPushRequest,
    ReplyRequest,
    TickRequest,
)
from vera.reply_engine import ReplyEngine
from vera.store import StateStore


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or get_settings()
    store = StateStore()
    llm = AsyncLLMClient(cfg)
    reply_engine = ReplyEngine(store=store, llm=llm)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        yield
        await llm.close()

    app = FastAPI(
        title="Vera Engagement Bot — magicpin AI Challenge",
        version=cfg.version,
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.llm = llm
    app.state.reply_engine = reply_engine
    app.state.settings = cfg

    @app.get("/v1/healthz")
    async def healthz():
        return {
            "status": "ok",
            "uptime_seconds": int(time.time() - store.started_at),
            "contexts_loaded": store.counts(),
        }

    @app.get("/v1/metadata")
    async def metadata():
        return {
            "team_name": cfg.team_name,
            "team_members": cfg.team_members,
            "model": cfg.effective_model_name(),
            "approach": cfg.approach,
            "contact_email": cfg.contact_email,
            "version": cfg.version,
            "submitted_at": cfg.submitted_at,
        }

    @app.post("/v1/context")
    async def push_context(body: ContextPushRequest):
        if body.scope not in VALID_SCOPES:
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "invalid_scope",
                    "details": f"Scope must be one of {VALID_SCOPES}, got '{body.scope}'.",
                },
            )

        accepted, cur_ver, reason, stored_at = await store.upsert_context(
            scope=body.scope,
            context_id=body.context_id,
            version=body.version,
            payload=body.payload,
            delivered_at=body.delivered_at,
        )
        if not accepted:
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": reason,
                    "current_version": cur_ver,
                },
            )

        return {
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": stored_at,
        }

    @app.post("/v1/tick")
    async def tick(body: TickRequest):
        # Collect eligible (merchant, category, trigger, customer) tuples ordered by urgency
        candidates: list[tuple[int, dict[str, Any], dict[str, Any], dict[str, Any], Optional[dict[str, Any]]]] = []
        seen_merchants_this_tick: set[str] = set()

        # First pass: inspect available triggers and rank by urgency (descending)
        raw_triggers: list[dict[str, Any]] = []
        for trg_id in body.available_triggers:
            trg = store.get_context("trigger", trg_id)
            if trg:
                raw_triggers.append(trg)

        raw_triggers.sort(key=lambda t: int(t.get("urgency", 2)), reverse=True)

        for trg in raw_triggers:
            trg_id = trg.get("id", "")
            merchant_id = trg.get("merchant_id") or (trg.get("payload") or {}).get("merchant_id")
            if not merchant_id:
                continue

            # Restraint: skip expired, already dispatched, suppressed, or opted-out
            if is_trigger_expired(trg, body.now):
                continue
            sup_key = trg.get("suppression_key", "")
            if store.is_suppressed(trg_id, sup_key, merchant_id):
                continue

            # At most 1 proactive action per merchant per tick to avoid spamming
            if merchant_id in seen_merchants_this_tick:
                continue

            merchant = store.get_context("merchant", merchant_id)
            if not merchant:
                continue
            category = store.get_context("category", merchant.get("category_slug"))
            if not category:
                continue

            cust_id = trg.get("customer_id")
            customer = store.get_context("customer", cust_id) if cust_id else None
            if trg.get("scope") == "customer" and customer is None:
                continue
            if customer is not None and not has_customer_consent(customer, trg.get("kind", "")):
                continue

            seen_merchants_this_tick.add(merchant_id)
            candidates.append((int(trg.get("urgency", 2)), category, merchant, trg, customer))
            if len(candidates) >= cfg.max_actions_per_tick:
                break

        if not candidates:
            return {"actions": []}

        # Compose concurrently within a strict time budget (<24s to stay under 30s judge timeout)
        sem = asyncio.Semaphore(max(1, cfg.tick_concurrency))

        async def _compose_one(cat, merch, trg, cust):
            async with sem:
                return await compose_message(category=cat, merchant=merch, trigger=trg, customer=cust, llm=llm)

        tasks = [_compose_one(cat, merch, trg, cust) for _, cat, merch, trg, cust in candidates]
        try:
            actions = await asyncio.wait_for(asyncio.gather(*tasks), timeout=24.0)
        except asyncio.TimeoutError:
            # Fallback synchronously using deterministic grounding if LLM batch takes too long
            actions = [
                await compose_message(category=cat, merchant=merch, trigger=trg, customer=cust, llm=None)
                for _, cat, merch, trg, cust in candidates
            ]

        final_actions = []
        for act in actions:
            conv_id = act["conversation_id"]
            if store.has_conversation(conv_id):
                # Enforce rule: do not reuse existing conversation_id in /v1/tick
                continue
            conv = store.get_or_create_conversation(
                conversation_id=conv_id,
                merchant_id=act["merchant_id"],
                customer_id=act.get("customer_id"),
                send_as=act["send_as"],
                trigger_id=act["trigger_id"],
                suppression_key=act["suppression_key"],
            )
            conv.record_bot_send(act["body"], ts=body.now, turn_number=1)
            store.mark_dispatched(act["trigger_id"], act["suppression_key"])
            final_actions.append(act)

        return {"actions": final_actions}

    @app.post("/v1/reply")
    async def reply(body: ReplyRequest):
        try:
            result = await asyncio.wait_for(
                reply_engine.handle_reply(
                    conversation_id=body.conversation_id,
                    merchant_id=body.merchant_id,
                    customer_id=body.customer_id,
                    from_role=body.from_role,
                    message=body.message,
                    received_at=body.received_at,
                    turn_number=body.turn_number,
                ),
                timeout=24.0,
            )
            return result
        except asyncio.TimeoutError:
            # Deterministic fast fallback if LLM call ever approaches timeout
            no_llm_engine = ReplyEngine(store=store, llm=None)
            return await no_llm_engine.handle_reply(
                conversation_id=body.conversation_id,
                merchant_id=body.merchant_id,
                customer_id=body.customer_id,
                from_role=body.from_role,
                message=body.message,
                received_at=body.received_at,
                turn_number=body.turn_number,
            )

    @app.post("/v1/teardown")
    async def teardown():
        await store.teardown()
        reply_engine.reset_tracking()
        return {"status": "torn_down", "contexts_loaded": store.counts()}

    return app


app = create_app()


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Synchronous composition function matching challenge-brief.md §7.1:
        compose(category, merchant, trigger, customer) -> dict
    Returns keys: body, cta, send_as, suppression_key, rationale (+ metadata keys).
    """
    settings = get_settings()
    llm = AsyncLLMClient(settings)

    async def _run():
        try:
            return await compose_message(category=category, merchant=merchant, trigger=trigger, customer=customer, llm=llm)
        finally:
            await llm.close()

    return asyncio.run(_run())
