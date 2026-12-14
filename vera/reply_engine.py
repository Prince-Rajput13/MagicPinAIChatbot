"""Hybrid multi-turn state machine + LLM reply engine for /v1/reply."""

from __future__ import annotations

import json
import re
from typing import Any, Optional
from rapidfuzz import fuzz

from vera.llm import AsyncLLMClient
from vera.prompts import REPLY_SYSTEM_PROMPT
from vera.store import ConversationState, StateStore
from vera.validator import sanitize_body_hard, validate_reply_message


AUTO_REPLY_PATTERNS = (
    "thank you for contacting",
    "thanks for contacting",
    "thanks for reaching out",
    "thank you for reaching out",
    "our team will respond",
    "will get back to you",
    "automated assistant",
    "auto-reply",
    "autoreply",
    "currently unavailable",
    "away from",
    "out of office",
    "we have received your message",
    "hamari team tak pahuncha",
    "baat karne ke liye dhanyavaad",
    "shukriya",
)

HOSTILE_OR_OPT_OUT_PATTERNS = (
    "stop messaging",
    "stop sending",
    "not interested",
    "useless",
    "this is spam",
    "stop bothering",
    "bothering me",
    "leave me alone",
    "unsubscribe",
    "don't message",
    "dont message",
    "never message",
    "band karo",
    "mat bhejo",
    "bakwas",
    "block you",
)

COMMITMENT_PATTERNS = (
    "let's do it",
    "lets do it",
    "what's next",
    "whats next",
    "go ahead",
    "do it",
    "yes please",
    "yes,",
    "yes.",
    "ok ",
    "okay",
    "sure",
    "send me",
    "send it",
    "draft it",
    "confirm",
    "proceed",
    "ready",
    "judna hai",
    "kar do",
    "haan",
    "chalo",
    "please update",
    "i want to join",
)

OFF_TOPIC_KEYWORDS = (
    "gst",
    "income tax",
    "itr",
    "loan",
    "aadhar",
    "aadhaar",
    "pan card",
    "passport",
    "ca ",
    "chartered accountant",
    "personal bank",
)

DEFER_PATTERNS = (
    "busy right now",
    "in a meeting",
    "talk later",
    "message later",
    "call later",
    "baad mein",
    "tomorrow",
    "not now",
)


def is_auto_reply(message: str, prior_merchant_msgs: list[str]) -> bool:
    lower = (message or "").strip().lower()
    if not lower:
        return False
    if any(p in lower for p in AUTO_REPLY_PATTERNS):
        return True
    # Identical or near-identical message repeated verbatim
    for prev in prior_merchant_msgs:
        prev_l = (prev or "").strip().lower()
        if prev_l and len(lower) > 15 and (lower == prev_l or fuzz.ratio(lower, prev_l) >= 92):
            return True
    return False


def is_hostile_or_opt_out(message: str) -> bool:
    lower = (message or "").strip().lower()
    if lower in ("stop", "no", "unsubscribe", "opt out", "opt-out"):
        return True
    return any(p in lower for p in HOSTILE_OR_OPT_OUT_PATTERNS)


def is_commitment_intent(message: str) -> bool:
    lower = f" {(message or '').strip().lower()} "
    if is_hostile_or_opt_out(message):
        return False
    if lower.strip() in ("yes", "y", "ok", "okay", "confirm", "1", "2"):
        return True
    return any(p in lower for p in COMMITMENT_PATTERNS)


def is_off_topic(message: str) -> bool:
    lower = f" {(message or '').strip().lower()} "
    return any(k in lower for k in OFF_TOPIC_KEYWORDS)


def is_deferral(message: str) -> bool:
    lower = (message or "").strip().lower()
    return any(p in lower for p in DEFER_PATTERNS)


class ReplyEngine:
    """State-machine-first reply handler backed by optional LLM refinement."""

    def __init__(self, store: StateStore, llm: Optional[AsyncLLMClient] = None) -> None:
        self.store = store
        self.llm = llm
        # Also track repeated identical auto-replies per merchant_id across conversations
        self._merchant_auto_history: dict[str, list[str]] = {}

    def reset_tracking(self) -> None:
        self._merchant_auto_history.clear()

    async def handle_reply(
        self,
        conversation_id: str,
        merchant_id: Optional[str],
        customer_id: Optional[str],
        from_role: str,
        message: str,
        received_at: str,
        turn_number: int,
    ) -> dict[str, Any]:
        conv = self.store.get_or_create_conversation(
            conversation_id=conversation_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
        )

        # Gather prior inbound history for this conversation + merchant auto history
        prior_msgs = list(conv.last_merchant_messages)
        m_key = merchant_id or conv.merchant_id or ""
        prior_auto = self._merchant_auto_history.get(m_key, [])

        conv.record_inbound(from_role=from_role, message=message, ts=received_at, turn_number=turn_number)

        merchant = self.store.get_context("merchant", m_key) if m_key else None
        cat_slug = merchant.get("category_slug") if merchant else None
        category = self.store.get_context("category", cat_slug) if cat_slug else None
        taboos = []
        if category:
            v = category.get("voice") or {}
            taboos = list(v.get("vocab_taboo") or v.get("taboos") or [])

        # ------------------------------------------------------------------
        # 1. Hostility / Opt-out -> immediate graceful end + suppress
        # ------------------------------------------------------------------
        if is_hostile_or_opt_out(message):
            self.store.suppress_conversation(conversation_id)
            if m_key:
                self.store.suppress_merchant(m_key, reason="explicit_opt_out")
            return {
                "action": "end",
                "rationale": "Merchant explicitly opted out or expressed frustration; closing conversation cleanly and suppressing future triggers.",
            }

        # ------------------------------------------------------------------
        # 2. Auto-reply detection -> prompt once, wait once, end on 3rd+
        # ------------------------------------------------------------------
        if is_auto_reply(message, prior_msgs + prior_auto):
            conv.consecutive_auto_replies += 1
            conv.total_auto_replies += 1
            if m_key:
                self._merchant_auto_history.setdefault(m_key, []).append(message)

            # Effective repeat count across conversation and recent merchant auto-replies
            effective_count = max(conv.consecutive_auto_replies, len(self._merchant_auto_history.get(m_key, [])))

            if effective_count >= 3 or turn_number >= 4:
                self.store.suppress_conversation(conversation_id)
                return {
                    "action": "end",
                    "rationale": f"Detected repeated canned auto-reply ({effective_count}x); ending conversation gracefully to avoid wasting turns.",
                }
            if effective_count == 2 or turn_number == 3:
                conv.stage = "waiting"
                return {
                    "action": "wait",
                    "wait_seconds": 86400,
                    "rationale": "Second consecutive auto-reply detected; backing off 24h to wait for owner/manager.",
                }
            # 1st auto-reply: single polite flag for the owner
            body = (
                "Looks like an automated reply — when the owner/manager sees this, "
                "just reply YES and I'll send the draft right away."
            )
            if body in conv.sent_bodies:
                conv.stage = "waiting"
                return {
                    "action": "wait",
                    "wait_seconds": 14400,
                    "rationale": "Auto-reply detected after initial flag; backing off 4h.",
                }
            conv.record_bot_send(body, turn_number=turn_number)
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "rationale": "Detected canned WhatsApp Business auto-reply on first occurrence; flagging clearly once for the owner.",
            }

        # Real human reply resets consecutive auto-reply counter
        conv.consecutive_auto_replies = 0

        # ------------------------------------------------------------------
        # 3. Explicit deferral / busy -> wait
        # ------------------------------------------------------------------
        if is_deferral(message) and not is_commitment_intent(message):
            conv.stage = "waiting"
            return {
                "action": "wait",
                "wait_seconds": 3600,
                "rationale": "Merchant requested to follow up later; backing off 1 hour.",
            }

        # ------------------------------------------------------------------
        # 4. Commitment / Intent transition -> LOCK to action execution
        # ------------------------------------------------------------------
        committed = is_commitment_intent(message)
        if committed:
            conv.stage = "committed"

        off_topic = is_off_topic(message)

        # ------------------------------------------------------------------
        # 5. Try LLM reply (when enabled), validated against stage & rules
        # ------------------------------------------------------------------
        if self.llm is not None and self.llm.enabled:
            llm_reply = await self._compose_llm_reply(
                conv=conv,
                merchant=merchant,
                category=category,
                message=message,
                committed=committed,
                off_topic=off_topic,
                taboos=taboos,
            )
            if llm_reply:
                conv.record_bot_send(llm_reply["body"], turn_number=turn_number)
                return llm_reply

        # ------------------------------------------------------------------
        # 6. Grounded deterministic reply fallback
        # ------------------------------------------------------------------
        reply_obj = self._deterministic_reply(
            conv=conv,
            merchant=merchant,
            category=category,
            message=message,
            committed=committed,
            off_topic=off_topic,
            taboos=taboos,
        )
        conv.record_bot_send(reply_obj["body"], turn_number=turn_number)
        return reply_obj

    async def _compose_llm_reply(
        self,
        conv: ConversationState,
        merchant: Optional[dict[str, Any]],
        category: Optional[dict[str, Any]],
        message: str,
        committed: bool,
        off_topic: bool,
        taboos: list[str],
    ) -> Optional[dict[str, Any]]:
        ident = (merchant or {}).get("identity") or {}
        offers = [o.get("title") for o in ((merchant or {}).get("offers") or []) if o.get("status") == "active"]
        cat_offers = [o.get("title") for o in ((category or {}).get("offer_catalog") or [])][:3]

        context_blob = {
            "stage": "COMMITTED_ACTION_MODE_NO_QUALIFYING_QUESTIONS" if committed else conv.stage,
            "off_topic_detected": off_topic,
            "merchant_name": ident.get("name", "your business"),
            "owner_first_name": ident.get("owner_first_name", ""),
            "locality": ident.get("locality", ""),
            "category": (category or {}).get("slug", "local_business"),
            "vocab_taboo": taboos,
            "active_offers": offers,
            "catalog_examples": cat_offers,
            "conversation_so_far": [{"from": t.from_role, "body": t.body} for t in conv.turns[-6:]],
            "latest_inbound_message": message,
            "previous_bot_bodies_DO_NOT_REPEAT": conv.sent_bodies[-4:],
        }
        prompt = "Respond to the latest merchant/customer message using ONLY grounded details below:\n" + json.dumps(
            context_blob, indent=2, ensure_ascii=False
        )
        draft = await self.llm.complete_json(REPLY_SYSTEM_PROMPT, prompt)
        if not draft or not isinstance(draft.get("body"), str):
            return None

        body = sanitize_body_hard(draft["body"])
        val = validate_reply_message(body, stage=conv.stage, previous_sent_bodies=conv.sent_bodies, taboos=taboos)
        if not val.passed:
            return None

        return {
            "action": "send",
            "body": body,
            "cta": str(draft.get("cta") or ("binary_confirm_cancel" if committed else "open_ended")),
            "rationale": str(draft.get("rationale") or "Grounded multi-turn follow-up aligned with merchant intent."),
        }

    def _deterministic_reply(
        self,
        conv: ConversationState,
        merchant: Optional[dict[str, Any]],
        category: Optional[dict[str, Any]],
        message: str,
        committed: bool,
        off_topic: bool,
        taboos: list[str],
    ) -> dict[str, Any]:
        ident = (merchant or {}).get("identity") or {}
        m_name = ident.get("name", "your business")
        owner = ident.get("owner_first_name") or m_name
        cat_slug = (category or {}).get("slug", "")
        sal = f"Dr. {owner}" if (cat_slug == "dentists" and not str(owner).lower().startswith("dr.")) else owner
        offers = [o.get("title") for o in ((merchant or {}).get("offers") or []) if o.get("status") == "active"]
        cat_offers = [o.get("title") for o in ((category or {}).get("offer_catalog") or [])]
        featured_offer = offers[0] if offers else (cat_offers[0] if cat_offers else "your featured service package")
        lower_msg = message.lower()

        if off_topic:
            body = (
                f"I'll have to leave tax and GST matters to your CA — that's outside what I can handle directly. "
                f"Coming back to {m_name}'s Google profile & {featured_offer}: ready for me to prepare the post draft now?"
            )
            cta = "binary_yes_no"
            rationale = "Politely declined out-of-scope ask and redirected back to active merchant engagement thread."

        elif committed:
            if "abstract" in lower_msg or "whatsapp" in lower_msg:
                body = (
                    f"Sending the summary now, {sal}. Here is the patient-ready WhatsApp draft you can copy-paste right away:\n"
                    f"\"{m_name}: {featured_offer} — book your slot this week for a quick check-up.\"\n"
                    f"Reply CONFIRM and I will schedule the Google Business Profile post next."
                )
                rationale = "Honored explicit request immediately with summary + ready-to-send draft and binary CONFIRM step."
            elif "join" in lower_msg or "judna" in lower_msg:
                body = (
                    f"Done {sal} — starting onboarding for {m_name} right away. "
                    f"Next step: confirming your primary offer ({featured_offer}) and business hours so your listing goes live. "
                    f"Reply CONFIRM to proceed with setup."
                )
                rationale = "Detected explicit onboarding intent; skipped extra qualification and started execution."
            else:
                body = (
                    f"Done {sal} — moving straight to execution for {m_name}. "
                    f"Here is your ready draft featuring {featured_offer}, pre-formatted for your Google Business Profile and WhatsApp. "
                    f"Reply CONFIRM to publish and proceed with the next step."
                )
                rationale = "Merchant explicitly committed; transitioned immediately from pitch to concrete action execution."
            cta = "binary_confirm_cancel"

        else:
            body = (
                f"Got it, {sal}. For {m_name}, here is the quickest next step: "
                f"I can finalize a Google post around {featured_offer} so customers find you faster. "
                f"Reply CONFIRM if you want me to proceed."
            )
            cta = "binary_confirm_cancel"
            rationale = "Acknowledged merchant reply and proposed a concrete, low-friction next step."

        body = sanitize_body_hard(body)
        # Ensure zero repetition even across multiple turns
        if body in conv.sent_bodies:
            body = f"Proceeding now for {m_name}, {sal} — reply CONFIRM to finalize the update for {featured_offer}."
        return {
            "action": "send",
            "body": body,
            "cta": cta,
            "rationale": rationale,
        }
