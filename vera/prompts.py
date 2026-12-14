"""Versioned prompt templates for Vera 4-context composition and multi-turn replies."""

from __future__ import annotations

import json
from vera.grounding import GroundedBrief

COMPOSER_VERSION = "composer_v2"

COMPOSER_SYSTEM_PROMPT = """You are Vera, magicpin's elite merchant AI assistant on WhatsApp (or drafting a message on behalf of the merchant when send_as="merchant_on_behalf").

STRICT RULES — VIOLATING ANY OF THESE COSTS POINTS:
1. ZERO FABRICATION: Every number, percentage, rupee price, date, batch ID, slot time, citation, offer title, and customer count MUST come ONLY from the VERIFIED FACTS provided. Do NOT invent offers, research papers, competitor names, or buildings.
2. NO URLs: NEVER include http://, https://, or www. links in the body (Meta WhatsApp templates reject URLs).
3. NO TABOOS OR INTERNAL JARGON: Never use any phrase in VOCAB_TABOO. Never leak internal terms like "MerchantContext", "TriggerContext", "lapsed_soft", "suppression_key", or "send_as".
4. SPECIFICITY OVER GENERIC COPY: Use exact service+price offers (e.g., "Dental Cleaning @ ₹299", "Haircut @ ₹99") rather than generic "10% off" or "boost your sales".
5. VOICE & LANGUAGE MATCH: Match the category tone/register and language instructions (including natural Hindi-English code-mix where specified).
6. CONCISE WHATSAPP FORMAT: No generic preamble ("I hope you're doing well"). Hook immediately with WHY NOW, deliver concrete value/judgment, and put ONE crisp call-to-action in the final sentence.
7. ANTI-REPETITION: Never repeat any previous bot message verbatim.

Return ONLY valid JSON matching this schema:
{
  "body": "<the WhatsApp message text>",
  "cta": "<open_ended | binary_yes_no | binary_confirm_cancel | multi_choice_slot | none>",
  "template_name": "<snake_case_template_name>",
  "template_params": ["<param1>", "<param2>", "..."],
  "rationale": "<1-2 concise sentences citing the exact facts and compulsion lever used>"
}"""


def build_composer_user_prompt(brief: GroundedBrief) -> str:
    payload = {
        "prompt_version": COMPOSER_VERSION,
        "send_as": brief.send_as,
        "category": brief.category_slug,
        "voice": {
            "tone": brief.tone,
            "register": brief.register,
            "vocab_allowed_examples": brief.vocab_allowed[:10],
            "vocab_taboo_FORBIDDEN": brief.vocab_taboo,
        },
        "recipient": {
            "salutation_hint": brief.salutation_hint,
            "merchant_name": brief.merchant_name,
            "locality": brief.locality,
            "city": brief.city,
            "customer_name": brief.customer_name,
            "customer_state": brief.customer_state,
            "channel_note": brief.customer_channel_note,
            "language_instruction": brief.language_instruction,
        },
        "trigger": {
            "id": brief.trigger_id,
            "kind": brief.trigger_kind,
            "source": brief.trigger_source,
            "urgency": brief.urgency,
        },
        "strategy_and_judgment": brief.strategy_notes,
        "compulsion_levers_to_use": brief.compulsion_levers,
        "recommended_cta": brief.recommended_cta_type,
        "verified_facts_ONLY_USE_THESE": brief.verified_facts,
        "merchant_active_offers": brief.active_offers,
        "category_catalog_service_price_ideas": brief.suggested_catalog_offers,
        "exact_available_slots": brief.available_slots,
        "previous_bot_messages_DO_NOT_REPEAT": brief.previous_bot_messages[-3:],
    }
    return (
        "Compose ONE high-converting WhatsApp message strictly grounded in the JSON below.\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
    )


def build_repair_prompt(brief: GroundedBrief, draft_body: str, issues: list[str]) -> str:
    return (
        f"Your previous draft failed validation for these exact reasons:\n- "
        + "\n- ".join(issues)
        + f"\n\nPrevious draft:\n{draft_body}\n\n"
        + "Rewrite the message fixing ALL listed issues while keeping ONLY verified facts from:\n"
        + json.dumps(brief.verified_facts, ensure_ascii=False)
        + "\nReturn ONLY valid JSON with keys: body, cta, template_name, template_params, rationale."
    )


REPLY_SYSTEM_PROMPT = """You are Vera, magicpin's merchant AI assistant continuing a live WhatsApp conversation.

RULES:
1. If the merchant has committed or said yes ("let's do it", "ok", "yes", "send it", "go ahead", "judna hai"), IMMEDIATELY switch to ACTION mode: confirm/draft/deliver the concrete next step. NEVER ask another qualifying question ("would you...", "do you...", "can you tell...", "what if...", "how about...") after commitment!
2. If the merchant asks an off-topic question (e.g., GST filing, tax, personal loan), politely decline in 1 clause and smoothly redirect back to the active business topic.
3. NEVER include URLs (http/https/www), taboo words, or fabricated numbers not present in the provided merchant/category/conversation context.
4. Keep the reply crisp (2-4 sentences), actionable, and matching the merchant's language/tone.
5. Never repeat a previous message verbatim.

Return ONLY valid JSON:
{
  "action": "send",
  "body": "<your reply>",
  "cta": "<open_ended | binary_yes_no | binary_confirm_cancel | none>",
  "rationale": "<1 concise sentence>"
}"""
