"""Unit tests for grounding synthesis, contrarian judgment, validator guardrails, and LLM repair."""

from __future__ import annotations

import asyncio

from bot import compose
from vera.composer import compose_message
from vera.grounding import build_grounded_brief
from vera.validator import sanitize_body_hard, validate_composed_message


def test_validator_catches_urls_taboos_jargon_and_hallucinated_numbers():
    category = {
        "slug": "dentists",
        "voice": {"tone": "peer_clinical", "vocab_taboo": ["guaranteed", "best price (without supporting data)"]},
        "peer_stats": {"avg_ctr": 0.03},
        "digest": [],
    }
    merchant = {
        "merchant_id": "m1",
        "category_slug": "dentists",
        "identity": {"name": "Smile Clinic", "owner_first_name": "Meera", "locality": "Saket", "city": "Delhi"},
        "performance": {"views": 1000, "calls": 10, "ctr": 0.02},
        "offers": [{"title": "Dental Cleaning @ ₹299", "status": "active"}],
        "conversation_history": [{"from": "vera", "body": "Hi Dr. Meera, your profile has 1000 views."}],
    }
    trigger = {
        "id": "t1",
        "scope": "merchant",
        "kind": "perf_dip",
        "source": "internal",
        "merchant_id": "m1",
        "payload": {},
        "urgency": 3,
        "suppression_key": "k1",
    }

    brief = build_grounded_brief(category, merchant, trigger)

    bad_msg = "Guaranteed best price! Visit https://magicpin.com for 9999 new patients from MerchantContext."
    res = validate_composed_message(bad_msg, brief)
    assert not res.passed
    assert any("URL" in i for i in res.issues)
    assert any("taboo" in i for i in res.issues)
    assert any("jargon" in i for i in res.issues)
    assert any("ungrounded numbers" in i for i in res.issues)

    # Repetition check
    rep = validate_composed_message("Hi Dr. Meera, your profile has 1000 views.", brief)
    assert not rep.passed
    assert any("Repeats" in i for i in rep.issues)

    # Hard URL sanitizer
    assert "https://" not in sanitize_body_hard("Check https://example.com now")


def test_contrarian_weekend_ipl_judgment():
    category = {
        "slug": "restaurants",
        "voice": {"tone": "warm_busy_practical", "vocab_taboo": ["best food in city"]},
        "offer_catalog": [{"title": "Buy 1 Pizza Get 1 Free (Tue-Thu)", "type": "bogo"}],
        "peer_stats": {"avg_ctr": 0.025},
        "digest": [],
    }
    merchant = {
        "merchant_id": "m_pizza",
        "category_slug": "restaurants",
        "identity": {"name": "SK Pizza Junction", "owner_first_name": "Suresh", "locality": "Sant Nagar", "city": "Delhi", "languages": ["en", "hi"]},
        "performance": {"views": 3000, "calls": 20, "ctr": 0.02},
        "offers": [{"title": "Buy 1 Pizza Get 1 Free (Tue-Thu)", "status": "active"}],
    }
    trigger = {
        "id": "trg_ipl",
        "scope": "merchant",
        "kind": "ipl_match_today",
        "source": "external",
        "merchant_id": "m_pizza",
        "payload": {"match": "DC vs MI", "venue": "Arun Jaitley Stadium", "is_weeknight": False},
        "urgency": 3,
        "suppression_key": "ipl:m_pizza",
    }
    out = compose(category, merchant, trigger)
    assert out["send_as"] == "vera"
    assert "12%" in out["body"]
    assert "delivery" in out["body"].lower()
    assert "Buy 1 Pizza Get 1 Free" in out["body"]


def test_llm_repair_loop_fixes_hallucination():
    class FakeLLM:
        enabled = True

        def __init__(self):
            self.calls = 0

        async def complete_json(self, system: str, user: str):
            self.calls += 1
            if self.calls == 1:
                # First draft contains a URL + hallucinated number 8888
                return {
                    "body": "Dr. Meera, you can reach 8888 patients at https://bad.link today.",
                    "cta": "binary_yes_no",
                    "template_name": "t1",
                    "template_params": ["Dr. Meera", "8888", "yes"],
                    "rationale": "test",
                }
            # Repair draft fixes issues using verified stats
            return {
                "body": "Dr. Meera, your clinic logged 2410 views and 18 calls in 30d. Want me to draft a GBP post for Dental Cleaning @ ₹299?",
                "cta": "binary_yes_no",
                "template_name": "vera_perf_dip_v1",
                "template_params": ["Dr. Meera", "2410 views", "Want me to draft?"],
                "rationale": "Grounded 30d metrics paired with active catalog offer.",
            }

    category = {
        "slug": "dentists",
        "voice": {"tone": "peer_clinical", "vocab_taboo": ["guaranteed"]},
        "peer_stats": {"avg_ctr": 0.03},
        "digest": [],
    }
    merchant = {
        "merchant_id": "m1",
        "category_slug": "dentists",
        "identity": {"name": "Dr. Meera's Dental Clinic", "owner_first_name": "Meera", "locality": "Lajpat Nagar", "city": "Delhi"},
        "performance": {"views": 2410, "calls": 18, "ctr": 0.021},
        "offers": [{"title": "Dental Cleaning @ ₹299", "status": "active"}],
    }
    trigger = {"id": "t1", "scope": "merchant", "kind": "perf_dip", "source": "internal", "merchant_id": "m1", "payload": {}, "urgency": 3, "suppression_key": "k1"}

    fake = FakeLLM()
    res = asyncio.run(compose_message(category, merchant, trigger, None, llm=fake))
    assert fake.calls == 2
    assert "8888" not in res["body"]
    assert "https://" not in res["body"]
    assert "2410" in res["body"]
