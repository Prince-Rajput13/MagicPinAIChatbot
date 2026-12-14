"""API contract tests for all 5 endpoints + teardown + idempotency + restraint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from bot import create_app
from vera.config import Settings


def _make_client() -> TestClient:
    settings = Settings(llm_provider="deterministic", llm_api_key="")
    return TestClient(create_app(settings))


SAMPLE_CATEGORY = {
    "slug": "dentists",
    "voice": {
        "tone": "peer_clinical",
        "register": "respectful_collegial",
        "vocab_allowed": ["fluoride varnish", "caries", "scaling"],
        "vocab_taboo": ["guaranteed", "100% safe", "best in city"],
    },
    "offer_catalog": [
        {"id": "den_001", "title": "Dental Cleaning @ ₹299", "value": "299", "type": "service_at_price"}
    ],
    "peer_stats": {"avg_rating": 4.4, "avg_ctr": 0.030, "avg_calls_30d": 12},
    "digest": [
        {
            "id": "d_2026W17_jida_fluoride",
            "kind": "research",
            "title": "3-month fluoride recall cuts caries recurrence 38% better than 6-month",
            "source": "JIDA Oct 2026, p.14",
            "trial_n": 2100,
            "summary": "Multi-center trial in high-risk adults.",
        }
    ],
    "seasonal_beats": [{"month_range": "Nov-Feb", "note": "exam-stress bruxism spike"}],
    "trend_signals": [{"query": "clear aligners delhi", "delta_yoy": 0.62}],
}

SAMPLE_MERCHANT = {
    "merchant_id": "m_001_drmeera",
    "category_slug": "dentists",
    "identity": {
        "name": "Dr. Meera's Dental Clinic",
        "city": "Delhi",
        "locality": "Lajpat Nagar",
        "verified": True,
        "languages": ["en", "hi"],
        "owner_first_name": "Meera",
    },
    "subscription": {"status": "active", "plan": "Pro", "days_remaining": 82},
    "performance": {"window_days": 30, "views": 2410, "calls": 18, "directions": 45, "ctr": 0.021},
    "offers": [{"id": "o_001", "title": "Dental Cleaning @ ₹299", "status": "active"}],
    "conversation_history": [],
    "customer_aggregate": {"total_unique_ytd": 540, "high_risk_adult_count": 124},
    "signals": ["stale_posts:22d", "ctr_below_peer_median"],
}

SAMPLE_CUSTOMER = {
    "customer_id": "c_001_priya",
    "merchant_id": "m_001_drmeera",
    "identity": {"name": "Priya", "language_pref": "hi-en mix"},
    "relationship": {"first_visit": "2025-11-04", "last_visit": "2026-05-12", "visits_total": 4},
    "state": "lapsed_soft",
    "preferences": {"preferred_slots": "weekday_evening", "channel": "whatsapp", "reminder_opt_in": True},
    "consent": {"opted_in_at": "2025-11-04", "scope": ["recall_reminders"]},
}

SAMPLE_TRIGGER_MERCHANT = {
    "id": "trg_001_research",
    "scope": "merchant",
    "kind": "research_digest",
    "source": "external",
    "merchant_id": "m_001_drmeera",
    "customer_id": None,
    "payload": {"category": "dentists", "top_item_id": "d_2026W17_jida_fluoride"},
    "urgency": 2,
    "suppression_key": "research:dentists:2026-W17",
    "expires_at": "2026-12-31T00:00:00Z",
}

SAMPLE_TRIGGER_CUSTOMER = {
    "id": "trg_002_recall",
    "scope": "customer",
    "kind": "recall_due",
    "source": "internal",
    "merchant_id": "m_001_drmeera",
    "customer_id": "c_001_priya",
    "payload": {
        "last_service_date": "2026-05-12",
        "available_slots": [{"label": "Wed 5 Nov, 6pm"}, {"label": "Thu 6 Nov, 5pm"}],
    },
    "urgency": 3,
    "suppression_key": "recall:c_001_priya:6mo",
    "expires_at": "2026-12-31T00:00:00Z",
}


def test_healthz_and_metadata():
    client = _make_client()
    r = client.get("/v1/healthz")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}

    m = client.get("/v1/metadata")
    assert m.status_code == 200
    md = m.json()
    for key in ("team_name", "team_members", "model", "approach", "contact_email", "version", "submitted_at"):
        assert key in md


def test_context_idempotency_version_bump_and_invalid_scope():
    client = _make_client()

    bad = client.post(
        "/v1/context",
        json={"scope": "unknown", "context_id": "x", "version": 1, "payload": {}, "delivered_at": "2026-04-26T10:00:00Z"},
    )
    assert bad.status_code == 400
    assert bad.json()["reason"] == "invalid_scope"

    ok = client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 1, "payload": SAMPLE_CATEGORY, "delivered_at": "2026-04-26T10:00:00Z"},
    )
    assert ok.status_code == 200
    assert ok.json()["accepted"] is True

    # Re-posting same version -> 409 stale_version
    dup = client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 1, "payload": SAMPLE_CATEGORY, "delivered_at": "2026-04-26T10:00:00Z"},
    )
    assert dup.status_code == 409
    assert dup.json()["reason"] == "stale_version"
    assert dup.json()["current_version"] == 1

    # Higher version -> atomic replace
    updated_cat = dict(SAMPLE_CATEGORY)
    updated_cat["digest"] = SAMPLE_CATEGORY["digest"] + [
        {"id": "d_new", "kind": "compliance", "title": "DCI new dose limit 1.0 mSv", "source": "DCI circular 2026"}
    ]
    v2 = client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 2, "payload": updated_cat, "delivered_at": "2026-04-26T10:05:00Z"},
    )
    assert v2.status_code == 200
    assert v2.json()["accepted"] is True


def test_tick_merchant_customer_and_suppression_and_teardown():
    client = _make_client()
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": SAMPLE_CATEGORY, "delivered_at": "2026-04-26T10:00:00Z"})
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera", "version": 1, "payload": SAMPLE_MERCHANT, "delivered_at": "2026-04-26T10:00:00Z"})
    client.post("/v1/context", json={"scope": "customer", "context_id": "c_001_priya", "version": 1, "payload": SAMPLE_CUSTOMER, "delivered_at": "2026-04-26T10:00:00Z"})
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_001_research", "version": 1, "payload": SAMPLE_TRIGGER_MERCHANT, "delivered_at": "2026-04-26T10:00:00Z"})

    # Tick 1 -> merchant research digest
    t1 = client.post("/v1/tick", json={"now": "2026-04-26T10:30:00Z", "available_triggers": ["trg_001_research"]})
    assert t1.status_code == 200
    actions1 = t1.json()["actions"]
    assert len(actions1) == 1
    act1 = actions1[0]
    for field in ("conversation_id", "merchant_id", "send_as", "trigger_id", "template_name", "template_params", "body", "cta", "suppression_key", "rationale"):
        assert field in act1
    assert act1["send_as"] == "vera"
    assert "JIDA Oct 2026" in act1["body"]
    assert "2100" in act1["body"] or "2,100" in act1["body"]

    # Re-ticking same trigger -> suppressed
    t1_dup = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_001_research"]})
    assert t1_dup.json()["actions"] == []

    # Tick 2 -> customer recall
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_002_recall", "version": 1, "payload": SAMPLE_TRIGGER_CUSTOMER, "delivered_at": "2026-04-26T10:40:00Z"})
    t2 = client.post("/v1/tick", json={"now": "2026-04-26T10:45:00Z", "available_triggers": ["trg_002_recall"]})
    actions2 = t2.json()["actions"]
    assert len(actions2) == 1
    act2 = actions2[0]
    assert act2["send_as"] == "merchant_on_behalf"
    assert act2["customer_id"] == "c_001_priya"
    assert "Priya" in act2["body"]
    assert "Wed 5 Nov, 6pm" in act2["body"]

    # Expired trigger -> skipped
    expired_trg = dict(SAMPLE_TRIGGER_MERCHANT, id="trg_exp", suppression_key="exp:1", expires_at="2026-01-01T00:00:00Z")
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_exp", "version": 1, "payload": expired_trg, "delivered_at": "2026-04-26T10:00:00Z"})
    t_exp = client.post("/v1/tick", json={"now": "2026-04-26T10:50:00Z", "available_triggers": ["trg_exp"]})
    assert t_exp.json()["actions"] == []

    # Teardown resets everything
    td = client.post("/v1/teardown")
    assert td.status_code == 200
    assert td.json()["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
