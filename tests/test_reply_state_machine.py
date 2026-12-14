"""Tests for /v1/reply multi-turn state machine (auto-reply, intent transition, hostile, curveball)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from bot import create_app
from conversation_handlers import respond
from vera.config import Settings


def _client() -> TestClient:
    return TestClient(create_app(Settings(llm_provider="deterministic", llm_api_key="")))


def test_auto_reply_escalation_same_conversation_and_cross_conv():
    client = _client()
    canned = "Thank you for contacting us! Our team will respond shortly."

    # Same conversation 3 turns
    r1 = client.post("/v1/reply", json={"conversation_id": "c_auto", "merchant_id": "m1", "from_role": "merchant", "message": canned, "received_at": "2026-04-26T10:00:00Z", "turn_number": 2})
    assert r1.json()["action"] == "send"

    r2 = client.post("/v1/reply", json={"conversation_id": "c_auto", "merchant_id": "m1", "from_role": "merchant", "message": canned, "received_at": "2026-04-26T10:05:00Z", "turn_number": 3})
    assert r2.json()["action"] == "wait"
    assert r2.json()["wait_seconds"] >= 3600

    r3 = client.post("/v1/reply", json={"conversation_id": "c_auto", "merchant_id": "m1", "from_role": "merchant", "message": canned, "received_at": "2026-04-26T10:10:00Z", "turn_number": 4})
    assert r3.json()["action"] == "end"

    # Cross-conversation pattern matching judge_simulator.py _auto_reply
    client2 = _client()
    ended = False
    for i in range(1, 5):
        resp = client2.post(
            "/v1/reply",
            json={"conversation_id": f"conv_auto_{i}", "merchant_id": "m2", "from_role": "merchant", "message": canned, "received_at": "2026-04-26T10:00:00Z", "turn_number": i + 1},
        ).json()
        if resp["action"] == "end":
            ended = True
            break
    assert ended is True


def test_intent_transition_switches_immediately_to_action():
    client = _client()
    r = client.post(
        "/v1/reply",
        json={"conversation_id": "conv_intent_1", "merchant_id": "m1", "from_role": "merchant", "message": "Ok lets do it. Whats next?", "received_at": "2026-04-26T10:00:00Z", "turn_number": 2},
    )
    data = r.json()
    assert data["action"] == "send"
    body_l = data["body"].lower()
    for q in ("would you", "do you", "can you tell", "what if", "how about"):
        assert q not in body_l
    assert any(a in body_l for a in ("done", "sending", "draft", "here", "confirm", "proceed", "next"))


def test_hostile_opt_out_ends_and_suppresses_merchant():
    client = _client()
    cat = {"slug": "dentists", "voice": {"tone": "peer_clinical"}, "peer_stats": {"avg_ctr": 0.03}, "digest": []}
    merch = {"merchant_id": "m_hostile", "category_slug": "dentists", "identity": {"name": "Smile", "owner_first_name": "Raj"}, "performance": {"views": 500, "calls": 5, "ctr": 0.02}}
    trg = {"id": "trg_h", "scope": "merchant", "kind": "perf_dip", "source": "internal", "merchant_id": "m_hostile", "payload": {}, "urgency": 3, "suppression_key": "sup_h", "expires_at": "2026-12-31T00:00:00Z"}

    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat, "delivered_at": "2026-04-26T10:00:00Z"})
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_hostile", "version": 1, "payload": merch, "delivered_at": "2026-04-26T10:00:00Z"})
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_h", "version": 1, "payload": trg, "delivered_at": "2026-04-26T10:00:00Z"})

    r = client.post(
        "/v1/reply",
        json={"conversation_id": "conv_hostile", "merchant_id": "m_hostile", "from_role": "merchant", "message": "Stop messaging me. This is useless spam.", "received_at": "2026-04-26T10:05:00Z", "turn_number": 2},
    )
    assert r.json()["action"] == "end"

    # Subsequent tick must suppress this opted-out merchant
    tick = client.post("/v1/tick", json={"now": "2026-04-26T10:10:00Z", "available_triggers": ["trg_h"]})
    assert tick.json()["actions"] == []


def test_off_topic_redirect_and_conversation_handler():
    client = _client()
    r = client.post(
        "/v1/reply",
        json={"conversation_id": "conv_gst", "merchant_id": "m1", "from_role": "merchant", "message": "Btw can you also help me file my GST this month?", "received_at": "2026-04-26T10:05:00Z", "turn_number": 2},
    )
    data = r.json()
    assert data["action"] == "send"
    assert "gst" in data["body"].lower() or "ca" in data["body"].lower()

    # Optional conversation_handlers.respond compatibility
    res = respond({"conversation_id": "c_sync", "merchant_id": "m1"}, "Mujhe magicpin judna hai")
    assert res["action"] == "send"
    assert "confirm" in res["body"].lower() or "proceed" in res["body"].lower()
