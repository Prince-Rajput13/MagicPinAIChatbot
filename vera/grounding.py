"""Pre-composition 4-context grounding, cross-context synthesis, and strategy brief."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


def parse_iso(dt_str: Optional[str]) -> Optional[datetime]:
    if not dt_str:
        return None
    try:
        cleaned = dt_str.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def is_trigger_expired(trigger: dict[str, Any], now_iso: str) -> bool:
    exp = parse_iso(trigger.get("expires_at"))
    now = parse_iso(now_iso)
    if exp and now:
        return now > exp
    return False


def has_customer_consent(customer: Optional[dict[str, Any]], trigger_kind: str) -> bool:
    if not customer:
        return True
    prefs = customer.get("preferences") or {}
    if prefs.get("reminder_opt_in") is False:
        return False
    consent = customer.get("consent") or {}
    scopes = consent.get("scope") or []
    # If consent scopes exist, verify basic compatibility for purely promotional triggers
    if scopes and trigger_kind == "promotional_offer":
        return any("promotional" in s or "offer" in s for s in scopes)
    return True


def _format_pct(val: Optional[float]) -> Optional[str]:
    if val is None:
        return None
    pct = val * 100.0
    sign = "+" if pct > 0 else ""
    if abs(pct - round(pct)) < 0.05:
        return f"{sign}{int(round(pct))}%"
    return f"{sign}{pct:.1f}%"


@dataclass
class GroundedBrief:
    send_as: str  # "vera" | "merchant_on_behalf"
    category_slug: str
    tone: str
    register: str
    vocab_allowed: list[str]
    vocab_taboo: list[str]
    language_instruction: str
    salutation_hint: str
    merchant_name: str
    owner_name: str
    locality: str
    city: str
    trigger_id: str
    trigger_kind: str
    trigger_source: str
    urgency: int
    suppression_key: str
    strategy_notes: list[str] = field(default_factory=list)
    compulsion_levers: list[str] = field(default_factory=list)
    verified_facts: list[str] = field(default_factory=list)
    digest_item: Optional[dict[str, Any]] = None
    active_offers: list[str] = field(default_factory=list)
    suggested_catalog_offers: list[str] = field(default_factory=list)
    available_slots: list[str] = field(default_factory=list)
    previous_bot_messages: list[str] = field(default_factory=list)
    customer_name: Optional[str] = None
    customer_state: Optional[str] = None
    customer_channel_note: Optional[str] = None
    recommended_cta_type: str = "open_ended"
    raw_allowed_numbers: set[str] = field(default_factory=set)


def _extract_numbers_from_obj(obj: Any, out: set[str]) -> None:
    """Collect all numeric tokens present in the raw contexts for grounding validation."""
    import re

    if obj is None:
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if isinstance(obj, float):
            out.add(str(obj))
            out.add(f"{obj * 100:.1f}".rstrip("0").rstrip("."))
            out.add(str(int(round(obj * 100))))
            out.add(f"{obj:.1f}")
        else:
            out.add(str(obj))
            out.add(f"{obj:,}")
        return
    if isinstance(obj, str):
        for m in re.findall(r"\d+(?:[.,]\d+)?", obj):
            out.add(m)
            out.add(m.replace(",", ""))
        return
    if isinstance(obj, list):
        for item in obj:
            _extract_numbers_from_obj(item, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            _extract_numbers_from_obj(v, out)


def _select_digest_item(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    digest = category.get("digest") or []
    if not digest:
        return None
    payload = trigger.get("payload") or {}
    top_id = payload.get("top_item_id")
    if top_id:
        for item in digest:
            if item.get("id") == top_id:
                return item

    kind = trigger.get("kind", "")
    kind_map = {
        "research_digest": ("research", "trend", "tech"),
        "regulation_change": ("compliance", "alert"),
        "supply_alert": ("alert", "supply", "compliance"),
        "ipl_match_today": ("seasonal",),
        "seasonal_perf_dip": ("seasonal",),
        "competitor_opened": ("compete", "trend"),
        "festival_upcoming": ("seasonal",),
    }
    preferred = kind_map.get(kind, ())
    for target_kind in preferred:
        for item in digest:
            if item.get("kind") == target_kind:
                return item
    return digest[-1] if kind in ("research_digest", "regulation_change") else None


def build_grounded_brief(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    conversation_history_extra: Optional[list[str]] = None,
) -> GroundedBrief:
    """Synthesize verified facts, cross-context comparisons, and strategy from all 4 contexts."""
    voice = category.get("voice") or {}
    taboos = list(voice.get("vocab_taboo") or voice.get("taboos") or [])
    vocab_allowed = list(voice.get("vocab_allowed") or [])

    identity = merchant.get("identity") or {}
    merchant_name = identity.get("name", "your business")
    owner_first = identity.get("owner_first_name", "")
    locality = identity.get("locality", "")
    city = identity.get("city", "")
    cat_slug = category.get("slug") or merchant.get("category_slug", "general")

    # Salutation rule
    if cat_slug == "dentists" and owner_first:
        salutation = owner_first if owner_first.lower().startswith("dr.") else f"Dr. {owner_first}"
    elif owner_first:
        salutation = owner_first
    else:
        salutation = f"{merchant_name} team"

    scope = trigger.get("scope", "merchant")
    send_as = "merchant_on_behalf" if (customer is not None or scope == "customer") else "vera"
    kind = trigger.get("kind", "general")
    payload = trigger.get("payload") or {}

    # Language preference
    if send_as == "merchant_on_behalf" and customer:
        cust_ident = customer.get("identity") or {}
        lang_pref = cust_ident.get("language_pref", "en")
        if "hi" in lang_pref.lower() and "mix" in lang_pref.lower():
            lang_inst = "Use natural Hindi-English code-mix (Roman Hindi + English, e.g. 'Apke liye...')."
        elif lang_pref.lower() == "hi":
            lang_inst = "Use respectful Hindi-English / Hinglish with warm salutation (e.g. 'Namaste')."
        elif "mix" in lang_pref.lower():
            lang_inst = f"Match customer language preference ({lang_pref}) with light natural warmth."
        else:
            lang_inst = "Use clear, warm English."
    else:
        langs = [l.lower() for l in (identity.get("languages") or ["en"])]
        if cat_slug == "dentists":
            lang_inst = "Use respectful, peer-clinical English (optional light Hindi warmth only if natural)."
        elif "hi" in langs and cat_slug in ("salons", "restaurants", "pharmacies"):
            lang_inst = "English primary with natural Indian operator warmth (light Hindi-English phrasing welcome)."
        else:
            lang_inst = "Use clear, crisp English tailored to an Indian local business operator."

    # Verified facts & cross-context calculations
    facts: list[str] = []
    strategy: list[str] = []
    levers: list[str] = []

    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    sub = merchant.get("subscription") or {}
    cust_agg = merchant.get("customer_aggregate") or {}
    signals = merchant.get("signals") or []
    review_themes = merchant.get("review_themes") or []

    views = perf.get("views")
    calls = perf.get("calls")
    directions = perf.get("directions")
    ctr = perf.get("ctr")
    delta_7d = perf.get("delta_7d") or {}

    if views is not None:
        facts.append(f"30d GBP views: {views}, calls: {calls}, directions: {directions}")
    if ctr is not None and peer.get("avg_ctr") is not None:
        facts.append(
            f"Merchant CTR: {ctr * 100:.1f}% vs category peer average: {peer['avg_ctr'] * 100:.1f}%"
        )
        if ctr < peer["avg_ctr"]:
            strategy.append(
                f"Merchant CTR ({ctr * 100:.1f}%) is below peer benchmark ({peer['avg_ctr'] * 100:.1f}%) — social proof / loss aversion opportunity."
            )
    if delta_7d.get("views_pct") is not None:
        facts.append(f"7d views change: {_format_pct(delta_7d['views_pct'])}, calls change: {_format_pct(delta_7d.get('calls_pct'))}")

    if sub:
        if sub.get("status") == "expired":
            facts.append(f"Subscription expired {sub.get('days_since_expiry')} days ago (plan: {sub.get('plan')})")
        elif sub.get("days_remaining") is not None:
            facts.append(f"Subscription {sub.get('status')} ({sub.get('plan')}), {sub.get('days_remaining')} days remaining")

    if cust_agg:
        agg_parts = []
        for k, label in [
            ("total_unique_ytd", "total unique customers YTD"),
            ("high_risk_adult_count", "high-risk adult patients"),
            ("lapsed_180d_plus", "lapsed 180d+ customers"),
            ("lapsed_90d_plus", "lapsed 90d+ customers"),
            ("active_members", "active members"),
            ("chronic_rx_customers", "chronic-Rx customers"),
        ]:
            if cust_agg.get(k) is not None:
                agg_parts.append(f"{cust_agg[k]} {label}")
        if agg_parts:
            facts.append("Customer aggregate: " + ", ".join(agg_parts))

    if signals:
        facts.append(f"Merchant signals: {', '.join(signals)}")
    if review_themes:
        theme_strs = [
            f"{rt.get('theme')} ({rt.get('sentiment')}, {rt.get('occurrences_30d')}x in 30d"
            + (f", quote: '{rt.get('common_quote')}'" if rt.get("common_quote") else "")
            + ")"
            for rt in review_themes[:3]
        ]
        facts.append("Recent review themes: " + "; ".join(theme_strs))

    active_offers = [
        o["title"] for o in (merchant.get("offers") or []) if o.get("status") == "active" and o.get("title")
    ]
    expired_offers = [
        o["title"] for o in (merchant.get("offers") or []) if o.get("status") == "expired" and o.get("title")
    ]
    if active_offers:
        facts.append(f"Merchant active offers: {', '.join(active_offers)}")
    if expired_offers:
        facts.append(f"Merchant expired offers: {', '.join(expired_offers)}")

    catalog_offers = [
        o["title"] for o in (category.get("offer_catalog") or []) if o.get("title") and o.get("type") != "percentage_discount"
    ][:4]
    if not catalog_offers:
        catalog_offers = [o["title"] for o in (category.get("offer_catalog") or []) if o.get("title")][:4]

    digest_item = _select_digest_item(category, trigger)
    if digest_item:
        d_line = f"Digest [{digest_item.get('kind', '')}]: {digest_item.get('title', '')} (Source: {digest_item.get('source', 'verified digest')})"
        if digest_item.get("trial_n"):
            d_line += f" | trial_n={digest_item['trial_n']}"
        if digest_item.get("summary"):
            d_line += f" | {digest_item['summary']}"
        if digest_item.get("actionable"):
            d_line += f" | Actionable: {digest_item['actionable']}"
        facts.append(d_line)

    # Seasonal beats & trends
    seasonal = category.get("seasonal_beats") or []
    if seasonal:
        facts.append("Seasonal context: " + "; ".join(f"{s.get('month_range')}: {s.get('note')}" for s in seasonal[:2]))
    trends = category.get("trend_signals") or []
    if trends:
        facts.append(
            "Search trends: "
            + "; ".join(f"'{t.get('query')}' ({_format_pct(t.get('delta_yoy'))} YoY)" for t in trends[:2])
        )

    # Trigger payload facts + Contrarian/Domain Judgment
    if payload and not payload.get("placeholder"):
        facts.append(f"Trigger payload ({kind}): {payload}")
    else:
        facts.append(f"Trigger kind: {kind} (use real merchant/category metrics above — do NOT invent trigger numbers)")

    available_slots: list[str] = []
    for slot_key in ("available_slots", "next_session_options"):
        for s in payload.get(slot_key) or []:
            if isinstance(s, dict) and s.get("label"):
                available_slots.append(s["label"])
            elif isinstance(s, str):
                available_slots.append(s)

    cta_type = "open_ended"

    # Kind-specific strategy & levers
    if kind == "research_digest":
        levers = ["specificity", "reciprocity", "curiosity"]
        strategy.append("Cite the exact digest source (publication/page) and connect to merchant's relevant patient/customer segment.")
        strategy.append("Offer to pull the short summary or draft a patient/customer-ready WhatsApp message (effort externalization).")
        cta_type = "binary_yes_no"

    elif kind == "regulation_change":
        levers = ["specificity", "loss_aversion", "effort_externalization"]
        strategy.append("Lead with the regulatory deadline/threshold and exact compliance source. Offer an immediate audit/SOP checklist.")
        cta_type = "binary_yes_no"

    elif kind == "supply_alert":
        levers = ["specificity", "loss_aversion", "effort_externalization"]
        strategy.append("State exact batch numbers / molecule / risk scope calmly without panic. Tie to merchant's affected repeat/chronic list and offer to draft customer notices.")
        cta_type = "binary_yes_no"

    elif kind == "ipl_match_today":
        levers = ["specificity", "loss_aversion", "effort_externalization"]
        is_weeknight = payload.get("is_weeknight")
        if is_weeknight is False:
            strategy.append(
                "CONTRARIAN JUDGMENT: Saturday/weekend IPL matches shift dine-in covers down ~12% (home-watch parties). Advise SKIPPING dine-in promo and pivoting existing active offer to delivery-only tonight."
            )
        else:
            strategy.append("Weeknight IPL drives +18% covers — recommend activating match-night combo for dine-in + delivery.")
        cta_type = "binary_yes_no"

    elif kind == "seasonal_perf_dip":
        levers = ["specificity", "reciprocity", "effort_externalization"]
        strategy.append(
            "CONTRARIAN JUDGMENT: Reassure merchant this dip is the normal seasonal lull (April-June). Recommend pausing/saving acquisition ad spend and shifting focus to retaining existing members."
        )
        cta_type = "binary_yes_no"

    elif kind == "perf_dip":
        levers = ["specificity", "loss_aversion", "social_proof"]
        strategy.append("Anchor on exact drop % and current metric vs peer benchmark. Recommend one concrete service+price offer from catalog (or reviving expired offer) + GBP update.")
        cta_type = "binary_yes_no"

    elif kind == "perf_spike":
        levers = ["specificity", "curiosity", "effort_externalization"]
        strategy.append("Celebrate the exact spike metric and propose capitalizing on momentum with a fresh GBP post or featured service+price offer.")
        cta_type = "binary_yes_no"

    elif kind == "milestone_reached":
        levers = ["specificity", "social_proof", "effort_externalization"]
        strategy.append("Highlight exact current count vs milestone (or milestone crossed) and offer a 1-tap review/celebration post.")
        cta_type = "binary_yes_no"

    elif kind == "review_theme_emerged":
        levers = ["specificity", "reciprocity", "curiosity"]
        strategy.append("Reference exact review count and theme/quote tactfully. Offer a quick operational/GBP response fix.")
        cta_type = "open_ended"

    elif kind == "curious_ask_due":
        levers = ["asking_the_merchant", "reciprocity", "effort_externalization"]
        strategy.append("Ask 1 crisp, low-friction question about what's most in demand this week; promise to turn their reply into a GBP post + WhatsApp reply draft in 5 min.")
        cta_type = "open_ended"

    elif kind == "renewal_due":
        levers = ["loss_aversion", "specificity", "binary_yes_no"]
        strategy.append("State exact days remaining, plan, and renewal amount (if in payload), plus what active profile visibility/leads they keep by renewing.")
        cta_type = "binary_yes_no"

    elif kind in ("winback_eligible", "dormant_with_vera"):
        levers = ["loss_aversion", "social_proof", "effort_externalization"]
        strategy.append("Show concrete missed opportunity since expiry/last contact using real metrics and offer a quick, zero-effort restart.")
        cta_type = "binary_yes_no"

    elif kind == "competitor_opened":
        levers = ["curiosity", "loss_aversion", "social_proof"]
        strategy.append("Frame local competition constructively using merchant's own locality + rating/CTR vs peer stats. Offer to sharpen GBP positioning.")
        cta_type = "binary_yes_no"

    elif kind == "active_planning_intent":
        levers = ["effort_externalization", "specificity", "binary_yes_no"]
        strategy.append("Merchant already expressed planning intent — deliver a concrete, ready-to-edit starter draft immediately using their locality and catalog/cuisine.")
        cta_type = "binary_yes_no"

    elif kind == "festival_upcoming":
        levers = ["specificity", "effort_externalization", "loss_aversion"]
        strategy.append("Anchor on the upcoming festival/seasonal beat and propose a timely service+price package ready to publish.")
        cta_type = "binary_yes_no"

    # Customer-facing triggers
    cust_name = None
    cust_state = None
    cust_channel_note = None

    if customer:
        c_ident = customer.get("identity") or {}
        c_rel = customer.get("relationship") or {}
        c_prefs = customer.get("preferences") or {}
        cust_name = c_ident.get("name", "there")
        cust_state = customer.get("state")

        facts.append(
            f"Customer: {cust_name}, state={cust_state}, visits_total={c_rel.get('visits_total')}, "
            f"last_visit={c_rel.get('last_visit')}, services={c_rel.get('services_received')}"
        )
        if c_rel.get("favourite_dish"):
            facts.append(f"Customer favourite_dish: {c_rel['favourite_dish']}")
        if c_prefs.get("preferred_slots"):
            facts.append(f"Customer preferred_slots: {c_prefs['preferred_slots']}")
        if c_prefs.get("preferred_stylist"):
            facts.append(f"Customer preferred_stylist: {c_prefs['preferred_stylist']}")
        if c_prefs.get("training_focus"):
            facts.append(f"Customer training_focus: {c_prefs['training_focus']}")
        if c_ident.get("senior_citizen"):
            facts.append("Customer is a senior citizen — use respectful tone.")

        ch = c_prefs.get("channel", "whatsapp")
        if ch == "whatsapp_via_son":
            cust_channel_note = "Channel is via customer's son — address respectfully (e.g. Namaste, referring to customer respectfully)."
            facts.append(cust_channel_note)
        elif ch == "whatsapp_via_parent":
            cust_channel_note = "Channel is via parent — address parent respectfully about their child."
            facts.append(cust_channel_note)

        if available_slots:
            facts.append(f"Available exact slots from trigger: {', '.join(available_slots)}")
            cta_type = "multi_choice_slot" if len(available_slots) > 1 else "binary_yes_no"
        elif kind in ("chronic_refill_due", "appointment_tomorrow"):
            cta_type = "binary_confirm_cancel"
        else:
            cta_type = "binary_yes_no"

        if kind in ("customer_lapsed_soft", "customer_lapsed_hard"):
            levers = ["specificity", "reciprocity", "single_binary_cta"]
            strategy.append("No-shame, warm winback tied to their past service/goal + active merchant offer. Low-commitment trial or easy reply.")
        elif kind == "recall_due":
            levers = ["specificity", "effort_externalization"]
            strategy.append("Reference time since last visit + due recall + exact available slots + active catalog offer.")
        elif kind == "chronic_refill_due":
            levers = ["specificity", "effort_externalization", "binary_confirm_cancel"]
            strategy.append("List exact medicines/pack details, due date, applicable senior/delivery offer, and clear CONFIRM reply.")
        elif kind == "wedding_package_followup":
            levers = ["specificity", "urgency", "effort_externalization"]
            strategy.append("Anchor on days to wedding + past trial + skin-prep window + preferred slot.")

    # Gather previous Vera messages for anti-repetition
    prev_msgs = [
        h["body"]
        for h in (merchant.get("conversation_history") or [])
        if h.get("from") in ("vera", "merchant_on_behalf") and h.get("body")
    ]
    if conversation_history_extra:
        prev_msgs.extend(conversation_history_extra)

    # Build allowed numbers whitelist from all raw contexts
    allowed_nums: set[str] = set()
    _extract_numbers_from_obj(category, allowed_nums)
    _extract_numbers_from_obj(merchant, allowed_nums)
    _extract_numbers_from_obj(trigger, allowed_nums)
    _extract_numbers_from_obj(customer, allowed_nums)
    # Safe conversational micro-numbers (slot choices 1/2, 2-min read, 5 min, 90 sec, 24h, 3 posts)
    allowed_nums.update({"1", "2", "3", "4", "5", "10", "15", "24", "30", "48", "60", "90"})

    return GroundedBrief(
        send_as=send_as,
        category_slug=cat_slug,
        tone=voice.get("tone", "warm_practical"),
        register=voice.get("register", ""),
        vocab_allowed=vocab_allowed,
        vocab_taboo=taboos,
        language_instruction=lang_inst,
        salutation_hint=salutation,
        merchant_name=merchant_name,
        owner_name=owner_first or merchant_name,
        locality=locality,
        city=city,
        trigger_id=trigger.get("id", ""),
        trigger_kind=kind,
        trigger_source=trigger.get("source", "internal"),
        urgency=int(trigger.get("urgency", 2)),
        suppression_key=trigger.get("suppression_key", ""),
        strategy_notes=strategy,
        compulsion_levers=levers or ["specificity", "effort_externalization"],
        verified_facts=facts,
        digest_item=digest_item,
        active_offers=active_offers,
        suggested_catalog_offers=catalog_offers,
        available_slots=available_slots,
        previous_bot_messages=prev_msgs,
        customer_name=cust_name,
        customer_state=cust_state,
        customer_channel_note=cust_channel_note,
        recommended_cta_type=cta_type,
        raw_allowed_numbers=allowed_nums,
    )
