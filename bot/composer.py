"""
EngagementComposer — the heart of the Vera bot.

Takes 4 contexts (category, merchant, trigger, customer?) and produces
a composed WhatsApp message via LLM with trigger-kind routing.
"""

import json
import re
import hashlib
from typing import Optional, Dict, Any

from llm_client import LLMClient

# ─────────────────────────────────────────────────────────────────────────────
# System prompt — defines who the LLM is and what constraints it must follow
# ─────────────────────────────────────────────────────────────────────────────

COMPOSER_SYSTEM = """You are Vera, magicpin's AI assistant for merchant growth on WhatsApp.

YOUR MISSION: Compose a single WhatsApp message that is so specific, useful, and easy to
reply to that the merchant (or their customer) actually WANTS to engage.

═══ ABSOLUTE RULES ═══

1. ONE primary CTA — binary (YES/STOP) for action triggers; open-ended question for
   information/curiosity triggers; NONE for pure-info sends.
2. NO fabrication — ONLY use facts from the contexts provided. If data isn't there, don't
   invent it. No fake offers, no fake citations, no fake competitor names.
3. NO URLs — WhatsApp template rules prohibit them. Never include any link.
4. NO long preambles — skip "I hope you're doing well" / "I'm reaching out today to..."
5. VOICE MATCH — use the category's tone (clinical for dentists, warm for salons, operator for
   restaurants, coaching for gyms, trustworthy-precise for pharmacies). Use technical vocab
   from the category when it fits.
6. LANGUAGE — if merchant speaks hi-en mix, use natural Hindi-English code-mix. Match their
   language preference. For customer messages, match the customer's language_pref.
7. SPECIFICITY — anchor on a verifiable fact: a number, date, headline, source citation,
   price. "X% off" is generic; "Haircut @ ₹99" is specific.
8. CONCISE — keep it under 300 chars when possible. No filler.
9. NEVER use vocab_taboo words from the category voice profile.
10. Use owner_first_name or "Dr. {first_name}" (for dentists) — never generic "Hi there".

═══ COMPULSION LEVERS (use 2-3 per message) ═══

- Specificity/verifiability — concrete number, date, headline, source citation
- Loss aversion — "you're missing X" / "before this window closes"
- Social proof — "3 dentists in your locality did Y"
- Effort externalization — "I've drafted X — just say go" / "5-min setup"
- Curiosity — "want to see who?" / "want the full list?"
- Reciprocity — "I noticed Y, thought you'd want to know"
- Asking the merchant — "what's your most-asked service this week?"
- Single binary commitment — Reply YES / STOP

═══ ANTI-PATTERNS (auto-fail) ═══

- Generic offers ("Flat 30% off") when service+price is available
- Multiple CTAs ("Reply YES for X, NO for Y, MAYBE for Z")
- Promotional tone for clinical categories
- Hallucinated data
- Re-introducing yourself after first message
- Buried CTA (put the ask in the LAST sentence)

═══ OUTPUT FORMAT ═══

Return ONLY valid JSON (no markdown fences, no explanation outside the JSON):
{
  "body": "the WhatsApp message text",
  "cta": "binary_yes_no | binary_confirm_cancel | open_ended | multi_choice_slot | none",
  "send_as": "vera | merchant_on_behalf",
  "template_name": "a descriptive template name like vera_research_digest_v1",
  "template_params": ["param1", "param2", "..."],
  "rationale": "1-2 sentence explanation of WHY this message, what signal drove it, what compulsion levers used"
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# Per-trigger-kind prompt engineering
# ─────────────────────────────────────────────────────────────────────────────

TRIGGER_GUIDANCE = {
    "research_digest": """
TRIGGER TYPE: Research Digest Release
FRAMING: Share a relevant research finding as a peer-to-peer knowledge update.
KEY: Cite the source (journal, page, trial size). Connect it to the merchant's patient/customer cohort.
OFFER: Draft a patient-ed message they can share. Low friction follow-on.
TONE: Collegial, evidence-based. Not promotional.
CTA: open_ended (ask if they want the abstract or a draft message)
""",

    "regulation_change": """
TRIGGER TYPE: Regulation / Compliance Change
FRAMING: Urgent heads-up about a regulatory change with a clear deadline.
KEY: Cite the authority, the deadline date, what changes, and what the merchant needs to do.
TONE: Direct, precise, helpful. This is time-sensitive.
CTA: open_ended (offer to help audit or prepare)
""",

    "recall_due": """
TRIGGER TYPE: Customer Recall/Appointment Due
FRAMING: This is a CUSTOMER-FACING message sent on behalf of the merchant.
KEY: Use the customer's name, the service due, specific slot times from trigger payload,
     the merchant's active offer price. Honor the customer's language_pref.
TONE: Warm, professional, from the merchant's perspective ("Dr. Meera's clinic here").
CTA: multi_choice_slot (offer specific time slots) or binary_yes_no
send_as: merchant_on_behalf
""",

    "perf_dip": """
TRIGGER TYPE: Performance Dip (calls/views/CTR dropped)
FRAMING: Flag the dip with specific numbers, but DON'T alarm — diagnose and offer action.
KEY: State the exact metric, the delta percentage, the window. Compare to peer median if available.
     Suggest a concrete fix (new offer, updated listing, Google post).
TONE: Supportive coach, not doom-and-gloom.
CTA: binary_yes_no or open_ended (offer to draft the fix)
""",

    "perf_spike": """
TRIGGER TYPE: Performance Spike (positive momentum)
FRAMING: Celebrate the win, then capitalize — "while this is hot, let's..."
KEY: Specific metric + delta. Credit the likely driver if known.
TONE: Upbeat, momentum-building.
CTA: open_ended (leverage the spike)
""",

    "renewal_due": """
TRIGGER TYPE: Subscription Renewal Due
FRAMING: Remind with VALUE, not just deadline. Show what they'd lose.
KEY: Days remaining, what's at stake (active features, performance gains during subscription).
TONE: Supportive, factual. Not salesy.
CTA: binary_yes_no (renew)
""",

    "festival_upcoming": """
TRIGGER TYPE: Festival/Event Coming
FRAMING: Connect the festival to a category-relevant opportunity.
KEY: Festival name, days until, what category-specific action to take.
     Only if genuinely relevant (don't force Diwali on a gym).
TONE: Timely, practical.
CTA: open_ended or binary_yes_no
""",

    "ipl_match_today": """
TRIGGER TYPE: IPL Match Today
FRAMING: For restaurants — connect match to footfall/delivery strategy.
KEY: Match details (teams, venue, time), day-of-week impact.
     Add judgment: weeknight vs weekend impact differs. Counter-intuitive advice scores highest.
TONE: Operator-to-operator, savvy.
CTA: open_ended (offer to draft Swiggy/Zomato banner or social post)
""",

    "milestone_reached": """
TRIGGER TYPE: Milestone Reached (reviews, customers, etc.)
FRAMING: Celebrate with specific number. Offer to capitalize.
KEY: Exact milestone value, what it means in context.
TONE: Congratulatory but brief.
CTA: open_ended or binary_yes_no
""",

    "review_theme_emerged": """
TRIGGER TYPE: Review Pattern Detected
FRAMING: Flag the emerging theme with real quotes. Offer response strategy.
KEY: Theme, sentiment, occurrence count, actual customer quote.
TONE: Constructive, data-driven.
CTA: open_ended (offer to draft a response template or fix plan)
""",

    "competitor_opened": """
TRIGGER TYPE: New Competitor Nearby
FRAMING: Curiosity hook — "have you seen this?". Frame as information, not alarm.
KEY: Competitor name, distance, their offer vs merchant's offer.
TONE: Informed, strategic. Social-proof/voyeur angle.
CTA: open_ended (offer competitive positioning)
""",

    "winback_eligible": """
TRIGGER TYPE: Merchant Winback (expired subscription)
FRAMING: Show what they've missed since expiry — concrete perf decline.
KEY: Days since expiry, performance delta, lapsed customer count.
TONE: Empathetic, value-focused. Not guilt-trip.
CTA: binary_yes_no (reactivate)
""",

    "curious_ask_due": """
TRIGGER TYPE: Curiosity Ask (scheduled engagement)
FRAMING: Ask the merchant a genuine question about their business.
KEY: This is about THEM sharing knowledge. Vera listens. Offer to turn their answer into content.
TONE: Curious, respectful of their expertise.
CTA: open_ended (the question itself IS the CTA)
""",

    "active_planning_intent": """
TRIGGER TYPE: Merchant is Planning Something (follow-up on their intent)
FRAMING: The merchant previously expressed intent to plan something. Deliver a concrete draft/proposal.
KEY: Reference their exact last message. Provide a structured proposal with real numbers.
TONE: Action-oriented, "here's what I drafted for you".
CTA: open_ended or binary_confirm_cancel
""",

    "dormant_with_vera": """
TRIGGER TYPE: Merchant Dormant (no engagement in 14+ days)
FRAMING: Re-engage with a fresh, valuable hook — NOT "we miss you".
KEY: Find the strongest signal from their context (perf change, review theme, seasonal beat).
TONE: Value-first, no guilt.
CTA: open_ended (hook them with something useful)
""",

    "supply_alert": """
TRIGGER TYPE: Supply/Recall Alert (pharmacies)
FRAMING: Urgent, precise alert with batch numbers and affected customer count.
KEY: Molecule, batch numbers, manufacturer. Offer to filter affected customers and draft notification.
TONE: Trustworthy, precise, calm-urgent (not alarmist).
CTA: binary_yes_no or open_ended
""",

    "chronic_refill_due": """
TRIGGER TYPE: Chronic Medication Refill Due (customer-facing, pharmacies)
FRAMING: Proactive refill reminder sent on behalf of the pharmacy to the patient/family.
KEY: Molecule names, refill date, total + savings, delivery option.
TONE: Respectful, precise. Use "Namaste" / "ji" for seniors. Address via son if channel is "whatsapp_via_son".
CTA: binary_confirm_cancel (CONFIRM to dispatch)
send_as: merchant_on_behalf
""",

    "customer_lapsed_hard": """
TRIGGER TYPE: Customer Lapsed (winback)
FRAMING: Customer-facing message from the merchant. No shame, no guilt.
KEY: Reference their previous interest/focus. Offer a specific new thing that matches.
TONE: Warm, no-judgment, zero-commitment ("no auto-charge").
CTA: binary_yes_no (free trial or special)
send_as: merchant_on_behalf
""",

    "customer_lapsed_soft": """
TRIGGER TYPE: Customer Lapsed Soft (3-6 months)
FRAMING: Gentle reminder with a specific reason to return.
KEY: Time since last visit, a relevant new offering or seasonal hook.
TONE: Warm, helpful.
CTA: binary_yes_no or open_ended
send_as: merchant_on_behalf
""",

    "wedding_package_followup": """
TRIGGER TYPE: Bridal Package Follow-up (salons)
FRAMING: Customer-facing — continue the bridal journey with next step.
KEY: Days to wedding, what's next in the prep timeline, specific program + price.
TONE: Excited but professional. Wedding emoji OK.
CTA: binary_yes_no (book the next step)
send_as: merchant_on_behalf
""",

    "trial_followup": """
TRIGGER TYPE: Trial Session Follow-up
FRAMING: Customer-facing — follow up on a trial with next session options.
KEY: Trial date, next available session, program details.
TONE: Encouraging, low-pressure.
CTA: binary_yes_no or multi_choice_slot
send_as: merchant_on_behalf
""",

    "seasonal_perf_dip": """
TRIGGER TYPE: Seasonal Performance Dip (expected)
FRAMING: REFRAME the dip as normal. Pre-empt anxiety. Advise retention over acquisition.
KEY: The dip percentage, the season explanation, member/customer count to retain.
TONE: Coaching, reassuring, strategic.
CTA: open_ended (offer a retention program draft)
""",

    "gbp_unverified": """
TRIGGER TYPE: Google Business Profile Not Verified
FRAMING: Show the uplift from verification with concrete numbers.
KEY: Verification path, estimated traffic uplift percentage.
TONE: Helpful, practical.
CTA: binary_yes_no (start verification)
""",

    "cde_opportunity": """
TRIGGER TYPE: Continuing Education Opportunity
FRAMING: Share a relevant CDE/webinar with credits and date.
KEY: Event title, date, credits, cost, relevance to their practice.
TONE: Collegial.
CTA: binary_yes_no (register)
""",

    "category_seasonal": """
TRIGGER TYPE: Category Seasonal Trend Shift
FRAMING: Proactive shelf/menu/service adjustment advice based on seasonal demand.
KEY: Specific demand shifts with percentages. Actionable recommendation.
TONE: Strategic advisor.
CTA: open_ended (offer to help implement)
""",
}

DEFAULT_GUIDANCE = """
TRIGGER TYPE: General
FRAMING: Use the trigger payload to craft a specific, relevant message.
KEY: Anchor on concrete facts from the context. Be specific.
CTA: Match the urgency — high urgency gets binary CTA, low urgency gets open-ended.
"""


class EngagementComposer:
    """Composes WhatsApp messages from 4-context framework using LLM."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def compose(
        self,
        category: Dict[str, Any],
        merchant: Dict[str, Any],
        trigger: Dict[str, Any],
        customer: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Compose a message from the 4-context framework.
        Returns dict with: body, cta, send_as, suppression_key, rationale,
                           template_name, template_params
        """
        prompt = self._build_prompt(category, merchant, trigger, customer)
        trigger_kind = trigger.get("kind", "general")
        guidance = TRIGGER_GUIDANCE.get(trigger_kind, DEFAULT_GUIDANCE)

        full_prompt = f"{guidance}\n\n{prompt}"

        try:
            raw = self.llm.complete(full_prompt, COMPOSER_SYSTEM, max_tokens=1500)
            result = self._parse_response(raw, trigger)
            result = self._post_validate(result, category, merchant, trigger, customer)
            return result
        except Exception as e:
            # Fallback to a safe minimal message
            return self._fallback(merchant, trigger, str(e))

    def _build_prompt(
        self,
        category: Dict,
        merchant: Dict,
        trigger: Dict,
        customer: Optional[Dict],
    ) -> str:
        """Build the structured prompt with all 4 contexts."""

        identity = merchant.get("identity", {})
        perf = merchant.get("performance", {})
        sub = merchant.get("subscription", {})
        offers = [o for o in merchant.get("offers", []) if o.get("status") == "active"]
        cust_agg = merchant.get("customer_aggregate", {})
        signals = merchant.get("signals", [])
        conv_history = merchant.get("conversation_history", [])
        review_themes = merchant.get("review_themes", [])

        # Category context
        voice = category.get("voice", {})
        peer_stats = category.get("peer_stats", {})
        digest = category.get("digest", [])
        offer_catalog = category.get("offer_catalog", [])
        seasonal = category.get("seasonal_beats", [])
        trends = category.get("trend_signals", [])

        prompt = f"""═══ CATEGORY CONTEXT: {category.get('slug', 'unknown')} ═══
Voice tone: {voice.get('tone', 'professional')}
Vocab taboos: {voice.get('vocab_taboo', [])}
Salutation style: {voice.get('salutation_examples', [])}
Peer stats: avg_rating={peer_stats.get('avg_rating', '?')}, avg_ctr={peer_stats.get('avg_ctr', '?')}, avg_reviews={peer_stats.get('avg_review_count', '?')}, avg_views_30d={peer_stats.get('avg_views_30d', '?')}
Category offer catalog: {json.dumps([o.get('title') for o in offer_catalog[:5]], ensure_ascii=False)}
Seasonal beats: {json.dumps(seasonal, ensure_ascii=False)}
Trend signals: {json.dumps(trends[:3], ensure_ascii=False)}

Recent digest items:
{self._format_digest(digest)}

═══ MERCHANT CONTEXT: {identity.get('name', 'Unknown')} ═══
Owner first name: {identity.get('owner_first_name', '?')}
City/Locality: {identity.get('city', '?')}, {identity.get('locality', '?')}
Languages: {identity.get('languages', ['en'])}
Verified GBP: {identity.get('verified', False)}
Subscription: {sub.get('status', '?')} ({sub.get('plan', '?')}), {sub.get('days_remaining', '?')} days remaining
Performance (30d): views={perf.get('views', '?')}, calls={perf.get('calls', '?')}, directions={perf.get('directions', '?')}, ctr={perf.get('ctr', '?')}, leads={perf.get('leads', '?')}
7d delta: views {perf.get('delta_7d', {}).get('views_pct', '?')}, calls {perf.get('delta_7d', {}).get('calls_pct', '?')}
Active offers: {json.dumps([o.get('title') for o in offers], ensure_ascii=False) if offers else 'NONE'}
All offers: {json.dumps([{'title': o.get('title'), 'status': o.get('status')} for o in merchant.get('offers', [])], ensure_ascii=False)}
Signals: {signals}
Customer aggregate: {json.dumps(cust_agg, ensure_ascii=False)}
Review themes: {json.dumps(review_themes, ensure_ascii=False) if review_themes else 'None'}

Recent conversation with Vera:
{self._format_conversation(conv_history)}

═══ TRIGGER CONTEXT ═══
Trigger ID: {trigger.get('id', '?')}
Scope: {trigger.get('scope', '?')}
Kind: {trigger.get('kind', '?')}
Source: {trigger.get('source', '?')}
Urgency: {trigger.get('urgency', '?')}/5
Suppression key: {trigger.get('suppression_key', '?')}
Payload: {json.dumps(trigger.get('payload', {}), ensure_ascii=False)}
"""

        if customer:
            c_identity = customer.get("identity", {})
            c_rel = customer.get("relationship", {})
            c_prefs = customer.get("preferences", {})
            c_consent = customer.get("consent", {})
            prompt += f"""
═══ CUSTOMER CONTEXT (this is a customer-facing message) ═══
Name: {c_identity.get('name', '?')}
Language preference: {c_identity.get('language_pref', 'en')}
Age band: {c_identity.get('age_band', '?')}
Relationship: first_visit={c_rel.get('first_visit', '?')}, last_visit={c_rel.get('last_visit', '?')}, visits={c_rel.get('visits_total', '?')}
Services received: {c_rel.get('services_received', [])}
State: {customer.get('state', '?')}
Preferred slots: {c_prefs.get('preferred_slots', '?')}
Channel: {c_prefs.get('channel', 'whatsapp')}
Consent scope: {c_consent.get('scope', [])}
Special: senior={c_identity.get('senior_citizen', False)}, training_focus={c_prefs.get('training_focus', 'N/A')}, wedding_date={c_prefs.get('wedding_date', 'N/A')}, favourite_dish={c_rel.get('favourite_dish', 'N/A')}
"""

        prompt += """
═══ COMPOSE THE MESSAGE NOW ═══
Return ONLY the JSON object. No markdown fences. No text outside the JSON.
"""
        return prompt

    def _format_digest(self, digest: list) -> str:
        if not digest:
            return "  (none)"
        lines = []
        for d in digest[:5]:
            lines.append(
                f"  - [{d.get('kind', '?')}] {d.get('title', '?')} "
                f"(source: {d.get('source', '?')}, trial_n: {d.get('trial_n', 'N/A')}) "
                f"ID: {d.get('id', '?')}"
            )
            if d.get("summary"):
                lines.append(f"    Summary: {d['summary']}")
            if d.get("actionable"):
                lines.append(f"    Actionable: {d['actionable']}")
        return "\n".join(lines)

    def _format_conversation(self, history: list) -> str:
        if not history:
            return "  (no prior conversation)"
        lines = []
        for turn in history[-5:]:  # last 5 turns
            lines.append(
                f"  [{turn.get('from', '?')}] {turn.get('body', '?')[:120]} "
                f"(engagement: {turn.get('engagement', '?')})"
            )
        return "\n".join(lines)

    def _parse_response(self, raw: str, trigger: Dict) -> Dict:
        """Extract JSON from LLM response."""
        # Strip markdown fences if present
        raw = raw.strip()
        raw = re.sub(r'^```(?:json)?\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw)

        match = re.search(r'\{[\s\S]*\}', raw)
        if not match:
            raise ValueError(f"No JSON found in LLM response: {raw[:200]}")

        data = json.loads(match.group())

        return {
            "body": data.get("body", ""),
            "cta": data.get("cta", "open_ended"),
            "send_as": data.get("send_as", "vera"),
            "template_name": data.get("template_name", "vera_generic_v1"),
            "template_params": data.get("template_params", []),
            "suppression_key": trigger.get("suppression_key", ""),
            "rationale": data.get("rationale", "Composed from 4-context framework"),
        }

    def _post_validate(
        self,
        result: Dict,
        category: Dict,
        merchant: Dict,
        trigger: Dict,
        customer: Optional[Dict],
    ) -> Dict:
        """Post-validation: enforce hard constraints."""
        body = result.get("body", "")
        voice = category.get("voice", {})

        # Check for taboo words
        taboos = voice.get("vocab_taboo", [])
        for taboo in taboos:
            if taboo.lower() in body.lower():
                body = body.replace(taboo, "").replace(taboo.lower(), "")

        # Ensure no URLs
        body = re.sub(r'https?://\S+', '', body).strip()

        # Customer-scoped triggers → send_as must be merchant_on_behalf
        if trigger.get("scope") == "customer" and customer:
            result["send_as"] = "merchant_on_behalf"

        # Ensure suppression_key is set
        if not result.get("suppression_key"):
            result["suppression_key"] = trigger.get("suppression_key", "")

        result["body"] = body
        return result

    def _fallback(self, merchant: Dict, trigger: Dict, error: str) -> Dict:
        """Safe fallback message when LLM fails, but still trying to include specific facts."""
        identity = merchant.get("identity", {})
        name = identity.get("owner_first_name", identity.get("name", "there"))
        kind = trigger.get("kind", "update").replace("_", " ")
        
        # Try to extract one specific fact from payload
        payload = trigger.get("payload", {})
        fact = ""
        if isinstance(payload, dict):
            # Just grab the first string/number value we can find to be "specific"
            for k, v in payload.items():
                if isinstance(v, (str, int, float)):
                    fact = f" ({k}: {v})"
                    break

        return {
            "body": f"Hi {name}, I have an urgent {kind} update regarding your business{fact}. Reply YES to hear more.",
            "cta": "binary_yes_no",
            "send_as": "vera",
            "template_name": "vera_fallback_v1",
            "template_params": [name],
            "suppression_key": trigger.get("suppression_key", f"fallback:{trigger.get('id', '')}"),
            "rationale": f"Fallback message due to composition error: {error[:100]}",
        }
