"""
Vera Bot — magicpin AI Challenge
=================================
Stateful FastAPI server exposing the 5 required endpoints:
  POST /v1/context   — receive context pushes (idempotent)
  POST /v1/tick      — periodic wake-up, bot decides what to send
  POST /v1/reply     — handle merchant/customer replies
  GET  /v1/healthz   — liveness probe
  GET  /v1/metadata  — team identity

Run: uvicorn bot:app --host 0.0.0.0 --port 8080
"""

import os
import sys
import time
import json
import uuid
from datetime import datetime
from typing import Any, Optional, List, Dict

from dotenv import load_dotenv

# Load .env before importing our modules
load_dotenv()

from fastapi import FastAPI, Request
from pydantic import BaseModel

from llm_client import LLMClient
from composer import EngagementComposer
from reply_handler import ReplyHandler

# ─────────────────────────────────────────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="Vera Bot — magicpin AI Challenge", version="1.0.0")
START_TIME = time.time()

# ── In-memory stores ─────────────────────────────────────────────────────────
# (scope, context_id) → {version, payload}
contexts: Dict[tuple, Dict] = {}

# conversation_id → [{"from": "bot"|"merchant"|"customer", "msg": "...", "ts": "..."}]
conversations: Dict[str, List[Dict]] = {}

# Track which conversations have been ended / suppressed
ended_conversations: set = set()

# Track sent suppression keys to avoid re-sends
sent_suppression_keys: set = set()

# ── LLM + Composer + Reply Handler ──────────────────────────────────────────
try:
    llm = LLMClient()
    composer = EngagementComposer(llm)
    reply_handler = ReplyHandler(llm)
    print(f"[INIT] LLM provider: {llm.provider} / {llm.model}")
except Exception as e:
    print(f"[ERROR] Failed to initialize LLM: {e}")
    print("Set LLM_PROVIDER and LLM_API_KEY in .env or environment")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_context_counts() -> Dict[str, int]:
    """Count contexts by scope."""
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _) in contexts:
        counts[scope] = counts.get(scope, 0) + 1
    return counts


def get_merchant(merchant_id: str) -> Optional[Dict]:
    """Look up a merchant from stored contexts."""
    entry = contexts.get(("merchant", merchant_id))
    return entry["payload"] if entry else None


def get_category(slug: str) -> Optional[Dict]:
    """Look up a category from stored contexts."""
    entry = contexts.get(("category", slug))
    return entry["payload"] if entry else None


def get_customer(customer_id: str) -> Optional[Dict]:
    """Look up a customer from stored contexts."""
    entry = contexts.get(("customer", customer_id))
    return entry["payload"] if entry else None


def get_trigger(trigger_id: str) -> Optional[Dict]:
    """Look up a trigger from stored contexts."""
    entry = contexts.get(("trigger", trigger_id))
    return entry["payload"] if entry else None


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 1: GET /v1/healthz
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": get_context_counts(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 2: GET /v1/metadata
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Nitin Solo",
        "team_members": ["Nitin"],
        "model": f"{llm.provider}/{llm.model}",
        "approach": (
            "4-context LLM composer with trigger-kind routing, "
            "pattern-based auto-reply/intent/hostile detection, "
            "and LLM-powered multi-turn reply handler"
        ),
        "contact_email": "nitin@example.com",
        "version": "1.0.0",
        "submitted_at": datetime.utcnow().isoformat() + "Z",
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 3: POST /v1/context
# ─────────────────────────────────────────────────────────────────────────────

class ContextBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: Dict[str, Any]
    delivered_at: str


@app.post("/v1/context")
async def push_context(body: ContextBody):
    valid_scopes = {"category", "merchant", "customer", "trigger"}
    if body.scope not in valid_scopes:
        return {"accepted": False, "reason": "invalid_scope", "details": f"Must be one of {valid_scopes}"}

    key = (body.scope, body.context_id)
    current = contexts.get(key)

    # Idempotent: same or lower version → reject
    if current and current["version"] >= body.version:
        return {
            "accepted": False,
            "reason": "stale_version",
            "current_version": current["version"],
        }

    # Store atomically
    contexts[key] = {"version": body.version, "payload": body.payload}

    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": datetime.utcnow().isoformat() + "Z",
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 4: POST /v1/tick
# ─────────────────────────────────────────────────────────────────────────────

class TickBody(BaseModel):
    now: str
    available_triggers: List[str] = []


@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []

    for trg_id in body.available_triggers:
        trigger = get_trigger(trg_id)
        if not trigger:
            continue

        # Get the suppression key
        suppression_key = trigger.get("suppression_key", "")
        if suppression_key and suppression_key in sent_suppression_keys:
            continue  # Already sent for this suppression window

        # Resolve merchant
        merchant_id = trigger.get("merchant_id")
        if not merchant_id:
            continue
        merchant = get_merchant(merchant_id)
        if not merchant:
            continue

        # Resolve category
        category_slug = merchant.get("category_slug", "")
        category = get_category(category_slug)
        if not category:
            continue

        # Resolve customer (optional)
        customer_id = trigger.get("customer_id")
        customer = get_customer(customer_id) if customer_id else None

        # Generate conversation ID
        conv_id = f"conv_{merchant_id}_{trg_id}"

        # Skip if this conversation was ended
        if conv_id in ended_conversations:
            continue

        try:
            # ── COMPOSE THE MESSAGE ──
            result = composer.compose(category, merchant, trigger, customer)

            if not result.get("body"):
                continue

            # Mark suppression
            if suppression_key:
                sent_suppression_keys.add(suppression_key)

            # Store in conversation history
            conversations.setdefault(conv_id, []).append({
                "from": "bot",
                "msg": result["body"],
                "ts": body.now,
            })

            actions.append({
                "conversation_id": conv_id,
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "send_as": result.get("send_as", "vera"),
                "trigger_id": trg_id,
                "template_name": result.get("template_name", "vera_generic_v1"),
                "template_params": result.get("template_params", []),
                "body": result["body"],
                "cta": result.get("cta", "open_ended"),
                "suppression_key": suppression_key,
                "rationale": result.get("rationale", ""),
            })

        except Exception as e:
            print(f"[ERROR] Compose failed for {trg_id}: {e}")
            continue

    return {"actions": actions}


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 5: POST /v1/reply
# ─────────────────────────────────────────────────────────────────────────────

class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str  # "merchant" or "customer"
    message: str
    received_at: str
    turn_number: int


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    conv_id = body.conversation_id

    # Record the incoming message
    conversations.setdefault(conv_id, []).append({
        "from": body.from_role,
        "msg": body.message,
        "ts": body.received_at,
    })

    # Skip if conversation was already ended
    if conv_id in ended_conversations:
        return {
            "action": "end",
            "rationale": "Conversation was previously ended.",
        }

    # Resolve contexts
    merchant = get_merchant(body.merchant_id) if body.merchant_id else None
    category = None
    trigger = None
    customer = get_customer(body.customer_id) if body.customer_id else None

    if merchant:
        category = get_category(merchant.get("category_slug", ""))

    # Try to find the trigger from the conversation_id
    # conv_id format: conv_{merchant_id}_{trigger_id}
    parts = conv_id.split("_", 2)
    if len(parts) >= 3:
        # The trigger_id might be embedded — try to reconstruct
        for (scope, cid), entry in contexts.items():
            if scope == "trigger" and body.merchant_id and entry["payload"].get("merchant_id") == body.merchant_id:
                trigger = entry["payload"]
                break

    # Get conversation history
    history = conversations.get(conv_id, [])

    # ── Handle the reply ──
    result = reply_handler.handle_reply(
        message=body.message,
        conversation_history=history[:-1],  # exclude the message we just added
        merchant=merchant,
        category=category,
        trigger=trigger,
        customer=customer,
        turn_number=body.turn_number,
        from_role=body.from_role,
    )

    # Record bot's response if it sends
    if result.get("action") == "send" and result.get("body"):
        # Anti-repetition check
        last_bot_msgs = [t["msg"] for t in history if t.get("from") == "bot"]
        if result["body"] in last_bot_msgs:
            # Avoid verbatim repeat — modify slightly
            result["body"] = result["body"] + " Let me know."

        conversations[conv_id].append({
            "from": "bot",
            "msg": result.get("body", ""),
            "ts": datetime.utcnow().isoformat() + "Z",
        })

    # Track ended conversations
    if result.get("action") == "end":
        ended_conversations.add(conv_id)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# OPTIONAL: POST /v1/teardown — wipe state at end of test
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    ended_conversations.clear()
    sent_suppression_keys.clear()
    return {"status": "wiped"}


# ─────────────────────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("BOT_PORT", "8080"))
    print(f"[VERA] Starting bot on port {port}")
    uvicorn.run("bot:app", host="0.0.0.0", port=port, reload=False)
