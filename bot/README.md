# Vera Bot — magicpin AI Challenge Submission

## Approach

This bot implements a **4-context LLM-powered composition engine** with trigger-kind routing and multi-turn conversation intelligence.

### Architecture

```
                  ┌─────────────────────────┐
 Category    ───► │                         │
 Merchant    ───► │  EngagementComposer     │ ──► {body, cta, send_as,
 Trigger     ───► │  (LLM + trigger routing)│     suppression_key, rationale}
 Customer?   ───► │                         │
                  └─────────────────────────┘
                            │
                  ┌─────────┴──────────┐
                  │  ReplyHandler       │
                  │  (pattern detect +  │ ──► {action: send|wait|end}
                  │   LLM fallback)     │
                  └────────────────────┘
```

### Key Design Decisions

1. **Trigger-kind routing**: Each of the 20+ trigger kinds gets a specialized prompt variant that teaches the LLM the right framing, tone, and CTA shape for that scenario. A `research_digest` is framed as a peer knowledge update with source citations; a `recall_due` is framed as a customer-facing booking flow with slot choices.

2. **Pattern-based fast paths for replies**: Auto-reply detection, hostile opt-out, and intent commitment are handled via regex/string matching BEFORE calling the LLM. This guarantees sub-second response for critical conversation patterns (auto-reply hell, intent transitions) and avoids LLM hallucination on well-defined behaviors.

3. **Post-validation layer**: Every composed message is checked against category voice taboos, URL presence, and scope rules (customer triggers must be `merchant_on_behalf`). Non-compliant outputs are cleaned before returning.

4. **Suppression dedup**: The bot tracks sent suppression keys in-memory to avoid re-sending the same trigger class within a window.

5. **Anti-repetition**: Before sending a reply, the bot checks conversation history for verbatim matches and modifies if needed.

### Model Choice

Configurable via environment variables. Optimized for:
- **Gemini 2.0 Flash**: Best cost/speed/quality ratio. Sub-3s composition.
- **GPT-4o-mini**: Strong alternative with reliable JSON output.
- **Claude 3.5 Sonnet**: Highest quality but slower.

### Tradeoffs

- **In-memory state**: Simple and fast, but doesn't survive restarts. Acceptable for single-instance test runs per the challenge rules.
- **temperature=0**: Ensures deterministic output but may occasionally produce less creative copy. The trigger-kind routing compensates by providing rich, specific prompt guidance.
- **No retrieval over digest items**: The full category context (including all digest items) is injected into every prompt. For 5 categories × 5 digest items, this fits within context windows. A production system would use embedding-based retrieval.

### What Additional Context Would Help Most

1. **Real merchant conversation logs** — production Vera's multi-turn patterns would dramatically improve the reply handler's nuance.
2. **A/B test results** — knowing which compulsion levers actually drove replies (not just engagement) would let us weight prompt guidance.
3. **Per-merchant offer schedule data** — real available slots, not placeholder slots, for customer-facing booking flows.

## Setup

```bash
cd bot
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your LLM API key
python bot.py
```

## Testing

```bash
# In another terminal:
python judge_simulator.py
```
