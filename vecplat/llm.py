"""Optional Claude-backed proposer: given an agent's trial history, suggest the next
configuration as structured JSON. Anything invalid or unavailable returns None and the
agent falls back to its own search strategy."""
from __future__ import annotations

import json
import logging

from .agents import Trial

log = logging.getLogger(__name__)
MODEL = "claude-opus-5-5"


def _schema(space: dict) -> dict:
    def obj(knobs):
        return {"type": "object", "additionalProperties": False, "required": list(knobs),
                "properties": {k: {"type": "integer", "enum": v} for k, v in knobs.items()}}

    return {"type": "object", "additionalProperties": False, "required": ["build", "effort"],
            "properties": {"build": obj(space["build"]), "effort": obj(space["effort"])}}


class ClaudeProposer:
    def __init__(self, client=None, model: str = MODEL):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model, self.calls, self.failures = client, model, 0, 0

    def propose(self, family: str, space: dict, history: list[Trial]) -> Trial | None:
        seen = [{"build": t.build, "effort": t.effort, "recall": round(t.score.recall, 3), "p50_ms": round(t.score.p50_ms, 3)}
                for t in history]
        prompt = (f"You tune a '{family}' vector index. Goal: lowest p50 latency with recall at least 0.95.\n"
                  f"Allowed values: {json.dumps(space)}\nTrials so far: {json.dumps(seen)}\n"
                  "Choose the next configuration to try; avoid repeating a trial.")
        try:
            self.calls += 1
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": _schema(space)}},
                messages=[{"role": "user", "content": prompt}],
            )
            if response.stop_reason != "end_turn":
                raise ValueError(f"stop_reason={response.stop_reason}")
            data = json.loads(next(b.text for b in response.content if b.type == "text"))
            for group in ("build", "effort"):
                if set(data[group]) != set(space[group]) or any(data[group][k] not in space[group][k] for k in space[group]):
                    raise ValueError("value outside the allowed space")
            return Trial(data["build"], data["effort"])
        except Exception as exc:  # network, auth, refusal or malformed output
            self.failures += 1
            log.warning("LLM proposal failed, using the agent's own search: %s", exc)
            return None
