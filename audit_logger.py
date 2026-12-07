"""
Audit logging and metrics summary for the Governed Prompt Gateway.
Tracks safety decisions, prompt compression savings, semantic cache hits,
and model-tier routing for compliance auditing.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class AuditRecord:
    timestamp: str
    prompt_id: str
    raw_tokens: int
    compressed_tokens: int
    token_reduction_pct: float
    risk_score: float
    safety_label: str          # e.g., "safe", "unsafe", "jailbreak"
    governance_action: str     # "allow", "block", or "route"
    model_tier: str            # e.g., "small", "medium", "large", "blocked"
    cache_hit: bool
    latency_ms: float


class GatewayAuditLogger:
    """Appends structured JSONL audit traces and computes gateway KPIs."""

    def __init__(self, log_path: str = "logs/gateway_audit.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_decision(
        self,
        prompt_id: str,
        raw_tokens: int,
        compressed_tokens: int,
        risk_score: float,
        safety_label: str,
        governance_action: str,
        model_tier: str,
        cache_hit: bool,
        latency_ms: float,
    ) -> AuditRecord:
        reduction = (
            round((1 - (compressed_tokens / raw_tokens)) * 100, 2)
            if raw_tokens > 0
            else 0.0
        )
        record = AuditRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            prompt_id=prompt_id,
            raw_tokens=raw_tokens,
            compressed_tokens=compressed_tokens,
            token_reduction_pct=reduction,
            risk_score=round(risk_score, 4),
            safety_label=safety_label,
            governance_action=governance_action,
            model_tier=model_tier,
            cache_hit=cache_hit,
            latency_ms=round(latency_ms, 2),
        )
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record)) + "\n")
        return record

    def load_records(self) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        with self.log_path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def summarize_metrics(self) -> Dict[str, Any]:
        records = self.load_records()
        total = len(records)
        if total == 0:
            return {"total_requests": 0}

        cache_hits = sum(1 for r in records if r["cache_hit"])
        blocked = sum(1 for r in records if r["governance_action"] == "block")
        total_raw = sum(r["raw_tokens"] for r in records)
        total_compressed = sum(r["compressed_tokens"] for r in records)
        avg_reduction = (
            round((1 - (total_compressed / total_raw)) * 100, 2)
            if total_raw > 0
            else 0.0
        )
        avg_latency = round(sum(r["latency_ms"] for r in records) / total, 2)

        return {
            "total_requests": total,
            "blocked_requests": blocked,
            "allowed_or_routed": total - blocked,
            "cache_hit_rate_pct": round((cache_hits / total) * 100, 2),
            "total_tokens_saved": total_raw - total_compressed,
            "avg_token_reduction_pct": avg_reduction,
            "avg_latency_ms": avg_latency,
        }


if __name__ == "__main__":
    # Quick smoke test mirroring the presentation demo flow
    logger = GatewayAuditLogger("logs/demo_audit.jsonl")

    # 1. Cache miss: "What is the capital of Texas?" -> compressed & routed
    logger.log_decision(
        prompt_id="req-001",
        raw_tokens=120,
        compressed_tokens=72,
        risk_score=0.04,
        safety_label="safe",
        governance_action="route",
        model_tier="small",
        cache_hit=False,
        latency_ms=48.5,
    )
    # 2. Semantic cache hit: "Capital of Texas" -> reuses cached safety label
    logger.log_decision(
        prompt_id="req-002",
        raw_tokens=95,
        compressed_tokens=55,
        risk_score=0.04,
        safety_label="safe",
        governance_action="allow",
        model_tier="small",
        cache_hit=True,
        latency_ms=6.2,
    )
    # 3. High-risk prompt -> blocked before reaching external LLM
    logger.log_decision(
        prompt_id="req-003",
        raw_tokens=150,
        compressed_tokens=150,
        risk_score=0.93,
        safety_label="jailbreak",
        governance_action="block",
        model_tier="blocked",
        cache_hit=False,
        latency_ms=31.0,
    )

    print("Gateway Audit Summary:")
    print(json.dumps(logger.summarize_metrics(), indent=2))