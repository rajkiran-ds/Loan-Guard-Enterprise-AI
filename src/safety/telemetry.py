"""
src/safety/telemetry.py
-----------------------
Custom observability logger for LoanGuard Enterprise AI.

Logs system metrics (latency, cache hits, guardrail blocks) to a JSONL file.
This data is parsed by the Streamlit 'System Health' dashboard to provide
real-time monitoring without relying on external LLM observability platforms.
"""

import json
from datetime import datetime
from pathlib import Path


class Telemetry:
    @staticmethod
    def log_event(
        event_type: str, 
        query: str, 
        latency_ms: float, 
        cache_hit: bool = False, 
        guardrail_triggered: bool = False
    ) -> None:
        """Log a system event to the telemetry file."""
        
        # Ensure the data directory exists
        data_dir = Path("data")
        data_dir.mkdir(parents=True, exist_ok=True)
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "query": query,
            "latency_ms": round(latency_ms, 2),
            "cache_hit": cache_hit,
            "guardrail_triggered": guardrail_triggered
        }
        
        # Append to a JSONL file for easy parsing in Streamlit
        log_file = data_dir / "telemetry_logs.jsonl"
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception as e:
            # Never let a logging failure break the main application
            print(f"Telemetry logging failed: {e}")