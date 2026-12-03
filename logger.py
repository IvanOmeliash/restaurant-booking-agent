"""Decision log: one JSON line per message in decision_log.jsonl, plus a
human-readable markdown table in decision_log.md. Both are written by the
agent from the LLM's 'understood' / 'decided' fields."""
from __future__ import annotations

import json
from pathlib import Path

from clock import london_now

FIELDS = ["timestamp", "direction", "message", "understood", "decided", "status"]


class DecisionLogger:
    def __init__(self, log_dir: str | Path):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.dir / "decision_log.jsonl"
        self.md_path = self.dir / "decision_log.md"
        self._rows: list[dict] = []

    def log(self, direction: str, message: str, understood: str = "",
            decided: str = "", status: str = "") -> dict:
        row = {
            "timestamp": london_now().strftime("%Y-%m-%d %H:%M:%S %Z"),
            "direction": direction,          # "sent" | "received"
            "message": message,
            "understood": understood,
            "decided": decided,
            "status": status,
        }
        self._rows.append(row)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._write_md()
        return row

    def _write_md(self) -> None:
        lines = [
            "# Decision log",
            "",
            "| Timestamp (London) | Direction | Message | Understood | Decided | Status |",
            "|---|---|---|---|---|---|",
        ]
        for r in self._rows:
            cells = [r[f].replace("|", "\\|").replace("\n", " ") for f in FIELDS]
            lines.append("| " + " | ".join(cells) + " |")
        self.md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
