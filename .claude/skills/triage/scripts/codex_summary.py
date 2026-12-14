import html
import json
import re
import sys
from contextlib import suppress
from pathlib import Path

ASTRA = "system.ai.gpt-6-3-astra"
PRICING = "https://developers.openai.com/api/docs/models/gpt-6.3-astra"
PRICING_RETRIEVED = "2026-12-14"


def read_file(path: Path) -> str:
    return path.read_text(errors="replace") if path.is_file() else ""


def summary(directory: Path) -> str:
    session = {}
    with suppress(json.JSONDecodeError):
        session = json.loads(read_file(directory / "session.json") or "{}")
    review = read_file(directory / "review.md").strip()
    commands = 0
    usage = None
    # A timeout can leave a truncated final event. Never render raw tool output.
    with (
        suppress(FileNotFoundError),
        (directory / "codex-stream.jsonl").open(errors="replace") as stream,
    ):
        for line in stream:
            with suppress(json.JSONDecodeError):
                event = json.loads(line)
                if event["type"] == "item.started" and event["item"]["type"] == "command_execution":
                    commands += 1
                elif event["type"] == "turn.completed":
                    usage = event.get("usage")

    code = session.get("exit_code")
    if code == 124:
        status = "Timed out"
    elif code:
        status = f"Failed (exit {int(code)})"
    else:
        status = "Completed" if code == 0 and review else "Incomplete"
    if session.get("checkout_changed"):
        status += " (checkout changed)"

    rows = {"Status": status}
    if session:
        seconds = session["finished_at"] - session["started_at"]
        rows["Model"] = re.sub(r"[^\w.-]", "", session["model"])
        rows["Reasoning effort"] = re.sub(r"[^a-z]", "", session["effort"])
        rows["Duration"] = f"{seconds // 60}m {seconds % 60}s"
    rows["Shell commands"] = str(commands)

    cost = None
    if usage and usage.get("input_tokens"):
        inputs = usage["input_tokens"]
        cached = usage["cached_input_tokens"]
        writes = usage["cache_write_input_tokens"]
        outputs = usage["output_tokens"]
        rows["Input tokens"] = f"{inputs:,}"
        rows["Cached reads"] = f"{cached:,}"
        rows["Cache writes"] = f"{writes:,}"
        rows["Output tokens"] = f"{outputs:,}"
        if session.get("model") == ASTRA:
            # Reads and writes are included in input tokens. Reasoning is included in output.
            uncached = inputs - cached - writes
            cost = (uncached * 8 + cached * 0.40 + writes * 10 + outputs * 40) / 1e6
    rows["Estimated cost"] = f"${cost:.2f}" if cost is not None else "Unavailable"

    lines = ["## Codex review", "", "| Metric | Value |", "| --- | --- |"]
    lines.extend(f"| {key} | {value} |" for key, value in rows.items())
    if cost is not None:
        lines.append(
            f"\nEstimate uses [OpenAI standard pricing]({PRICING}) retrieved on "
            f"{PRICING_RETRIEVED}. It assumes short context and 30-minute cache writes. "
            "Databricks billing may differ."
        )
    lines.append("\n### Review findings\n")
    # Retain Markdown formatting while escaping HTML and link syntax from the review.
    safe_review = html.escape(review, quote=False).replace("[", r"\[")
    lines.append(safe_review or "No final review was recorded.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.write(summary(Path(sys.argv[1])))
