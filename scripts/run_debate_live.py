#!/usr/bin/env python3
"""
Run a full RAG debate with real Groq + Gemini API calls and live graph progress.

Prerequisites (from repo root ``rag-debate-system/``):
  - ``.env`` with ``GROQ_API_KEY`` and ``GOOGLE_API_KEY`` (see ``.env.example``)
  - Chroma populated (optional but recommended for real RAG):
        python scripts/setup_chroma.py
        python scripts/ingest_documents.py

Usage:
  python scripts/run_debate_live.py
  python scripts/run_debate_live.py --topic "Should cities ban facial recognition?" --max-turns 4
  python scripts/run_debate_live.py --topic "..." -o outputs/my_debate.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHAT_WIDTH = 72
RULE = "-" * CHAT_WIDTH


def _wrap_block(text: str, width: int = CHAT_WIDTH) -> str:
    t = (text or "").strip()
    if not t:
        return "(empty)"
    lines_out: list[str] = []
    for para in t.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        for line in para.splitlines():
            lines_out.extend(textwrap.wrap(line, width=width) or [""])
        lines_out.append("")
    return "\n".join(lines_out).rstrip()


def _speaker_label(agent: str, turn: Any, *, closing: bool = False) -> str:
    a = (agent or "speaker").strip().upper()
    if closing:
        return f"[{a}]  (closing)"
    return f"[{a}]  (turn {turn})"


def _format_citations(cites: Any, max_items: int = 12) -> str:
    if not isinstance(cites, list) or not cites:
        return ""
    lines = ["", "  Sources cited this turn:", ""]
    for i, c in enumerate(cites[:max_items], 1):
        if not isinstance(c, dict):
            lines.append(f"  {i}. {c!r}")
            continue
        did = c.get("doc_id") or c.get("id") or "?"
        ex = str(c.get("excerpt") or "")[:320].replace("\n", " ")
        wrap_ex = textwrap.wrap(ex, width=CHAT_WIDTH - 6) if ex else []
        lines.append(f"  {i}. doc_id={did}")
        for wline in wrap_ex:
            lines.append(f"     {wline}")
        lines.append("")
    if len(cites) > max_items:
        lines.append(f"  ... and {len(cites) - max_items} more citation(s).")
    return "\n".join(lines).rstrip()


def _format_verdict_scores(verdict: dict[str, Any]) -> str:
    lines: list[str] = ["", "  Scores (0-10):", ""]
    scores = verdict.get("scores") or {}
    if not isinstance(scores, dict):
        return ""
    for side in ("proponent", "opponent"):
        sub = scores.get(side)
        if not isinstance(sub, dict):
            continue
        lines.append(f"  {side.upper()}")
        for dim, val in sorted(sub.items()):
            lines.append(f"    - {dim}: {val}")
        lines.append("")
    winner = verdict.get("winner")
    if winner is not None:
        lines.append(f"  Winner: {winner}")
        lines.append("")
    return "\n".join(lines).rstrip()


def build_chat_transcript(state: dict[str, Any]) -> str:
    """Single readable, chat-oriented document (plain text, ASCII-friendly)."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    topic = state.get("debate_topic") or state.get("topic") or ""
    parts: list[str] = [
        RULE,
        "  RAG MULTI-AGENT DEBATE — TRANSCRIPT",
        RULE,
        "",
        f"  Generated: {now}",
        f"  Topic:     {topic}",
        f"  Status:    {state.get('debate_status')}",
        f"  Max turns: {state.get('max_turns')}   |   Final turn counter: {state.get('current_turn')}",
        "",
        RULE,
        "  How to read this",
        RULE,
        "",
        "  Each block is one message in the debate. PROPONENT uses Groq; OPPONENT uses Gemini;",
        "  ADJUDICATOR scores both sides using the rubric. Citations come from your vector store.",
        "",
        RULE,
        "  CONVERSATION",
        RULE,
        "",
    ]

    hist = state.get("conversation_history") or []
    if not isinstance(hist, list):
        hist = []

    for entry in hist:
        if not isinstance(entry, dict):
            parts.append(str(entry))
            parts.append("")
            continue
        agent = str(entry.get("agent") or "speaker")
        turn = entry.get("turn", "?")
        closing = agent.lower() == "adjudicator"
        parts.append(_speaker_label(agent, turn, closing=closing))
        parts.append(RULE)
        arg = entry.get("argument") or entry.get("content") or ""
        parts.append(_wrap_block(str(arg)))
        cites = entry.get("citations") or []
        if agent.lower() != "adjudicator":
            parts.append(_format_citations(cites))
        verdict_inline = entry.get("verdict")
        if isinstance(verdict_inline, dict) and verdict_inline:
            parts.append("")
            parts.append("  Full verdict (JSON):")
            parts.append(textwrap.indent(json.dumps(verdict_inline, indent=2, ensure_ascii=False), "    "))
        parts.append("")

    verdict = state.get("adjudicator_verdict")
    if isinstance(verdict, dict) and verdict:
        parts.append(RULE)
        parts.append("  ADJUDICATOR VERDICT (structured copy)")
        parts.append(RULE)
        parts.append("")
        parts.append(textwrap.indent(json.dumps(verdict, indent=2, ensure_ascii=False), "  "))
        parts.append(_format_verdict_scores(verdict))
        parts.append("")

    errs = state.get("error_log") or []
    if isinstance(errs, list) and errs:
        parts.append(RULE)
        parts.append("  ERROR / DIAGNOSTIC LOG (tail)")
        parts.append(RULE)
        for line in errs[-20:]:
            parts.append(f"  - {line}")
        parts.append("")

    ev = state.get("evidence_cited") or []
    if isinstance(ev, list) and ev:
        parts.append(RULE)
        parts.append(f"  EVIDENCE REGISTER (first 20 of {len(ev)})")
        parts.append(RULE)
        parts.append("")
        for i, row in enumerate(ev[:20], 1):
            if not isinstance(row, dict):
                parts.append(f"  {i}. {row!r}")
                continue
            did = row.get("doc_id") or "?"
            ag = row.get("cited_by_agent") or "?"
            sc = row.get("score")
            src = row.get("source") or ""
            parts.append(f"  {i}. [{ag}] doc_id={did}  score={sc}")
            if src:
                parts.append(f"      source: {src[:CHAT_WIDTH]}")
        if len(ev) > 20:
            parts.append(f"  ... and {len(ev) - 20} more.")
        parts.append("")

    parts.append(RULE)
    parts.append("  END OF TRANSCRIPT")
    parts.append(RULE)
    parts.append("")
    return "\n".join(parts)


def _emit_final(state: dict[str, Any], out_path: Path | None, *, echo: TextIO) -> None:
    doc = build_chat_transcript(state)
    print(doc, file=echo)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc, encoding="utf-8")
        print(f"\nTranscript also saved to: {out_path.resolve()}", file=echo)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", type=str, default="", help="Debate topic (omit to be prompted)")
    parser.add_argument("--max-turns", type=int, default=4, help="Speaking turns before adjudication (clamped by config)")
    parser.add_argument("--thread-id", type=str, default="cli-live-debate", help="LangGraph checkpoint thread id")
    parser.add_argument(
        "--quiet-stream",
        action="store_true",
        help="Shorter progress lines while the graph runs (recommended with --output).",
    )
    parser.add_argument(
        "--verbose-stream",
        action="store_true",
        help="Longer stream previews (default unless --output is set).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write the chat-style transcript to this file (UTF-8).",
    )
    parser.add_argument(
        "--no-terminal-transcript",
        action="store_true",
        help="With --output, do not print the full transcript to the terminal (only save file + short summary).",
    )
    args = parser.parse_args()

    topic = (args.topic or "").strip()
    if not topic:
        try:
            topic = input("Enter debate topic: ").strip()
        except EOFError:
            print("No topic provided.", file=sys.stderr)
            return 2
    if not topic:
        print("Topic cannot be empty.", file=sys.stderr)
        return 2

    from src.config.settings import get_settings  # noqa: E402
    from src.graph.graph import compile_debate_app  # noqa: E402

    settings = get_settings()
    if not (settings.groq_api_key or "").strip():
        print("ERROR: GROQ_API_KEY is missing. Set it in .env or the environment.", file=sys.stderr)
        return 1
    if not (settings.google_api_key or "").strip():
        print("ERROR: GOOGLE_API_KEY is missing. Set it in .env or the environment.", file=sys.stderr)
        return 1

    out_path: Path | None = args.output
    quiet_stream = args.quiet_stream or (out_path is not None and not args.verbose_stream)

    print("RAG DEBATE — live run (real APIs). Loading graph...", flush=True)
    try:
        app = compile_debate_app()
    except Exception as exc:
        print(f"ERROR: Could not compile graph: {exc}", file=sys.stderr)
        return 1

    initial: dict[str, Any] = {
        "debate_topic": topic,
        "position": "pro",
        "conversation_history": [],
        "current_turn": 0,
        "max_turns": int(args.max_turns),
        "search_queries_used": [],
        "evidence_cited": [],
        "debate_status": "ongoing",
        "error_log": [],
    }
    cfg: dict[str, Any] = {"configurable": {"thread_id": args.thread_id}}

    print(f"Topic: {topic}", flush=True)
    print(f"Max turns: {initial['max_turns']}  |  thread: {args.thread_id}", flush=True)
    if out_path:
        print(f"Transcript file: {out_path}", flush=True)
    print("\nProgress (one line per graph step):", flush=True)

    last: dict[str, Any] | None = None
    step = 0
    try:
        for snap in app.stream(initial, cfg, stream_mode="values"):
            step += 1
            last = dict(snap) if isinstance(snap, dict) else {}
            hist = last.get("conversation_history") or []
            hlen = len(hist) if isinstance(hist, list) else 0
            if quiet_stream:
                print(
                    f"  step {step:>3}  turn={last.get('current_turn')}  "
                    f"messages={hlen}  status={last.get('debate_status')}",
                    flush=True,
                )
                continue
            last_agent = None
            if isinstance(hist, list) and hist and isinstance(hist[-1], dict):
                last_agent = hist[-1].get("agent")
            n_queries = len(last.get("search_queries_used") or [])
            preview = ""
            if last_agent and hist:
                arg0 = str((hist[-1] or {}).get("argument") or "")[:100].replace("\n", " ")
                preview = f"  last={last_agent!r}  {arg0!r}"
            print(
                f"  step {step:>3}  turn={last.get('current_turn')}  messages={hlen}  "
                f"queries={n_queries}  status={last.get('debate_status')}{preview}",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nERROR during debate run: {exc}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1

    if not last:
        print("ERROR: No state produced.", file=sys.stderr)
        return 1

    print("\n", flush=True)
    if args.no_terminal_transcript and out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(build_chat_transcript(last), encoding="utf-8")
        print(f"Transcript saved to: {out_path.resolve()}", flush=True)
        print(
            f"Messages in debate: {len(last.get('conversation_history') or [])}  |  status: {last.get('debate_status')}",
            flush=True,
        )
    else:
        _emit_final(last, out_path, echo=sys.stdout)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
