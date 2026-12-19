"""Interactive CLI for the Groq OmniSearch AI Agent.

Usage:
    python cli.py                       # interactive chat loop
    python cli.py "your question here"  # one-shot query
    python cli.py --model llama-3.1-8b-instant
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from agent import DEFAULT_MODEL, GroqSearchAgent, TOOL_SCHEMAS

load_dotenv()

CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
DIM = "\033[2m"
BOLD = "\033[1m"
RED = "\033[91m"
RESET = "\033[0m"


def _enable_ansi() -> None:
    if os.name == "nt":
        os.system("")  # Enables ANSI colors in Windows Terminal / cmd


def _print_event(event: Dict[str, Any]) -> None:
    etype = event.get("type")
    if etype == "tool_start":
        args_str = ", ".join(f"{k}={v!r}" for k, v in (event.get("args") or {}).items())
        print(f"  {CYAN}⚡ [{event['name']}]{RESET} {DIM}({args_str}){RESET}")
    elif etype == "tool_end":
        result = event.get("result") or {}
        elapsed = event.get("elapsed_ms")
        timing = f" {DIM}({elapsed}ms){RESET}" if elapsed is not None else ""
        if isinstance(result, dict) and result.get("error"):
            print(f"  {RED}   ✗ {result['error']}{timing}{RESET}")
        elif isinstance(result, dict) and "results" in result:
            print(f"  {GREEN}   ✓ {len(result['results'])} results{timing}{RESET}")
        else:
            print(f"  {GREEN}   ✓ done{timing}{RESET}")


def _run_turn(agent: GroqSearchAgent, query: str, history: List[Dict[str, str]]) -> str:
    print()
    out = agent.run(query, history=history, on_event=_print_event)
    total_ms = out.get("total_ms")
    meta = f" {DIM}({total_ms}ms, {out.get('steps', 1)} steps){RESET}" if total_ms is not None else ""
    print(f"\n{BOLD}Agent:{RESET}{meta}\n{out['answer']}\n")
    sources = out.get("sources") or []
    if sources:
        print(f"{DIM}Sources:{RESET}")
        for idx, s in enumerate(sources[:8], 1):
            print(f"  {DIM}{idx}. {s['title']} — {s['url']}{RESET}")
        print()
    if not out.get("error"):
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": out["answer"]})
    return out["answer"]


def main() -> None:
    _enable_ansi()
    parser = argparse.ArgumentParser(description="Groq OmniSearch AI Agent CLI")
    parser.add_argument("query", nargs="*", help="Optional one-shot query")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Groq model ID")
    parser.add_argument("--api-key", default=None, help="Override GROQ_API_KEY")
    parser.add_argument("--max-steps", type=int, default=8, help="Max tool-calling steps")
    args = parser.parse_args()

    agent = GroqSearchAgent(
        api_key=args.api_key,
        model=args.model,
        max_steps=args.max_steps,
    )

    if not agent.api_key:
        print(
            f"{YELLOW}GROQ_API_KEY not found in environment or .env.{RESET}\n"
            f"Create a .env file (copy .env.example) or set GROQ_API_KEY.\n"
        )
        try:
            key = input("Or paste your Groq API key now (skips saving): ").strip()
        except (EOFError, KeyboardInterrupt):
            sys.exit(1)
        if not key:
            sys.exit(1)
        agent.api_key = key

    history: List[Dict[str, str]] = []
    if args.query:
        _run_turn(agent, " ".join(args.query), history)
        return

    print(f"{BOLD}{CYAN}Groq OmniSearch AI Agent{RESET} {DIM}(model: {agent.model}, {len(TOOL_SCHEMAS)} tools){RESET}")
    print(f"{DIM}Commands: /tools | /model <id> | /save <file.md> | clear | exit{RESET}\n")

    last_answer = ""
    while True:
        try:
            user_input = input(f"{BOLD}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Bye!")
            break
        if user_input.lower() == "clear":
            history.clear()
            last_answer = ""
            print(f"{DIM}Conversation cleared.{RESET}\n")
            continue
        if user_input.lower() == "/tools":
            for t in TOOL_SCHEMAS:
                fn = t["function"]
                print(f"  {CYAN}{fn['name']}{RESET}: {DIM}{fn['description']}{RESET}")
            print()
            continue
        if user_input.lower().startswith("/model "):
            new_model = user_input[7:].strip()
            if new_model:
                agent.model = new_model
                print(f"{GREEN}Switched model to:{RESET} {new_model}\n")
            continue
        if user_input.lower().startswith("/save"):
            target = user_input[5:].strip() or "answer.md"
            if not last_answer:
                print(f"{YELLOW}No answer to save yet.{RESET}\n")
            else:
                Path(target).write_text(last_answer, encoding="utf-8")
                print(f"{GREEN}Saved last answer to {target}{RESET}\n")
            continue
        last_answer = _run_turn(agent, user_input, history)


if __name__ == "__main__":
    main()

