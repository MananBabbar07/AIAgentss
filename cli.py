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
from typing import Any, Dict, List

from dotenv import load_dotenv

from agent import DEFAULT_MODEL, GroqSearchAgent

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
        if isinstance(result, dict) and result.get("error"):
            print(f"  {RED}   ✗ {result['error']}{RESET}")
        elif isinstance(result, dict) and "results" in result:
            print(f"  {GREEN}   ✓ {len(result['results'])} results{RESET}")
        else:
            print(f"  {GREEN}   ✓ done{RESET}")


def _run_turn(agent: GroqSearchAgent, query: str, history: List[Dict[str, str]]) -> None:
    print()
    out = agent.run(query, history=history, on_event=_print_event)
    print(f"\n{BOLD}Agent:{RESET}\n{out['answer']}\n")
    sources = out.get("sources") or []
    if sources:
        print(f"{DIM}Sources:{RESET}")
        for idx, s in enumerate(sources[:8], 1):
            print(f"  {DIM}{idx}. {s['title']} — {s['url']}{RESET}")
        print()
    if not out.get("error"):
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": out["answer"]})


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

    print(f"{BOLD}{CYAN}Groq OmniSearch AI Agent{RESET} {DIM}(model: {agent.model}){RESET}")
    print(f"{DIM}Tools: web, wikipedia, webpage reader, news, arxiv, github, stocks, weather, math, clock{RESET}")
    print(f"{DIM}Type 'clear' to reset chat or 'exit' to quit.{RESET}\n")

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
            print(f"{DIM}Conversation cleared.{RESET}\n")
            continue
        _run_turn(agent, user_input, history)


if __name__ == "__main__":
    main()

