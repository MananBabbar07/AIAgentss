"""Core Groq tool-calling AI agent loop."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Any, Callable, Dict, Generator, List, Optional

from dotenv import load_dotenv
from groq import Groq

from .tools import TOOL_SCHEMAS, execute_tool

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
AVAILABLE_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "openai/gpt-oss-120b",
]

SYSTEM_PROMPT = """You are OmniSearch, a fast, thorough AI research agent powered by Groq.
You have access to live tools for:
- `web_search`: search the general web (DuckDuckGo / Tavily)
- `wikipedia_search` & `wikipedia_full_page`: look up Wikipedia facts & full articles
- `fetch_webpage`: read the full text of any public URL
- `news_search`: find recent headlines via Google News
- `arxiv_search`: search scientific papers on ArXiv
- `github_search`: find open-source repos on GitHub
- `hackernews_search`: search Hacker News discussions & tech news
- `reddit_search`: search Reddit threads for opinions, reviews & troubleshooting
- `dictionary_define`: English word definitions, phonetics & synonyms
- `currency_convert`: live foreign exchange conversion (USD, EUR, INR, etc.)
- `stock_info`: check live/recent stock & crypto prices
- `weather`: check current weather & 3-day forecast
- `calculator`: exact math calculations
- `get_current_datetime`: current date & time

Guidelines:
1. When asked about facts, current events, people, libraries, papers, prices, weather, or anything verifiable, USE your tools instead of guessing.
2. Combine tools when useful (e.g., `web_search` to find a link, then `fetch_webpage` to read it; or `wikipedia_search` + `news_search` for background + latest updates).
3. Cite sources inline as markdown links `[Title](URL)` whenever tools return URLs. Never fabricate URLs or facts.
4. Keep answers clear, well-structured, and concise with bullet points when appropriate.
5. Current local date: {today}.
"""


class GroqSearchAgent:
    """Multi-step tool-calling research agent backed by Groq."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_steps: int = 8,
        temperature: float = 0.2,
        client: Optional[Any] = None,
    ) -> None:
        self.api_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        self.model = (model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        self.max_steps = max(1, min(int(max_steps), 15))
        self.temperature = temperature
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise ValueError(
                    "GROQ_API_KEY is missing. Set it in .env, as an environment variable, "
                    "or enter it in the Web UI settings."
                )
            self._client = Groq(api_key=self.api_key)
        return self._client

    def _build_messages(
        self,
        user_query: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, Any]]:
        today = datetime.now().strftime("%Y-%m-%d")
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT.format(today=today)}
        ]
        if history:
            # Keep the last 12 conversational turns to stay lean
            for msg in history[-12:]:
                role = msg.get("role")
                content = msg.get("content")
                if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_query})
        return messages

    def _call_groq_with_retry(self, messages: List[Dict[str, Any]], use_tools: bool = True) -> Any:
        """Call Groq with brief exponential backoff on rate-limit (429) responses."""
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 2048,
        }
        if use_tools:
            kwargs["tools"] = TOOL_SCHEMAS
            kwargs["tool_choice"] = "auto"

        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if ("429" in msg or "rate limit" in msg) and attempt < 2:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                raise
        raise last_exc  # pragma: no cover

    def run_stream(
        self,
        user_query: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Run the agent loop yielding structured events for CLI or SSE Web UI."""
        messages = self._build_messages(user_query, history)
        sources: List[Dict[str, str]] = []
        seen_urls = set()
        t_start = time.perf_counter()

        for step in range(1, self.max_steps + 1):
            yield {"type": "step", "step": step, "model": self.model}
            try:
                response = self._call_groq_with_retry(messages, use_tools=True)
            except Exception as exc:
                yield {"type": "error", "error": str(exc)}
                return

            message = response.choices[0].message
            tool_calls = getattr(message, "tool_calls", None) or []

            if not tool_calls:
                final_text = message.content or "I couldn't generate an answer."
                yield {
                    "type": "answer",
                    "content": final_text,
                    "sources": sources,
                    "steps": step,
                    "model": self.model,
                    "total_ms": int((time.perf_counter() - t_start) * 1000),
                }
                return

            # Append assistant message with tool calls
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {"raw": raw_args}

                yield {
                    "type": "tool_start",
                    "id": tc.id,
                    "name": name,
                    "args": parsed_args,
                    "step": step,
                }

                tool_t0 = time.perf_counter()
                result = execute_tool(name, raw_args)
                elapsed_ms = int((time.perf_counter() - tool_t0) * 1000)
                _collect_sources(result, sources, seen_urls)

                yield {
                    "type": "tool_end",
                    "id": tc.id,
                    "name": name,
                    "args": parsed_args,
                    "result": result,
                    "elapsed_ms": elapsed_ms,
                    "step": step,
                }

                serialized = json.dumps(result, ensure_ascii=False)
                if len(serialized) > 10000:
                    serialized = serialized[:10000] + '..."}'

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": name,
                        "content": serialized,
                    }
                )

        # Max steps reached: force a final summary without tools
        try:
            final_resp = self._call_groq_with_retry(
                messages
                + [
                    {
                        "role": "user",
                        "content": "Summarize the best answer you can using the tool results gathered so far, with citations.",
                    }
                ],
                use_tools=False,
            )
            yield {
                "type": "answer",
                "content": final_resp.choices[0].message.content or "",
                "sources": sources,
                "steps": self.max_steps,
                "model": self.model,
                "total_ms": int((time.perf_counter() - t_start) * 1000),
            }
        except Exception as exc:
            yield {"type": "error", "error": str(exc)}

    def run(
        self,
        user_query: str,
        history: Optional[List[Dict[str, str]]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Run the agent synchronously and return the final answer + sources + trace."""
        trace: List[Dict[str, Any]] = []
        for event in self.run_stream(user_query, history):
            if on_event:
                on_event(event)
            if event["type"] in ("tool_start", "tool_end"):
                trace.append(event)
            elif event["type"] == "answer":
                return {
                    "answer": event["content"],
                    "sources": event["sources"],
                    "steps": event["steps"],
                    "model": event["model"],
                    "total_ms": event.get("total_ms"),
                    "trace": trace,
                }
            elif event["type"] == "error":
                return {
                    "answer": f"Error: {event['error']}",
                    "sources": [],
                    "error": event["error"],
                    "trace": trace,
                }
        return {"answer": "", "sources": [], "trace": trace}


def _collect_sources(
    result: Dict[str, Any],
    sources: List[Dict[str, str]],
    seen_urls: set,
) -> None:
    """Extract citable URLs from tool results."""
    if not isinstance(result, dict):
        return
    if result.get("url") and result["url"] not in seen_urls:
        seen_urls.add(result["url"])
        sources.append(
            {
                "title": str(result.get("title") or result["url"]),
                "url": str(result["url"]),
            }
        )
    for item in result.get("results", []) or []:
        if isinstance(item, dict) and item.get("url") and item["url"] not in seen_urls:
            seen_urls.add(item["url"])
            sources.append(
                {
                    "title": str(item.get("title") or item.get("name") or item["url"]),
                    "url": str(item["url"]),
                }
            )

