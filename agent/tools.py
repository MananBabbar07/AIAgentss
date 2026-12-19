"""Multi-source search and utility tools for the Groq AI Agent.

All tools except optional Tavily require zero extra API keys.
"""

from __future__ import annotations

import ast
import ipaddress
import json
import math
import operator
import os
import re
import socket
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from defusedxml import ElementTree as SafeET

USER_AGENT = (
    "GroqOmniSearchAgent/1.0 (https://github.com/local/ai-agent; "
    "educational research tool)"
)
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
DEFAULT_TIMEOUT = 12


def _http_get(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> requests.Response:
    merged_headers = {"User-Agent": USER_AGENT}
    if headers:
        merged_headers.update(headers)
    resp = requests.get(url, params=params, headers=merged_headers, timeout=timeout)
    resp.raise_for_status()
    return resp


def _truncate(text: str, max_chars: int) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n\n...[truncated]"


def _unwrap_ddg_url(href: str) -> str:
    """Extract the real destination URL from a DuckDuckGo redirect link."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    return href


def _is_safe_public_url(url: str) -> bool:
    """Allow only public http/https URLs (basic SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    hostname = parsed.hostname.lower()
    if hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return False
    try:
        ip = ipaddress.ip_address(hostname)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)
    except ValueError:
        pass
    try:
        for info in socket.getaddrinfo(hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
    except OSError:
        return False
    return True


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def web_search(query: str, max_results: int = 6) -> Dict[str, Any]:
    """Search the web using Tavily (if configured) or DuckDuckGo HTML/Lite."""
    query = (query or "").strip()
    if not query:
        return {"error": "Empty search query."}
    max_results = max(1, min(int(max_results or 6), 12))

    # Optional Tavily backend if user provided TAVILY_API_KEY
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            resp = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": tavily_key,
                    "query": query,
                    "max_results": max_results,
                    "include_answer": True,
                },
                timeout=DEFAULT_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            results = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("content", ""),
                }
                for item in data.get("results", [])[:max_results]
            ]
            return {
                "engine": "tavily",
                "query": query,
                "answer": data.get("answer"),
                "results": results,
            }
        except Exception:
            pass  # Fall back to DuckDuckGo

    # Primary keyless backend: DuckDuckGo HTML endpoint
    results: List[Dict[str, str]] = []
    try:
        resp = _http_get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"},
        )
        soup = BeautifulSoup(resp.text, "lxml")
        for node in soup.select(".result"):
            title_el = node.select_one(".result__a")
            snippet_el = node.select_one(".result__snippet")
            if not title_el:
                continue
            url = _unwrap_ddg_url(title_el.get("href", ""))
            title = title_el.get_text(" ", strip=True)
            snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
            if url and title:
                results.append({"title": title, "url": url, "snippet": snippet})
            if len(results) >= max_results:
                break
        if results:
            return {"engine": "duckduckgo", "query": query, "results": results}
    except Exception as exc:
        last_error = str(exc)
    else:
        last_error = "No results returned from DuckDuckGo HTML."

    # Fallback: DuckDuckGo Instant Answer API
    try:
        resp = _http_get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
        )
        data = resp.json()
        if data.get("AbstractText"):
            results.append(
                {
                    "title": data.get("Heading") or query,
                    "url": data.get("AbstractURL", ""),
                    "snippet": data.get("AbstractText", ""),
                }
            )
        for topic in data.get("RelatedTopics", []):
            if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
                results.append(
                    {
                        "title": topic["Text"][:80],
                        "url": topic["FirstURL"],
                        "snippet": topic["Text"],
                    }
                )
            if len(results) >= max_results:
                break
        if results:
            return {"engine": "duckduckgo_instant", "query": query, "results": results}
    except Exception as exc:
        last_error = f"{last_error}; fallback error: {exc}"

    return {"engine": "duckduckgo", "query": query, "results": [], "error": last_error}


def wikipedia_search(query: str, max_results: int = 3) -> Dict[str, Any]:
    """Search Wikipedia and return summaries and URLs for the best matching articles."""
    query = (query or "").strip()
    if not query:
        return {"error": "Empty Wikipedia query."}
    max_results = max(1, min(int(max_results or 3), 5))

    try:
        search_resp = _http_get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json",
            },
        )
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return {"query": query, "results": [], "message": "No Wikipedia articles found."}

        titles = [h["title"] for h in hits]
        extract_resp = _http_get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts|info",
                "exintro": 1,
                "explaintext": 1,
                "inprop": "url",
                "titles": "|".join(titles),
                "redirects": 1,
                "format": "json",
            },
        )
        pages = extract_resp.json().get("query", {}).get("pages", {})
        by_title = {p.get("title"): p for p in pages.values() if isinstance(p, dict)}

        results = []
        for title in titles:
            page = by_title.get(title)
            if not page:
                # Match case-insensitively if redirected
                for p in pages.values():
                    if isinstance(p, dict) and p.get("title", "").lower() == title.lower():
                        page = p
                        break
            if page:
                results.append(
                    {
                        "title": page.get("title", title),
                        "url": page.get(
                            "fullurl",
                            f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}",
                        ),
                        "summary": _truncate(page.get("extract", ""), 1800),
                    }
                )
        return {"query": query, "results": results}
    except Exception as exc:
        return {"query": query, "error": f"Wikipedia search failed: {exc}"}


def wikipedia_full_page(title: str, max_chars: int = 6000) -> Dict[str, Any]:
    """Fetch full plain-text content of a specific Wikipedia article."""
    title = (title or "").strip()
    if not title:
        return {"error": "Empty article title."}
    max_chars = max(500, min(int(max_chars or 6000), 12000))

    try:
        resp = _http_get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts|info",
                "explaintext": 1,
                "inprop": "url",
                "titles": title,
                "redirects": 1,
                "format": "json",
            },
        )
        pages = resp.json().get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        if not page or "missing" in page:
            return {"title": title, "error": f"Wikipedia article '{title}' not found."}
        return {
            "title": page.get("title", title),
            "url": page.get("fullurl", ""),
            "content": _truncate(page.get("extract", ""), max_chars),
        }
    except Exception as exc:
        return {"title": title, "error": f"Failed to fetch Wikipedia page: {exc}"}


def fetch_webpage(url: str, max_chars: int = 6000) -> Dict[str, Any]:
    """Fetch and extract readable text from any public webpage."""
    url = (url or "").strip()
    if not url:
        return {"error": "Empty URL."}
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if not _is_safe_public_url(url):
        return {"url": url, "error": "URL is blocked (only public http/https URLs allowed)."}
    max_chars = max(500, min(int(max_chars or 6000), 12000))

    try:
        resp = _http_get(
            url,
            headers={
                "User-Agent": BROWSER_UA,
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
            },
            timeout=15,
        )
        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/plain" in content_type or "application/json" in content_type:
            return {
                "url": resp.url,
                "title": resp.url,
                "content": _truncate(resp.text, max_chars),
            }
        if "html" not in content_type and content_type:
            return {
                "url": resp.url,
                "error": f"Unsupported content type: {content_type}",
            }

        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav", "aside"]):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else resp.url
        main = soup.find("article") or soup.find("main") or soup.body or soup
        text = main.get_text("\n", strip=True)
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 1]
        cleaned = "\n".join(lines)
        return {
            "url": resp.url,
            "title": title,
            "content": _truncate(cleaned, max_chars),
        }
    except Exception as exc:
        return {"url": url, "error": f"Failed to fetch webpage: {exc}"}


def news_search(query: str, max_results: int = 6) -> Dict[str, Any]:
    """Search recent news via Google News RSS feed (no API key required)."""
    query = (query or "").strip()
    if not query:
        return {"error": "Empty news query."}
    max_results = max(1, min(int(max_results or 6), 12))

    try:
        resp = _http_get(
            "https://news.google.com/rss/search",
            params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        )
        root = SafeET.fromstring(resp.content)
        results = []
        for item in root.findall("./channel/item")[:max_results]:
            title = item.findtext("title", default="").strip()
            link = item.findtext("link", default="").strip()
            pub_date = item.findtext("pubDate", default="").strip()
            source_el = item.find("source")
            source = source_el.text.strip() if source_el is not None and source_el.text else ""
            results.append(
                {
                    "title": title,
                    "source": source,
                    "published": pub_date,
                    "url": link,
                }
            )
        return {"query": query, "results": results}
    except Exception as exc:
        return {"query": query, "error": f"News search failed: {exc}"}


def arxiv_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    """Search scientific and AI research papers on ArXiv."""
    query = (query or "").strip()
    if not query:
        return {"error": "Empty ArXiv query."}
    max_results = max(1, min(int(max_results or 5), 10))

    try:
        resp = _http_get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending",
            },
        )
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = SafeET.fromstring(resp.content)
        results = []
        for entry in root.findall("atom:entry", ns):
            title = re.sub(r"\s+", " ", entry.findtext("atom:title", default="", namespaces=ns)).strip()
            summary = re.sub(r"\s+", " ", entry.findtext("atom:summary", default="", namespaces=ns)).strip()
            published = entry.findtext("atom:published", default="", namespaces=ns)[:10]
            url = entry.findtext("atom:id", default="", namespaces=ns).strip()
            authors = [
                a.findtext("atom:name", default="", namespaces=ns).strip()
                for a in entry.findall("atom:author", ns)
            ]
            results.append(
                {
                    "title": title,
                    "authors": authors[:5],
                    "published": published,
                    "url": url,
                    "summary": _truncate(summary, 500),
                }
            )
        return {"query": query, "results": results}
    except Exception as exc:
        return {"query": query, "error": f"ArXiv search failed: {exc}"}


def github_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    """Search public GitHub repositories."""
    query = (query or "").strip()
    if not query:
        return {"error": "Empty GitHub query."}
    max_results = max(1, min(int(max_results or 5), 10))

    try:
        resp = _http_get(
            "https://api.github.com/search/repositories",
            params={"q": query, "sort": "stars", "order": "desc", "per_page": max_results},
            headers={"Accept": "application/vnd.github+json"},
        )
        items = resp.json().get("items", [])
        results = [
            {
                "name": repo.get("full_name", ""),
                "stars": repo.get("stargazers_count", 0),
                "language": repo.get("language") or "Unknown",
                "description": repo.get("description") or "",
                "url": repo.get("html_url", ""),
                "updated_at": (repo.get("updated_at") or "")[:10],
            }
            for repo in items[:max_results]
        ]
        return {"query": query, "results": results}
    except Exception as exc:
        return {"query": query, "error": f"GitHub search failed: {exc}"}


def stock_info(symbol: str) -> Dict[str, Any]:
    """Get current/recent price and key stats for a stock or crypto ticker (e.g. AAPL, BTC-USD)."""
    symbol = (symbol or "").strip().upper()
    if not symbol:
        return {"error": "Empty ticker symbol."}
    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        info = ticker.info or {}
        price = (
            info.get("currentPrice")
            or info.get("regularMarketPrice")
            or info.get("previousClose")
        )
        if price is None:
            hist = ticker.history(period="5d")
            if not hist.empty:
                price = round(float(hist["Close"].iloc[-1]), 4)
        return {
            "symbol": symbol,
            "name": info.get("shortName") or info.get("longName") or symbol,
            "price": price,
            "currency": info.get("currency", "USD"),
            "previous_close": info.get("previousClose"),
            "day_high": info.get("dayHigh"),
            "day_low": info.get("dayLow"),
            "market_cap": info.get("marketCap"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
        }
    except Exception as exc:
        return {"symbol": symbol, "error": f"Stock lookup failed: {exc}"}


def weather(location: str) -> Dict[str, Any]:
    """Get current weather and 3-day forecast using Open-Meteo (no API key needed)."""
    location = (location or "").strip()
    if not location:
        return {"error": "Empty location."}
    try:
        geo = _http_get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
        ).json()
        results = geo.get("results") or []
        if not results:
            return {"location": location, "error": f"Location '{location}' not found."}
        place = results[0]
        lat, lon = place["latitude"], place["longitude"]
        fc = _http_get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": 3,
                "timezone": "auto",
            },
        ).json()
        return {
            "location": f"{place.get('name')}, {place.get('country', '')}".strip(", "),
            "timezone": fc.get("timezone"),
            "current": fc.get("current", {}),
            "current_units": fc.get("current_units", {}),
            "daily_forecast": fc.get("daily", {}),
        }
    except Exception as exc:
        return {"location": location, "error": f"Weather lookup failed: {exc}"}


def dictionary_define(word: str) -> Dict[str, Any]:
    """Look up English word definitions, phonetics, examples, and synonyms."""
    word = (word or "").strip().lower()
    if not word:
        return {"error": "Empty word."}
    try:
        resp = _http_get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{quote_plus(word)}")
        entries = resp.json()
        if not isinstance(entries, list) or not entries:
            return {"word": word, "error": f"No definition found for '{word}'."}
        entry = entries[0]
        meanings = []
        for m in entry.get("meanings", [])[:4]:
            defs = [
                {
                    "definition": d.get("definition", ""),
                    "example": d.get("example", ""),
                }
                for d in m.get("definitions", [])[:3]
            ]
            meanings.append(
                {
                    "part_of_speech": m.get("partOfSpeech", ""),
                    "definitions": defs,
                    "synonyms": (m.get("synonyms") or [])[:6],
                }
            )
        return {
            "word": entry.get("word", word),
            "phonetic": entry.get("phonetic", ""),
            "meanings": meanings,
            "url": f"https://en.wiktionary.org/wiki/{quote_plus(word)}",
        }
    except Exception as exc:
        return {"word": word, "error": f"Dictionary lookup failed: {exc}"}


def hackernews_search(query: str, max_results: int = 6) -> Dict[str, Any]:
    """Search Hacker News stories and discussions via Algolia API (no key needed)."""
    query = (query or "").strip()
    if not query:
        return {"error": "Empty Hacker News query."}
    max_results = max(1, min(int(max_results or 6), 12))
    try:
        resp = _http_get(
            "https://hn.algolia.com/api/v1/search",
            params={"query": query, "tags": "story", "hitsPerPage": max_results},
        )
        hits = resp.json().get("hits", [])
        results = [
            {
                "title": h.get("title") or "",
                "points": h.get("points") or 0,
                "comments": h.get("num_comments") or 0,
                "author": h.get("author") or "",
                "created_at": (h.get("created_at") or "")[:10],
                "url": h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                "hn_discussion": f"https://news.ycombinator.com/item?id={h.get('objectID')}",
            }
            for h in hits[:max_results]
        ]
        return {"query": query, "results": results}
    except Exception as exc:
        return {"query": query, "error": f"Hacker News search failed: {exc}"}


def reddit_search(query: str, subreddit: Optional[str] = None, max_results: int = 6) -> Dict[str, Any]:
    """Search Reddit posts via public JSON endpoint (no API key needed)."""
    query = (query or "").strip()
    if not query:
        return {"error": "Empty Reddit query."}
    max_results = max(1, min(int(max_results or 6), 10))
    sub = (subreddit or "").strip().lstrip("r/").strip("/")
    endpoint = f"https://www.reddit.com/r/{quote_plus(sub)}/search.json" if sub else "https://www.reddit.com/search.json"
    params: Dict[str, Any] = {"q": query, "limit": max_results, "sort": "relevance"}
    if sub:
        params["restrict_sr"] = 1
    try:
        resp = _http_get(endpoint, params=params, headers={"User-Agent": USER_AGENT})
        children = resp.json().get("data", {}).get("children", [])
        results = []
        for child in children[:max_results]:
            post = child.get("data", {})
            permalink = post.get("permalink", "")
            results.append(
                {
                    "title": post.get("title", ""),
                    "subreddit": f"r/{post.get('subreddit', '')}",
                    "score": post.get("score", 0),
                    "comments": post.get("num_comments", 0),
                    "snippet": _truncate(post.get("selftext", ""), 300),
                    "url": f"https://www.reddit.com{permalink}" if permalink else post.get("url", ""),
                }
            )
        return {"query": query, "subreddit": sub or "all", "results": results}
    except Exception as exc:
        return {"query": query, "error": f"Reddit search failed: {exc}"}


def currency_convert(amount: float, from_currency: str, to_currency: str) -> Dict[str, Any]:
    """Convert currency using live exchange rates from Frankfurter API (no key needed)."""
    src = (from_currency or "").strip().upper()
    dst = (to_currency or "").strip().upper()
    if not src or not dst:
        return {"error": "Both from_currency and to_currency are required (e.g. USD, EUR, INR)."}
    try:
        amt = float(amount)
    except (TypeError, ValueError):
        return {"error": f"Invalid amount: {amount}"}
    if src == dst:
        return {"amount": amt, "from": src, "to": dst, "converted": amt, "rate": 1.0}
    try:
        resp = _http_get(
            "https://api.frankfurter.app/latest",
            params={"amount": amt, "from": src, "to": dst},
        )
        data = resp.json()
        rates = data.get("rates", {})
        if dst not in rates:
            return {"error": f"Currency '{dst}' not supported."}
        converted = round(float(rates[dst]), 4)
        rate = round(converted / amt, 6) if amt else None
        return {
            "amount": amt,
            "from": src,
            "to": dst,
            "converted": converted,
            "rate": rate,
            "date": data.get("date", ""),
        }
    except Exception as exc:
        return {"error": f"Currency conversion failed: {exc}"}


# Safe AST evaluator for calculator
_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_ALLOWED_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
}
_ALLOWED_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _safe_eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
        return _ALLOWED_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_safe_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        args = [_safe_eval_node(a) for a in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> Dict[str, Any]:
    """Safely evaluate a mathematical expression."""
    expression = (expression or "").strip()
    if not expression:
        return {"error": "Empty expression."}
    try:
        tree = ast.parse(expression, mode="eval")
        value = _safe_eval_node(tree)
        return {"expression": expression, "result": value}
    except Exception as exc:
        return {"expression": expression, "error": f"Invalid math expression: {exc}"}


def get_current_datetime() -> Dict[str, str]:
    """Get the current local and UTC date and time."""
    now_local = datetime.now().astimezone()
    now_utc = datetime.now(timezone.utc)
    return {
        "local": now_local.isoformat(),
        "local_readable": now_local.strftime("%A, %B %d, %Y %I:%M %p %Z"),
        "utc": now_utc.isoformat(),
    }


# ---------------------------------------------------------------------------
# Tool registry & Groq/OpenAI JSON schemas
# ---------------------------------------------------------------------------

TOOL_FUNCTIONS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "web_search": web_search,
    "wikipedia_search": wikipedia_search,
    "wikipedia_full_page": wikipedia_full_page,
    "fetch_webpage": fetch_webpage,
    "news_search": news_search,
    "arxiv_search": arxiv_search,
    "github_search": github_search,
    "hackernews_search": hackernews_search,
    "reddit_search": reddit_search,
    "dictionary_define": dictionary_define,
    "currency_convert": currency_convert,
    "stock_info": stock_info,
    "weather": weather,
    "calculator": calculator,
    "get_current_datetime": get_current_datetime,
}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the general web (DuckDuckGo or Tavily) for current info, docs, websites, tutorials, products, or anything online.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "description": "Number of results (1-12).", "default": 6},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wikipedia_search",
            "description": "Search Wikipedia and return article summaries and URLs for factual, historical, scientific, or biographical questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic or entity to look up on Wikipedia."},
                    "max_results": {"type": "integer", "description": "Number of articles (1-5).", "default": 3},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wikipedia_full_page",
            "description": "Fetch the full plain-text content of a specific Wikipedia article title for deep reading.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Exact Wikipedia article title."},
                    "max_chars": {"type": "integer", "description": "Maximum characters to return.", "default": 6000},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": "Fetch and extract clean readable text from a specific public http/https webpage URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to read."},
                    "max_chars": {"type": "integer", "description": "Maximum characters to return.", "default": 6000},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "news_search",
            "description": "Search latest breaking news and recent headlines via Google News RSS.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "News topic or query."},
                    "max_results": {"type": "integer", "description": "Number of articles (1-12).", "default": 6},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arxiv_search",
            "description": "Search scientific, ML, physics, math, and CS research papers on ArXiv.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Research topic or paper title."},
                    "max_results": {"type": "integer", "description": "Number of papers (1-10).", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_search",
            "description": "Search public GitHub repositories sorted by stars.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Repository topic or keywords."},
                    "max_results": {"type": "integer", "description": "Number of repos (1-10).", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hackernews_search",
            "description": "Search Hacker News stories, tech launches, and developer discussions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic or keywords to search on Hacker News."},
                    "max_results": {"type": "integer", "description": "Number of stories (1-12).", "default": 6},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reddit_search",
            "description": "Search Reddit posts for real-world user opinions, reviews, and troubleshooting threads.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "subreddit": {"type": "string", "description": "Optional subreddit name without r/ (e.g. LocalLLaMA)."},
                    "max_results": {"type": "integer", "description": "Number of posts (1-10).", "default": 6},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dictionary_define",
            "description": "Look up English word definitions, phonetics, usage examples, and synonyms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "word": {"type": "string", "description": "Word to define."},
                },
                "required": ["word"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "currency_convert",
            "description": "Convert an amount between currencies using live exchange rates (e.g. USD to INR, EUR to GBP).",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Amount to convert."},
                    "from_currency": {"type": "string", "description": "3-letter source currency code (e.g. USD)."},
                    "to_currency": {"type": "string", "description": "3-letter target currency code (e.g. INR)."},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stock_info",
            "description": "Look up current/recent stock or cryptocurrency price and basic market stats using ticker symbol (e.g. AAPL, NVDA, BTC-USD).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Ticker symbol."},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get current weather and 3-day forecast for a city or location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name, e.g. Tokyo, London, Mumbai."},
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Safely evaluate arithmetic and math expressions (supports sqrt, sin, cos, log, exp, pi, e, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression to evaluate."},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current local and UTC date and time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def execute_tool(name: str, raw_args: str | Dict[str, Any]) -> Dict[str, Any]:
    """Execute a registered tool safely and return a JSON-serializable dict."""
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}

    if isinstance(raw_args, str):
        raw_args = raw_args.strip() or "{}"
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return {"error": f"Invalid JSON arguments for {name}: {exc}"}
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        args = {}

    if not isinstance(args, dict):
        return {"error": f"Arguments for {name} must be an object."}

    try:
        return fn(**args)
    except TypeError as exc:
        return {"error": f"Bad arguments for {name}: {exc}"}
    except Exception as exc:
        return {"error": f"Tool {name} raised an exception: {exc}"}

