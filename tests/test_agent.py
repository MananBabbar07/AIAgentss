"""Unit tests for the Groq OmniSearch AI Agent."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app as web_app
from agent import GroqSearchAgent, TOOL_FUNCTIONS, TOOL_SCHEMAS, execute_tool
from agent.tools import _is_safe_public_url, _unwrap_ddg_url


def test_tool_registry_matches_schemas():
    schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert schema_names == set(TOOL_FUNCTIONS.keys())
    assert "web_search" in schema_names
    assert "wikipedia_search" in schema_names
    assert "fetch_webpage" in schema_names
    assert "news_search" in schema_names
    assert "arxiv_search" in schema_names


def test_calculator_safe_and_blocks_code_execution():
    res = execute_tool("calculator", {"expression": "sqrt(144) + 2**3"})
    assert res["result"] == 20.0
    bad = execute_tool("calculator", {"expression": "__import__('os').system('echo hi')"})
    assert "error" in bad


def test_get_current_datetime():
    res = execute_tool("get_current_datetime", {})
    assert "local" in res and "utc" in res


def test_unwrap_ddg_url():
    wrapped = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&rut=abc"
    assert _unwrap_ddg_url(wrapped) == "https://example.com/page"
    assert _unwrap_ddg_url("https://openai.com") == "https://openai.com"


def test_ssrf_guard_blocks_private_urls():
    assert _is_safe_public_url("http://127.0.0.1:8000") is False
    assert _is_safe_public_url("http://localhost/admin") is False
    assert _is_safe_public_url("http://192.168.1.1") is False
    assert _is_safe_public_url("file:///etc/passwd") is False
    res = execute_tool("fetch_webpage", {"url": "http://127.0.0.1:8000/secret"})
    assert "error" in res


def test_wikipedia_search_mocked():
    search_resp = MagicMock()
    search_resp.json.return_value = {"query": {"search": [{"title": "Python (programming language)"}]}}
    extract_resp = MagicMock()
    extract_resp.json.return_value = {
        "query": {
            "pages": {
                "1": {
                    "title": "Python (programming language)",
                    "fullurl": "https://en.wikipedia.org/wiki/Python_(programming_language)",
                    "extract": "Python is a high-level programming language.",
                }
            }
        }
    }
    with patch("agent.tools._http_get", side_effect=[search_resp, extract_resp]):
        out = execute_tool("wikipedia_search", {"query": "Python"})
    assert len(out["results"]) == 1
    assert out["results"][0]["title"] == "Python (programming language)"


def test_web_search_ddg_html_mocked():
    html = """
    <div class="result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fgroq.com%2F">Groq Official</a>
      <a class="result__snippet">Fast AI inference powered by LPU.</a>
    </div>
    """
    mock_resp = MagicMock()
    mock_resp.text = html
    with patch.dict("os.environ", {"TAVILY_API_KEY": ""}, clear=False):
        with patch("agent.tools._http_get", return_value=mock_resp):
            out = execute_tool("web_search", {"query": "groq"})
    assert out["engine"] == "duckduckgo"
    assert out["results"][0]["url"] == "https://groq.com/"
    assert out["results"][0]["title"] == "Groq Official"


def test_arxiv_search_mocked():
    atom_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/1706.03762</id>
        <published>2017-06-12T00:00:00Z</published>
        <title>Attention Is All You Need</title>
        <summary>The dominant sequence transduction models...</summary>
        <author><name>Ashish Vaswani</name></author>
      </entry>
    </feed>"""
    mock_resp = MagicMock()
    mock_resp.content = atom_xml
    with patch("agent.tools._http_get", return_value=mock_resp):
        out = execute_tool("arxiv_search", {"query": "transformer"})
    assert len(out["results"]) == 1
    assert out["results"][0]["title"] == "Attention Is All You Need"
    assert out["results"][0]["authors"] == ["Ashish Vaswani"]


def test_news_search_mocked():
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>AI Breakthrough - Tech Daily</title>
        <link>https://example.com/news/1</link>
        <pubDate>Sat, 19 Dec 2026 08:00:00 GMT</pubDate>
        <source>Tech Daily</source>
      </item>
    </channel></rss>"""
    mock_resp = MagicMock()
    mock_resp.content = rss_xml
    with patch("agent.tools._http_get", return_value=mock_resp):
        out = execute_tool("news_search", {"query": "AI"})
    assert len(out["results"]) == 1
    assert out["results"][0]["source"] == "Tech Daily"


def test_dictionary_define_mocked():
    mock_resp = MagicMock()
    mock_resp.json.return_value = [
        {
            "word": "ephemeral",
            "phonetic": "/ɪˈfɛmərəl/",
            "meanings": [
                {
                    "partOfSpeech": "adjective",
                    "definitions": [{"definition": "Lasting for a very short time.", "example": "ephemeral trends"}],
                    "synonyms": ["transient"],
                }
            ],
        }
    ]
    with patch("agent.tools._http_get", return_value=mock_resp):
        out = execute_tool("dictionary_define", {"word": "ephemeral"})
    assert out["word"] == "ephemeral"
    assert out["meanings"][0]["part_of_speech"] == "adjective"


def test_hackernews_search_mocked():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "hits": [
            {
                "objectID": "12345",
                "title": "Show HN: Groq OmniSearch",
                "points": 210,
                "num_comments": 45,
                "author": "dev",
                "created_at": "2026-12-19T10:00:00Z",
                "url": "https://example.com/hn",
            }
        ]
    }
    with patch("agent.tools._http_get", return_value=mock_resp):
        out = execute_tool("hackernews_search", {"query": "groq"})
    assert len(out["results"]) == 1
    assert out["results"][0]["points"] == 210


def test_reddit_search_mocked():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "data": {
            "children": [
                {
                    "data": {
                        "title": "Best Groq models for agents?",
                        "subreddit": "LocalLLaMA",
                        "score": 88,
                        "num_comments": 19,
                        "selftext": "Llama 3.3 70B is great for tool calling.",
                        "permalink": "/r/LocalLLaMA/comments/abc/best_groq/",
                    }
                }
            ]
        }
    }
    with patch("agent.tools._http_get", return_value=mock_resp):
        out = execute_tool("reddit_search", {"query": "groq", "subreddit": "LocalLLaMA"})
    assert len(out["results"]) == 1
    assert out["results"][0]["subreddit"] == "r/LocalLLaMA"


def test_currency_convert_mocked():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"date": "2026-12-19", "rates": {"INR": 8450.0}}
    with patch("agent.tools._http_get", return_value=mock_resp):
        out = execute_tool("currency_convert", {"amount": 100, "from_currency": "USD", "to_currency": "INR"})
    assert out["converted"] == 8450.0
    assert out["rate"] == 84.5


def test_agent_multi_step_tool_loop_mocked():
    tc = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(
            name="calculator",
            arguments=json.dumps({"expression": "21 * 2"}),
        ),
    )
    resp1 = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
    )
    resp2 = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="The answer is 42.", tool_calls=[]))]
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [resp1, resp2]

    agent = GroqSearchAgent(api_key="test-key", client=mock_client)
    events = []
    result = agent.run("What is 21 * 2?", on_event=events.append)

    assert result["answer"] == "The answer is 42."
    assert result["steps"] == 2
    assert isinstance(result["total_ms"], int)
    assert any(e["type"] == "tool_start" and e["name"] == "calculator" for e in events)
    assert any(e["type"] == "tool_end" and e["result"]["result"] == 42 and isinstance(e["elapsed_ms"], int) for e in events)


def test_fastapi_endpoints():
    client = TestClient(web_app.app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    data = cfg.json()
    assert len(data["tools"]) == len(TOOL_SCHEMAS)
    assert data["default_model"]

    index = client.get("/")
    assert index.status_code == 200
    assert "OmniSearch" in index.text

