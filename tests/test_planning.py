import asyncio
import json

import httpx

from paperpilot.agent import plan_with_llm
from paperpilot.config import Settings


def test_planner_parses_fenced_json_from_chat_api(monkeypatch):
    original_client = httpx.AsyncClient

    def respond(request):
        payload = json.loads(request.content)
        assert payload["model"] == "test-planner"
        return httpx.Response(200, json={"choices": [{"message": {"content":
            '```json\n{"subquestions": ["graph retrieval", "graph retrieval", "recall"], '
            '"rationale": "Find methods and metrics."}\n```'
        }}]})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(respond), **kwargs,
    ))
    queries, rationale = asyncio.run(plan_with_llm("Find graph retrieval studies", [], Settings(llm_model="test-planner")))
    assert queries == ["graph retrieval", "recall"]
    assert rationale == "Find methods and metrics."
