"""Every test runs on both providers, through the real SDKs and a real server.

Only the remote provider is fake, so no API key is needed.
"""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from rag import split_into_chunks  # noqa: E402
from schemas import Quiz  # noqa: E402

MODELS = {"mistral": "test-mistral", "openai": "test-openai"}


def start_server(app: str, folder: Path, env: dict[str, str], ready: str):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", app, "--port", str(port), "--log-level", "warning"],
        cwd=folder,
        env=os.environ | env,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(150):
        try:
            httpx.get(url + ready)
            return process, url
        except httpx.TransportError:
            if process.poll() is not None:
                break
            time.sleep(0.1)
    process.kill()
    raise RuntimeError(f"{app} did not start")


@pytest.fixture(scope="session")
def fake():
    process, url = start_server("fake_provider:app", ROOT / "tests", {}, "/docs")
    with httpx.Client(base_url=url) as client:
        yield client
    process.terminate()
    process.wait()


@pytest.fixture(scope="session", params=["mistral", "openai"])
def server(request, fake):
    base = str(fake.base_url).rstrip("/")
    env = {
        "LLM_PROVIDER": request.param,
        "MISTRAL_API_KEY": "fake",
        "OPENAI_API_KEY": "fake",
        "MISTRAL_BASE_URL": base,
        "OPENAI_BASE_URL": base + "/v1",
        "MISTRAL_MODEL": MODELS["mistral"],
        "OPENAI_MODEL": MODELS["openai"],
        "LLM_MAX_RETRIES": "3",
        "LLM_RETRY_BASE_DELAY": "0.05",
    }
    process, url = start_server("main:app", ROOT, env, "/health")
    with httpx.Client(base_url=url, timeout=30) as client:
        yield request.param, client
    process.terminate()
    process.wait()


@pytest.fixture
def api(server, fake):
    fake.post("/control", json={})
    return server[1]


def test_provider_switch(server, api, fake):
    provider, _ = server
    assert api.get("/health").json()["provider"] == provider
    api.get("/chat", params={"question": "Hi"})
    assert fake.get("/calls").json()[0]["model"] == MODELS[provider]


def test_chat_streams_and_server_stays_responsive(api):
    times, text = [], ""
    with api.stream("GET", "/chat", params={"question": "Tips?"}) as response:
        assert response.status_code == 200
        for piece in response.iter_text():
            if not times:  # another request is served while this one is streaming
                start = time.perf_counter()
                assert httpx.get(f"{api.base_url}/health").status_code == 200
                assert time.perf_counter() - start < 0.4
            times.append(time.perf_counter())
            text += piece
    assert text == "Sleep well, practise and révise."
    assert len(times) >= 3
    assert times[-1] - times[0] > 0.2


def test_quiz_is_schema_valid(api, fake):
    response = api.post("/quiz", json={"topic": "water", "num_questions": 2})
    assert response.status_code == 200
    assert len(Quiz.model_validate(response.json()).questions) == 2
    assert fake.get("/calls").json()[0]["response_format"] == {"type": "json_object"}


def test_quiz_recovers_from_one_bad_reply(api, fake):
    fake.post("/control", json={"bad_quizzes": 1})
    assert api.post("/quiz", json={"topic": "water"}).status_code == 200


def test_quiz_never_returns_invalid_data(api, fake):
    fake.post("/control", json={"bad_quizzes": 9})
    assert api.post("/quiz", json={"topic": "water"}).status_code == 502


@pytest.mark.parametrize("path", ["/chat", "/quiz"])
def test_429_is_retried(api, fake, path):
    fake.post("/control", json={"rate_limits": 2})
    if path == "/chat":
        response = api.get(path, params={"question": "Hi"})
    else:
        response = api.post(path, json={"topic": "water"})
    assert response.status_code == 200
    assert len(fake.get("/calls").json()) == 3  # 2 refusals + 1 success


def test_429_gives_up_eventually(api, fake):
    fake.post("/control", json={"rate_limits": 99})
    assert api.get("/chat", params={"question": "Hi"}).status_code == 429
    assert len(fake.get("/calls").json()) == 4  # 1 try + 3 retries


def test_other_errors_are_not_retried(api, fake):
    fake.post("/control", json={"status": 401})
    assert api.get("/chat", params={"question": "Hi"}).status_code == 502
    assert len(fake.get("/calls").json()) == 1


def test_rag_answers_from_notes(api):
    assert api.post("/ask", json={"question": "Hi"}).status_code == 409
    notes = "The mitochondria powers the cell.\n\nA river flows.\n\nThe revolution began in 1789.\n\nCats sleep."
    assert api.post("/notes", json={"text": notes}).json() == {"chunks_added": 4, "total_chunks": 4}
    body = api.post("/ask", json={"question": "What powers a cell?"}).json()
    assert body["sources"][0] == "The mitochondria powers the cell."
    assert "mitochondria" in body["answer"]


def test_chunks_overlap_and_lose_nothing():
    words = [str(i) for i in range(250)]
    chunks = split_into_chunks(" ".join(words))
    assert [len(c.split()) for c in chunks] == [120, 120, 50]
    assert set(" ".join(chunks).split()) == set(words)
