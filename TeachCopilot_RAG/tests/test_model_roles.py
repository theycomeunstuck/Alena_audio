"""Models are chosen per role in one place: chat answers, memory processing, embeddings.

Pure-Python tests with a recording HTTP session: no database, no Ollama.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from local_app.config import Settings, memory_model_name
from local_app.memory_service import MemoryWorker
from local_app.runtime import ModelUnavailableError, OllamaRuntime, warn_if_models_missing
from local_app.unified_memory import UnifiedMemoryService

MODEL_ENV = ("LOCAL_CHAT_MODEL", "LOCAL_MEMORY_MODEL", "LOCAL_EMBEDDING_MODEL", "LOCAL_CHAT_REASONING",
             "LOCAL_EXPERIMENTAL_PERSONAL_GRAPH", "LOCAL_CONTEXT_TOKENS", "LOCAL_GENERATION_SCHEDULER_DSN",
             "LOCAL_GENERATION_RUN_BUDGET_PATH")


@pytest.fixture
def env(monkeypatch):
    """Settings.from_env without the developer's .local.env."""
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    for name in MODEL_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


class Response:
    status_code = 200

    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class Session:
    def __init__(self, installed=("gemma4:12b", "bge-m3:latest")):
        self.installed, self.payloads = installed, []

    def get(self, url, timeout, allow_redirects):
        return Response({"models": [{"name": name, "digest": "sha256:" + name} for name in self.installed]})

    def post(self, url, json, timeout, allow_redirects):
        self.payloads.append(json)
        return Response({"done": True, "done_reason": "stop",
                         "message": {"role": "assistant", "content": '{"ok": true}',
                                     "thinking": "hidden chain"}})


def runtime_for(session=None, **overrides):
    settings = Settings(database_url="", **overrides)
    return OllamaRuntime(settings, session=session or Session())


ASK = [{"role": "user", "content": "вопрос"}]


def test_defaults_use_one_chat_model_for_answers_and_memory(env):
    settings = Settings.from_env()
    assert settings.chat_model == "gemma4:12b"
    assert memory_model_name(settings) == "gemma4:12b"
    assert settings.embedding_model == "bge-m3"
    assert settings.chat_reasoning == "off"


def test_environment_overrides_every_role(env):
    env.setenv("LOCAL_CHAT_MODEL", "qwen2.5:14b")
    env.setenv("LOCAL_MEMORY_MODEL", "llama3.1:8b")
    env.setenv("LOCAL_EMBEDDING_MODEL", "bge-m3:567m")
    env.setenv("LOCAL_CHAT_REASONING", " Medium ")
    settings = Settings.from_env()
    assert (settings.chat_model, memory_model_name(settings), settings.embedding_model,
            settings.chat_reasoning) == ("qwen2.5:14b", "llama3.1:8b", "bge-m3:567m", "medium")


def test_blank_values_fall_back_and_memory_follows_the_chat_model(env):
    env.setenv("LOCAL_CHAT_MODEL", "mistral-nemo")
    env.setenv("LOCAL_MEMORY_MODEL", "  ")
    env.setenv("LOCAL_CHAT_REASONING", "")
    settings = Settings.from_env()
    assert memory_model_name(settings) == "mistral-nemo"
    assert settings.chat_reasoning == "off"


def test_unknown_reasoning_level_names_the_setting(env):
    env.setenv("LOCAL_CHAT_REASONING", "maximum")
    with pytest.raises(ValueError, match="LOCAL_CHAT_REASONING.*off, low, medium, high"):
        Settings.from_env()


@pytest.mark.parametrize("overrides", [{"chat_model": "qwen2.5:14b"}, {"memory_model": "qwen2.5:14b"},
                                       {"embedding_model": "nomic-embed-text"}])
def test_only_the_experimental_graph_pins_models_and_says_how_to_change(overrides):
    Settings(**overrides)
    with pytest.raises(ValueError) as error:
        Settings(experimental_personal_graph_enabled=True, **overrides)
    message = str(error.value)
    for expected in ("LOCAL_CHAT_MODEL=gemma4:12b", "LOCAL_EMBEDDING_MODEL=bge-m3",
                     "LOCAL_EXPERIMENTAL_PERSONAL_GRAPH=0"):
        assert expected in message


def test_answers_use_the_chat_model_and_the_reasoning_switch():
    session = Session()
    runtime = runtime_for(session, chat_model="qwen3:8b", chat_reasoning="low")
    response = runtime.chat(ASK, max_output_tokens=192)
    payload = session.payloads[-1]
    assert payload["model"] == "qwen3:8b" and payload["think"] == "low"
    # Thinking tokens share num_predict, so the answer keeps its own allowance.
    assert payload["options"]["num_predict"] > 192
    assert "thinking" not in response["message"]


def test_reasoning_is_off_by_default_and_for_structured_decisions():
    session = Session()
    runtime_for(session).chat(ASK, max_output_tokens=192)
    assert session.payloads[-1]["think"] is False
    assert session.payloads[-1]["options"]["num_predict"] == 192
    runtime_for(session, chat_reasoning="high").chat_json(ASK, max_output_tokens=160)
    assert session.payloads[-1]["think"] is False
    assert session.payloads[-1]["options"]["num_predict"] == 160


@pytest.mark.parametrize("purpose, model", [
    ("summary", "memory-model"), ("extract", "memory-model"), ("extract_v2", "memory-model"),
    ("conversation_interests", "memory-model"), ("unified_personal_extract", "memory-model"),
    ("unified_session_summary_chunk", "memory-model"), ("unified_session_summary_reduce", "memory-model"),
    ("action", "answer-model"), ("lesson_generate", "answer-model"),
])
def test_worker_routes_memory_processing_to_the_memory_model(tmp_path, purpose, model):
    session = Session()
    runtime = runtime_for(session, chat_model="answer-model", memory_model="memory-model",
                          chat_reasoning="high",
                          memory_response_journal_path=str(tmp_path / "responses.sqlite3"))
    MemoryWorker(SimpleNamespace(dsn=None), runtime)._call(ASK, purpose, None)
    assert session.payloads[-1]["model"] == model
    assert session.payloads[-1]["think"] is False
    runtime.chat(ASK)
    assert session.payloads[-1]["model"] == "answer-model"


def test_direct_unified_processing_uses_the_memory_model_and_its_identity():
    session = Session(installed=("answer-model:latest", "memory-model:latest"))
    runtime = runtime_for(session, chat_model="answer-model", memory_model="memory-model")
    service = UnifiedMemoryService(SimpleNamespace(), runtime)
    assert service._model_identity() == "memory-model:latest@sha256:memory-model:latest"
    service._model_json(ASK, "unified_personal_extract", {"type": "object"})
    assert session.payloads[-1]["model"] == "memory-model"


def test_missing_model_message_names_the_model_the_setting_and_the_pull_command():
    runtime = runtime_for(Session(installed=("gemma4:12b", "bge-m3:latest")), memory_model="phi4:14b")
    with pytest.raises(ModelUnavailableError) as error:
        runtime.check_models()
    message = str(error.value)
    assert "phi4:14b (LOCAL_MEMORY_MODEL)" in message
    assert "ollama pull phi4:14b" in message and "127.0.0.1:11435" in message
    assert ".local.env" in message
    with pytest.raises(ModelUnavailableError, match="ollama pull absent-model"):
        runtime.model_identity("absent-model")


def test_startup_check_warns_without_stopping_the_process(caplog):
    logger = logging.getLogger("teachcopilot.test")
    with caplog.at_level(logging.WARNING):
        assert warn_if_models_missing(runtime_for(), logger) is None
        warning = warn_if_models_missing(runtime_for(chat_model="absent-model"), logger)
    assert "ollama pull absent-model" in warning and warning in caplog.text

    class Down:
        def get(self, *args, **kwargs):
            raise ConnectionError("refused")

    assert "Ollama" in warn_if_models_missing(runtime_for(Down()), logger)


def test_readiness_reports_the_configured_model_per_role():
    from fastapi.testclient import TestClient
    from local_app.api import create_app
    from tests.test_local_api import FakeRag, FakeRuntime, MemoryStore
    app = create_app(settings=Settings(database_url="", chat_model="qwen2.5:14b"), store=MemoryStore(),
                     runtime=FakeRuntime(), rag_service=FakeRag())
    body = TestClient(app).get("/health/ready").json()
    assert body["configured_models"] == {"chat": "qwen2.5:14b", "memory": "qwen2.5:14b", "embedding": "bge-m3"}


def test_personal_memory_accepts_any_chat_model_but_needs_bge_m3_vectors(monkeypatch):
    from local_app import personal_memory
    monkeypatch.setattr(personal_memory, "resolve_model_identities", lambda model: {
        "chat": {"name": model.model, "digest": "a" * 64},
        "embedding": {"name": "bge-m3", "digest": "b" * 64}})

    def runtime(embedding):
        return SimpleNamespace(context_tokens=16384, settings=SimpleNamespace(
            chat_model="qwen2.5:14b", embedding_model=embedding, ollama_url="http://127.0.0.1:11435"))

    assert personal_memory.SourceModel(runtime("bge-m3")).model == "qwen2.5:14b"
    with pytest.raises(ValueError, match="LOCAL_EMBEDDING_MODEL=bge-m3"):
        personal_memory.SourceModel(runtime("nomic-embed-text"))


def test_server_entry_point_runs_the_startup_model_check(monkeypatch):
    import server
    from fastapi.testclient import TestClient
    checked = []
    monkeypatch.setattr(server, "warn_if_models_missing", lambda runtime, logger: checked.append(runtime))
    with TestClient(server.app):
        pass
    for thread in server.startup_checks:
        thread.join(timeout=5)
    assert checked == [server.app.state.runtime]


def test_example_env_file_documents_every_model_setting():
    text = (ROOT / ".local.env.example").read_text(encoding="utf-8")
    for line in ("LOCAL_CHAT_MODEL=gemma4:12b", "LOCAL_MEMORY_MODEL=", "LOCAL_EMBEDDING_MODEL=bge-m3",
                 "LOCAL_CHAT_REASONING=off"):
        assert line in text.splitlines()
