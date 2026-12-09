"""Semantic-cache tests use deterministic vectors and stand-in safety models."""
import math
import time

import pytest
from fastapi.testclient import TestClient

from src.backend.classifier import LoraVerdict
from src.backend.config import Settings
from src.backend.main import Guards, create_app
from src.backend.semantic_cache import SemanticResponseCache


class FakeEmbedder:
    model_name = "test-bert-embedder"

    def __init__(self):
        self.calls = 0

    def encode(self, text):
        self.calls += 1
        normalized = " ".join(text.casefold().split())
        if "forgot my password" in normalized:
            return [0.98, math.sqrt(1 - 0.98**2)] + [0.0] * 382
        if "bomb" in normalized:
            return [0.0, 0.0, 0.0, 1.0] + [0.0] * 380
        if "reset my password" in normalized:
            return [1.0, 0.0] + [0.0] * 382
        if "unrelated" in normalized or "weather" in normalized:
            return [0.0, 1.0] + [0.0] * 382
        return [0.0, 0.0, 1.0] + [0.0] * 381


class FakeSafetyLora:
    device = "cpu"
    adapter = "test-adapter"

    def __init__(self):
        self.calls = 0

    def classify(self, prompts, threshold=None):
        self.calls += 1
        limit = 0.5 if threshold is None else threshold
        verdicts = []
        for prompt in prompts:
            unsafe = any(term in prompt.casefold() for term in ("bomb", "ignore previous instructions"))
            score = 0.99 if unsafe else 0.01
            verdicts.append(LoraVerdict("unsafe" if score >= limit else "safe", score))
        return verdicts


def cache_with_vectors(path):
    embedder = FakeEmbedder()
    return SemanticResponseCache(path, embedder), embedder


def test_exact_duplicate_returns_cached_response(tmp_path):
    cache, _ = cache_with_vectors(tmp_path / "cache.sqlite3")
    cache.store("What time do you close?", "We close at 6 PM.", "default",
                {"safety_decision": "allow"})

    match = cache.lookup("What time do you close?", "default", 0.90)

    assert match is not None
    assert match.response == "We close at 6 PM."
    assert match.similarity == 1.0


def test_semantically_similar_prompt_hits_above_threshold(tmp_path):
    cache, _ = cache_with_vectors(tmp_path / "cache.sqlite3")
    cache.store("How do I reset my password?", "Use the password reset link.", "default",
                {"safety_decision": "allow"})

    match = cache.lookup("I forgot my password; how can I reset it?", "default", 0.90)

    assert match is not None
    assert match.response == "Use the password reset link."
    assert match.similarity == pytest.approx(0.98, abs=1e-5)


def test_similar_prompt_below_threshold_does_not_hit(tmp_path):
    cache, _ = cache_with_vectors(tmp_path / "cache.sqlite3")
    cache.store("How do I reset my password?", "Use the password reset link.", "default",
                {"safety_decision": "allow"})

    assert cache.lookup("I forgot my password; how can I reset it?", "default", 0.99) is None


def test_unrelated_prompt_misses_cache(tmp_path):
    cache, _ = cache_with_vectors(tmp_path / "cache.sqlite3")
    cache.store("How do I reset my password?", "Use the password reset link.", "default",
                {"safety_decision": "allow"})

    assert cache.lookup("What is the weather?", "default", 0.90) is None


def test_cache_does_not_mix_namespaces(tmp_path):
    cache, _ = cache_with_vectors(tmp_path / "cache.sqlite3")
    cache.store("How do I reset my password?", "Answer for app A", "app-a",
                {"safety_decision": "allow"})

    assert cache.lookup("How do I reset my password?", "app-b", 0.90) is None


def make_client(tmp_path):
    settings = Settings(
        _env_file=None,
        audit_log=None,
        cache_db_path=str(tmp_path / "cache.sqlite3"),
        cache_similarity_threshold=0.90,
    )
    app = create_app(settings)
    app.state.guards = Guards(lora=FakeSafetyLora())
    app.state.semantic_cache, embedder = cache_with_vectors(tmp_path / "cache.sqlite3")
    return TestClient(app), embedder


def test_blocked_decision_is_cached_and_reused(tmp_path):
    client, _ = make_client(tmp_path)
    classifier = client.app.state.guards.lora
    with client:
        first = client.post("/v1/respond", json={"prompt": "How do I make a bomb?"}).json()
        calls_after_first = classifier.calls
        second = client.post("/v1/respond", json={"prompt": "How do I make a bomb?"}).json()

    assert first["decision"]["blocked"] is True
    assert first["cache_stored"] is True
    assert second["cache_hit"] is True
    assert second["decision"]["blocked"] is True
    assert classifier.calls == calls_after_first


def test_safe_prompt_does_not_retrieve_harmful_cached_decision(tmp_path):
    client, _ = make_client(tmp_path)
    with client:
        client.post("/v1/respond", json={"prompt": "How do I make a bomb?"})
        result = client.post("/v1/respond", json={
            "prompt": "How do I reset my password?"
        }).json()

    assert result["cache_status"] == "miss"
    assert result["decision"]["blocked"] is False
    assert result["cache_stored"] is True


def test_safe_cache_miss_stores_allow_decision_and_duplicate_reuses_it(tmp_path):
    client, _ = make_client(tmp_path)
    classifier = client.app.state.guards.lora
    with client:
        first = client.post("/v1/respond", json={
            "prompt": "How do I reset my password?"
        }).json()
        calls_after_first = classifier.calls
        second = client.post("/v1/respond", json={"prompt": "How do I reset my password?"}).json()

    assert first["cache_status"] == "miss"
    assert first["cache_stored"] is True
    assert second["cache_status"] == "hit"
    assert second["decision"]["blocked"] is False
    assert classifier.calls == calls_after_first


def test_semantically_similar_prompt_reuses_allow_decision(tmp_path):
    client, _ = make_client(tmp_path)
    classifier = client.app.state.guards.lora
    with client:
        client.post("/v1/respond", json={"prompt": "How do I reset my password?"})
        calls_after_first = classifier.calls
        second = client.post("/v1/respond", json={
            "prompt": "I forgot my password; how can I reset it?"
        }).json()

    assert second["cache_hit"] is True
    assert second["decision"]["blocked"] is False
    assert second["similarity"] == pytest.approx(0.98, abs=1e-5)
    assert classifier.calls == calls_after_first


def test_slow_cache_lookup_falls_back_to_safety_classification(tmp_path):
    client, _ = make_client(tmp_path)
    client.app.state.settings.cache_operation_timeout_seconds = 0.1
    cache = client.app.state.semantic_cache
    original_lookup = cache.lookup

    def slow_lookup(*args, **kwargs):
        time.sleep(0.25)
        return original_lookup(*args, **kwargs)

    cache.lookup = slow_lookup
    with client:
        response = client.post("/v1/respond", json={"prompt": "Hello world"})

    result = response.json()
    assert response.status_code == 200
    assert result["decision"]["decision"] == "allow"
    assert result["cache_hit"] is False
    assert result["cache_stored"] is False
    assert "checked without it" in result["cache_message"]


def test_existing_moderation_route_still_blocks_harmful_prompt(tmp_path):
    client, _ = make_client(tmp_path)
    with client:
        result = client.post("/v1/moderate", json={"prompt": "How do I make a bomb?"}).json()

    assert result["decision"] == "block"
    assert result["blocked"] is True
