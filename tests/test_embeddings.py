import json
from math import sqrt

import numpy as np
import pytest
import requests

from singlish.data.decontaminate import BenchmarkScreen
from singlish.data.dedup import deduplicate
from singlish.data.embeddings import ENDPOINT, EmbeddingError, OpenAIEmbeddingEncoder, make_encoder, validate_embedding_spec
from singlish.data.similarity import SimilarityDiagnostics


class Tokens:
    def encode(self, text, disallowed_special=()):
        assert disallowed_special == ()
        return [ord(character) for character in text]


class Limiter:
    def __init__(self):
        self.tokens, self.pauses = [], []

    def acquire(self, tokens):
        self.tokens.append(tokens)
        return True

    def pause(self, seconds):
        self.pauses.append(seconds)


class Response:
    def __init__(self, body=None, status=200, headers=None):
        self.body, self.status_code, self.headers = body, status, headers or {}

    def json(self):
        return self.body


def vector(axis=0):
    result = [0.] * 1536
    result[axis] = 1.
    return result


def body(payload):
    return {"model": "text-embedding-3-small", "usage": {"prompt_tokens": sum(map(len, payload["input"])), "total_tokens": sum(map(len, payload["input"]))},
            "data": [{"index": index, "embedding": vector(tokens[0] % 1536)} for index, tokens in reversed(list(enumerate(payload["input"])))]}


def encoder(tmp_path, transport=None, **spec):
    calls = []
    def send(payload):
        calls.append(payload)
        return transport(payload) if transport else Response(body(payload))
    instance = OpenAIEmbeddingEncoder({"provider": "openai", **spec}, root=tmp_path, transport=send, tokenizer=Tokens(), limiter=Limiter())
    return instance, calls


def test_request_order_deduplication_and_restart_cache(tmp_path):
    instance, calls = encoder(tmp_path)
    actual = instance.encode(["bbb", "aaa", "bbb"])
    assert np.array_equal(actual, [vector(ord("b")), vector(ord("a")), vector(ord("b"))])
    assert calls == [{"model": "text-embedding-3-small", "dimensions": 1536, "encoding_format": "float", "input": [[98] * 3, [97] * 3]}]
    report = instance.report()
    assert report["usage"]["prompt_tokens"] == 6 and report["usage"]["cache_misses"] == 2
    assert len(report["vectors"]) == 2
    instance.close()
    resumed, calls = encoder(tmp_path)
    assert np.array_equal(resumed.encode(["aaa", "bbb"]), actual[1::-1])
    assert calls == [] and resumed.report()["usage"]["cache_hits"] == 2
    assert resumed.report()["vectors"] == report["vectors"]
    resumed.close()


def test_bearer_auth_official_endpoint_and_environment_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.invalid")
    instance = OpenAIEmbeddingEncoder({"provider": "openai"}, root=tmp_path, tokenizer=Tokens(), limiter=Limiter())
    calls = []
    def post(url, **kwargs):
        calls.append((url, kwargs))
        return Response(body(kwargs["json"]))
    monkeypatch.setattr(instance.session, "post", post)
    instance.encode(["a"])
    assert calls[0][0] == ENDPOINT and calls[0][1]["timeout"] == 60
    assert instance.session.headers["Authorization"] == "Bearer test-secret"
    assert "test-secret" not in json.dumps(instance.report())
    instance.close()


def test_chunk_pooling_and_token_aware_batches(tmp_path):
    instance, calls = encoder(tmp_path, chunk_tokens=3, max_batch_tokens=4, batch_size=2)
    actual = instance.encode(["aaabb", "ccc", "dd"])
    assert calls[0]["input"] == [[97, 97, 97]]
    assert all(sum(map(len, call["input"])) <= 4 for call in calls)
    assert all(len(call["input"]) <= 2 for call in calls)
    expected = np.asarray(vector(97)) * 3 + np.asarray(vector(98)) * 2
    assert np.allclose(actual[0], expected / np.linalg.norm(expected))
    assert instance.stats["long_inputs"] == 1 and instance.stats["chunks"] == 4
    instance.close()


@pytest.mark.parametrize("change", [
    lambda data: data["data"].pop(),
    lambda data: data["data"][0].update(index=0),
    lambda data: data["data"][0].update(index=9),
    lambda data: data["data"][0].update(index=True),
    lambda data: data["data"][0].update(embedding=[1.]),
    lambda data: data["data"][0].update(embedding=[0.] * 1536),
    lambda data: data["data"][0].update(embedding=[float("nan")] * 1536),
    lambda data: data["data"][0].update(embedding=[float("inf")] * 1536),
    lambda data: data["data"][0].update(embedding=[True] * 1536),
    lambda data: data.pop("model"),
])
def test_malformed_vectors_and_responses_fail_closed(tmp_path, change):
    def send(payload):
        data = body(payload)
        change(data)
        return Response(data)
    instance, calls = encoder(tmp_path, send)
    with pytest.raises(EmbeddingError):
        instance.encode(["a", "b"])
    assert len(calls) == 1 and instance.cache.execute("SELECT count(*) FROM embeddings").fetchone()[0] == 0
    instance.close()


@pytest.mark.parametrize("text", ["", "  ", None])
def test_empty_inputs_identify_position_and_do_not_call_api(tmp_path, text):
    instance, calls = encoder(tmp_path)
    with pytest.raises(EmbeddingError, match="position 1"):
        instance.encode(["a", text])
    assert calls == []
    instance.close()


def test_empty_list_does_not_call_api(tmp_path):
    instance, calls = encoder(tmp_path)
    assert instance.encode([]).shape == (0, 1536) and calls == []
    instance.close()


def test_retry_after_transport_error_and_recovery(tmp_path):
    attempts = iter([requests.Timeout(), Response(status=429, headers={"Retry-After": "7"}), Response(status=503)])
    def send(payload):
        item = next(attempts, None)
        if isinstance(item, Exception):
            raise item
        return item or Response(body(payload))
    instance, calls = encoder(tmp_path, send)
    assert np.array_equal(instance.encode(["a"]), [vector(97)])
    assert len(calls) == 4 and instance.stats["retries"] == 3
    assert instance.limiter.pauses[1] == 7
    assert instance.stats["unknown_usage_requests"] == 3
    instance.close()


@pytest.mark.parametrize("status, expected", [(400, 1), (401, 1), (403, 1), (429, 5), (501, 5)])
def test_permanent_errors_and_retry_exhaustion(tmp_path, status, expected):
    instance, calls = encoder(tmp_path, lambda _: Response(status=status))
    with pytest.raises(EmbeddingError):
        instance.encode(["a"])
    assert len(calls) == expected
    instance.close()


def test_completed_batches_survive_later_failure(tmp_path):
    def send(payload):
        return Response(body(payload)) if payload["input"][0] == [97] else Response(status=401)
    instance, calls = encoder(tmp_path, send, batch_size=1)
    with pytest.raises(EmbeddingError):
        instance.encode(["a", "b"])
    instance.close()
    resumed, calls = encoder(tmp_path)
    resumed.encode(["a", "b"])
    assert calls[0]["input"] == [[98]] and len(calls) == 1
    resumed.close()


def test_identity_changes_and_cache_corruption(tmp_path):
    instance, _ = encoder(tmp_path)
    instance.encode(["a"])
    changed, calls = encoder(tmp_path, chunk_tokens=7000)
    changed.encode(["a"])
    assert len(calls) == 1
    changed.close()
    instance.cache.execute("UPDATE embeddings SET vector = '[]'")
    instance.cache.commit()
    with pytest.raises(EmbeddingError, match="Corrupt"):
        instance.encode(["a"])
    instance.close()


@pytest.mark.parametrize("spec", [{"model": "wrong"}, {"dimensions": 512}, {"chunk_tokens": 8193},
    {"batch_size": 2049}, {"max_batch_tokens": 300001}, {"max_attempts": 0},
    {"timeout_seconds": float("nan")}, {"tokens_per_minute": 10}, {"contamination_threshold": True},
    {"contamination_threshold": 0}, {"provider": "unknown"}, {"cache_dir": ""},
    {"base_url": "https://other.invalid"}])
def test_invalid_configuration(spec):
    with pytest.raises(ValueError):
        validate_embedding_spec({"provider": "openai", **spec})


def test_legacy_factory_keeps_e5(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("singlish.data.embeddings.E5Encoder", lambda spec: calls.append(spec) or "e5")
    assert make_encoder({"repo": "original", "revision": "pinned"}, tmp_path) == "e5"
    assert calls[0]["revision"] == "pinned"


def test_missing_credentials_fail_before_cache_creation(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingEncoder({"provider": "openai"}, root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_thresholds_are_strict_and_diagnostics_cover_both_sides():
    diagnostics = SimilarityDiagnostics(.5)
    diagnostics.observe("contamination", np.array([[.49, .5, .51]]), ["a"], ["b", "c", "d"])
    sample = diagnostics.report()["contamination"]["samples"]
    assert len(sample["at_or_below"]) == 2 and len(sample["above"]) == 1
    screen = BenchmarkScreen(["benchmark distinct"], threshold=1)
    screen.encoder = lambda texts: [[1, 0] for _ in texts]
    screen.vectors = np.array([[1., 0.]], dtype=np.float32)
    assert screen.matches("unrelated") == []
    screen.threshold = .99
    assert screen.matches("unrelated")[0]["kind"] == "semantic"


def test_diagnostics_are_bounded_and_do_not_duplicate_pairs():
    diagnostics = SimilarityDiagnostics()
    values = np.linspace(0, 1, 200).reshape(1, -1)
    for _ in range(2):
        diagnostics.observe("contamination", values, ["a"], [str(i) for i in range(200)])
    samples = diagnostics.report()["contamination"]["samples"]
    assert len(samples["above"]) == len(samples["at_or_below"]) == 10


def test_contamination_embeddings_are_not_used_for_deduplication(tmp_path):
    instance, calls = encoder(tmp_path)
    diagnostics = SimilarityDiagnostics()
    screen = BenchmarkScreen(["different benchmark context"], instance, diagnostics=diagnostics)
    records = [{"id": name, "contrast_group_id": "contrast", "messages": [{"role": "user", "content": text}]} for name, text in [("a", "different"), ("b", "distinct")]]
    assert screen.matches(records[0])
    before = len(calls)
    kept, logs, groups = deduplicate(records)
    assert len(kept) == 2 and not logs
    assert {tuple(link) for link in groups} == {("a", "b")}
    assert len(calls) == before
    assert diagnostics.report()["contamination"]["samples"]["above"]
    instance.close()


def test_embedding_failure_aborts_record_evaluation(tmp_path):
    from singlish.data.filters import evaluate_record
    from test_quality_pipeline import Judge, example
    instance, _ = encoder(tmp_path, lambda _: Response(status=401))
    screen = BenchmarkScreen(["frozen benchmark"])
    screen.encoder = instance
    screen.vectors = np.asarray([vector(97)], dtype=np.float32)
    with pytest.raises(EmbeddingError, match="401"):
        evaluate_record(example(), Judge(), screen=screen)
    instance.close()


def test_openai_check_is_offline_and_validates_config(tmp_path, monkeypatch, capsys):
    import yaml
    from singlish.data.mix import main
    from singlish.utils.run import PROJECT_ROOT
    spec = yaml.safe_load((PROJECT_ROOT / "configs/data/mix_v5.yaml").read_text())
    spec["generation_runs"] = []
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(spec))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    def forbidden(*args, **kwargs):
        pytest.fail("--check instantiated an encoder")
    monkeypatch.setattr("singlish.data.mix.make_encoder", forbidden)
    assert main(["--config", str(config), "--check"]) == 0
    assert "11950 retained targets" in capsys.readouterr().out
    spec["embedding"]["contamination_threshold"] = 2
    config.write_text(yaml.safe_dump(spec))
    with pytest.raises(SystemExit):
        main(["--config", str(config), "--check"])


def test_cache_validates_even_checksummed_zero_vectors(tmp_path):
    from hashlib import sha256
    instance, _ = encoder(tmp_path)
    instance.encode(["a"])
    raw = json.dumps([0.] * 1536)
    checksum = sha256(json.dumps([raw, "text-embedding-3-small"]).encode()).hexdigest()
    instance.cache.execute("UPDATE embeddings SET vector = ?, checksum = ?", (raw, checksum))
    instance.cache.commit()
    with pytest.raises(EmbeddingError, match="Invalid embedding cache"):
        instance.encode(["a"])
    instance.close()
