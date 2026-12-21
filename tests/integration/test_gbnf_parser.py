"""Integration tests pinning the GBNF grammar contract against the real parser.

Unit tests assert on the grammar *string* produced by :func:`schema_to_gbnf`;
nothing in them proves the actual llama.cpp GBNF parser accepts the output.
This suite spins up a real llama.cpp container (Docker) and feeds every
grammar shape the generator can produce to ``/completion``, asserting the
parser accepts them. If a llama.cpp build upgrade starts rejecting our
syntax (underscored rule names, multi-line bodies, bare alternation, ...),
these tests fail loudly instead of breaking ``format`` in production.

Opt-in: excluded from the default suite (see ``[tool.pytest.ini_options]``
in ``pyproject.toml``). Run with:

    uv run pytest -m integration
"""

import time

import pytest

from jamma.config import JAMMA_REGISTRY_PATH
from jamma.inference import JSON_GBNF, schema_to_gbnf
from jamma.models.registry import ModelRegistry

pytestmark = pytest.mark.integration
MODEL = "SmolLM2:135M"  # tiny: the parse step is model-independent
CONTAINER_NAME = "jamma-gbnf-integration"
PORT = 18080
HEALTH_TIMEOUT = 120.0


def _with_port(args: list[str], port: int) -> list[str]:
    out = list(args)
    if "--port" in out:
        idx = out.index("--port")
        if idx + 1 < len(out):
            out[idx + 1] = str(port)
    else:
        out.extend(["--port", str(port)])
    return out


@pytest.fixture(scope="module")
def llama_base_url():
    """Start a llama.cpp container for the test model, yield its base URL."""
    registry = ModelRegistry(JAMMA_REGISTRY_PATH)
    config = registry.get_model(MODEL)
    if config is None:
        pytest.skip(f"model {MODEL!r} is not in the registry; add it to run this test")

    try:
        import docker
    except ImportError:
        pytest.skip("the docker package is not available")

    try:
        client = docker.from_env()
        client.ping()
    except Exception as exc:  # DockerException and friends
        pytest.skip(f"Docker daemon is not available: {exc}")

    # clean up a leftover from a previously crashed run before the name is taken
    try:
        leftover = client.containers.get(CONTAINER_NAME)
    except Exception:
        leftover = None
    if leftover is not None:
        leftover.remove(force=True)

    container = client.containers.run(
        image=config.image,
        command=_with_port(config.runtime_args, PORT),
        volumes=config.volumes,
        name=CONTAINER_NAME,
        detach=True,
        ports={f"{PORT}/tcp": PORT},
    )
    base = f"http://localhost:{PORT}"
    try:
        import requests

        deadline = time.monotonic() + HEALTH_TIMEOUT
        healthy = False
        while time.monotonic() < deadline and not healthy:
            try:
                response = requests.get(f"{base}/health", timeout=3)
                healthy = response.status_code == 200
            except Exception:  # server still starting / connection refused
                pass
            if not healthy:
                time.sleep(1)
        if not healthy:
            pytest.skip(f"llama.cpp test server at {base} did not become healthy")
        yield base
    finally:
        try:
            container.stop(timeout=5)
        except Exception:  # best effort
            pass
        try:
            container.remove(force=True)
        except Exception:  # best effort
            pass


def assert_grammar_parses(base_url: str, grammar: str) -> None:
    """Feed a grammar to llama.cpp and assert the parser accepts it.

    A parse failure surfaces as HTTP 400 (``failed to parse grammar``);
    any 200 means the grammar was accepted, regardless of what the tiny
    model then emits — the output tokens are irrelevant to this test.
    """
    import requests

    response = requests.post(
        f"{base_url}/completion",
        json={"prompt": "hi", "n_predict": 8, "stream": False, "grammar": grammar},
        timeout=60,
    )
    if response.status_code != 200:
        raise AssertionError(
            f"llama.cpp rejected the grammar (HTTP {response.status_code}):\n"
            f"{response.text[:400]}\n--- grammar ---\n{grammar}"
        )


# The golden matrix: one entry per grammar construct the v1 generator can
# emit, including every parser quirk we hit (quoted keys, parenthesized
# alternation, safe rule names, `(...)?` optional-key groups).
GOLDEN_SCHEMAS = {
    "single_string_key": {
        "properties": {"msg": {"type": "string"}},
        "required": ["msg"],
    },
    "required_and_optional_keys": {
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "active": {"type": "boolean"},
        },
        "required": ["name"],
    },
    "string_enum": {
        "properties": {"status": {"type": "string", "enum": ["ok", "bad"]}},
        "required": ["status"],
    },
    "nested_object": {
        "properties": {
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
        },
        "required": ["address"],
    },
    "array_of_numbers": {
        "properties": {"scores": {"type": "array", "items": {"type": "number"}}},
        "required": ["scores"],
    },
    "array_of_strings": {
        "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
        "required": ["tags"],
    },
    "array_of_booleans": {
        "properties": {"flags": {"type": "array", "items": {"type": "boolean"}}},
        "required": ["flags"],
    },
    "boolean": {
        "properties": {"flag": {"type": "boolean"}},
        "required": ["flag"],
    },
    "integer": {
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
    },
    # key names that stress _safe_name; underscores in rule names are the
    # regression most likely to bite on a parser build change
    "special_key_names": {
        "properties": {
            "my-key": {"type": "string", "enum": ["a", "b"]},
            "my_key": {"type": "string"},
            "a.b": {"type": "array", "items": {"type": "number"}},
            "9lives": {"type": "object", "properties": {"z": {"type": "boolean"}}},
        },
        "required": ["my-key", "9lives"],
    },
}


@pytest.mark.parametrize("name", sorted(GOLDEN_SCHEMAS))
def test_generated_grammar_parses(llama_base_url, name):
    grammar = schema_to_gbnf(GOLDEN_SCHEMAS[name])
    assert_grammar_parses(llama_base_url, grammar)


def test_json_format_grammar_parses(llama_base_url):
    # format: "json" ships a fixed grammar; pin it too
    assert_grammar_parses(llama_base_url, JSON_GBNF)
