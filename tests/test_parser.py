import hashlib

import pytest

from jamma.config import DEFAULT_VOLUMES, LLAMA_CPP_MODEL_DIR, LLAMACPP_IMAGE
from jamma.models.parser import ModelfileParser
from jamma.models.registry import ModelConfig


def test_parser_success(model_dir):
    # 'model_dir' fixture provides a real 'test.gguf'
    content = """
    MODEL test.gguf
    FLAG --mlock
    """
    image, volumes, model_path, args = ModelfileParser.parse(content)

    assert image == LLAMACPP_IMAGE
    assert volumes == DEFAULT_VOLUMES
    assert model_path == f"{LLAMA_CPP_MODEL_DIR}/test.gguf"

    # Check runtime args: -m path, then custom flags, then defaults
    assert args[0] == "-m"
    assert args[1] == model_path
    assert "--mlock" in args
    assert "-c" in args and "4096" in args
    assert "-ngl" in args and "99" in args
    assert "--host" in args and "0.0.0.0" in args
    assert "--port" in args and "8080" in args


def test_parser_missing_model_directive():
    content = "FROM llama-cpp-server:latest"
    with pytest.raises(ValueError, match="Modelfile must contain a 'MODEL' directive."):
        ModelfileParser.parse(content)


def test_parser_invalid_gguf(model_dir, tmp_path):
    # Create a file that is NOT a GGUF
    bad_file = model_dir / "not_a_gguf.txt"
    bad_file.write_text("I am just a text file")

    content = f"MODEL {bad_file.name}"
    with pytest.raises(ValueError, match="is not a valid GGUF model"):
        ModelfileParser.parse(content)


def test_parser_create_config():
    config = ModelfileParser.create_config(
        image="img",
        volumes={},
        model_path="path",
        runtime_args=[],
        details={"d": 1},
        size=100,
        digest="sha",
    )
    assert isinstance(config, ModelConfig)
    assert config.image == "img"
    assert config.capabilities == ["completion"]
    assert "created_at" in config.metadata
    assert config.details == {"d": 1}
    assert config.size == 100
    assert config.digest == "sha"


def test_parser_calculate_digest(tmp_path):
    f = tmp_path / "sample.bin"
    f.write_bytes(b"hello world")
    expected = hashlib.sha256(b"hello world").hexdigest()
    assert ModelfileParser.calculate_digest(str(f)) == expected


def test_parser_override_default_flag(model_dir):
    # A Modelfile FLAG that overrides a required default must win;
    # the built-in default value must NOT be appended.
    content = """
    MODEL test.gguf
    FLAG --port 9999
    """
    image, volumes, model_path, args = ModelfileParser.parse(content)
    assert "--port" in args
    assert "9999" in args
    assert "8080" not in args


def test_parser_flag_with_value(model_dir):
    # A FLAG with a value preserves both the flag and its value, adjacent.
    content = """
    MODEL test.gguf
    FLAG --ctx-size 8192
    """
    image, volumes, model_path, args = ModelfileParser.parse(content)
    assert "--ctx-size" in args
    assert "8192" in args
    i = args.index("--ctx-size")
    assert args[i + 1] == "8192"


def test_parser_multiple_model_directives_last_wins(model_dir):
    # The last MODEL directive takes precedence.
    content = """
    MODEL nonexistent.gguf
    MODEL test.gguf
    """
    image, volumes, model_path, args = ModelfileParser.parse(content)
    assert model_path == f"{LLAMA_CPP_MODEL_DIR}/test.gguf"


def test_parser_from_is_ignored(model_dir):
    # A single FROM directive is ignored (image is hardcoded); parse still succeeds.
    content = """
    FROM llama-cpp-server:latest
    MODEL test.gguf
    """
    image, volumes, model_path, args = ModelfileParser.parse(content)
    assert image == LLAMACPP_IMAGE
    assert model_path == f"{LLAMA_CPP_MODEL_DIR}/test.gguf"


def test_parser_multiple_from_directives_raises(model_dir):
    # Only one FROM directive is allowed.
    content = """
    FROM llama-cpp-server:latest
    FROM other-image:latest
    MODEL test.gguf
    """
    with pytest.raises(ValueError, match="only one 'FROM' directive"):
        ModelfileParser.parse(content)


def test_parser_comments_and_blank_lines_ignored(model_dir):
    # Comment lines (including indented ones) and blank lines are skipped.
    content = """
    # Jamma Modelfile
    MODEL test.gguf
       # indented comment
    FLAG --mlock

    # trailing comment
    """
    image, volumes, model_path, args = ModelfileParser.parse(content)
    assert model_path == f"{LLAMA_CPP_MODEL_DIR}/test.gguf"
    assert "--mlock" in args
