import pytest
from jamma.models.parser import ModelfileParser


def test_parser_success():
    content = """
    FROM llama-cpp-server:latest
    VOLUME /tmp/models:/models
    MODEL /models/llama3.gguf
    PARAMETER ctx_size 4096
    PARAMETER n_gpu_layers 32
    FLAG --mlock
    """
    image, volumes, model_path, args = ModelfileParser.parse(content)
    assert image == "llama-cpp-server:latest"
    assert volumes == {"/tmp/models": {"bind": "/models", "mode": "ro"}}
    assert model_path == "/models/llama3.gguf"
    assert "-c" in args and "4096" in args
    assert "-ngl" in args and "32" in args
    assert "--mlock" in args
    assert args[0] == "-m"
    assert args[1] == "/models/llama3.gguf"


def test_parser_invalid_path():
    content = """
    FROM llama-cpp-server:latest
    VOLUME /tmp/models:/models
    MODEL /wrong/path/llama3.gguf
    """
    with pytest.raises(
        ValueError, match="must reside within one of the defined volumes"
    ):
        ModelfileParser.parse(content)


def test_parser_ignores_noise():
    content = """
    # This is a comment
    FROM llama-cpp-server:latest

    MODEL /models/test.gguf
    VOLUME /tmp:/models
    """
    image, _, _, _ = ModelfileParser.parse(content)
    assert image == "llama-cpp-server:latest"
