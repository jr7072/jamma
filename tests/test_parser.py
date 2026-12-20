import pytest
from jamma.models.parser import ModelfileParser
from jamma.models.registry import ModelConfig
from jamma.config import LLAMACPP_IMAGE, DEFAULT_VOLUMES, LLAMA_CPP_MODEL_DIR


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
