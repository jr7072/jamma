import pytest

from jamma.entrypoint import cli
from jamma.entrypoint.cli import create_model
from jamma.models.registry import ModelRegistry


@pytest.fixture
def registry_path(tmp_path, monkeypatch):
    # The CLI writes the registry file directly; point it at a fresh one
    path = tmp_path / "registry.json"
    monkeypatch.setattr(cli, "JAMMA_REGISTRY_PATH", str(path))
    return path


def test_cli_create_success(model_dir, registry_path, capsys):
    modelfile = model_dir / "my.modelfile"
    content = "MODEL test.gguf\nFLAG --mlock"
    modelfile.write_text(content)

    create_model(str(modelfile), "my-model:v1")

    out, _ = capsys.readouterr()
    assert "Successfully created model: my-model:v1" in out

    # the entry landed in the registry file, with the real gguf metadata
    reg = ModelRegistry(str(registry_path))
    config = reg.get_model("my-model:v1")
    assert config is not None
    assert config.model_path == "/models/test.gguf"
    assert config.digest
    assert "--mlock" in config.runtime_args


def test_cli_create_default_name(model_dir, registry_path, capsys):
    # Case 1: filename as name
    modelfile_1 = model_dir / "llama3.modelfile"
    modelfile_1.write_text("MODEL test.gguf")

    # Case 2: Modelfile as default
    modelfile_2 = model_dir / "Modelfile"
    modelfile_2.write_text("MODEL test.gguf")

    create_model(str(modelfile_1), None)
    create_model(str(modelfile_2), None)

    reg = ModelRegistry(str(registry_path))
    assert set(reg.list_models()) == {"llama3", "default"}


def test_cli_create_invalid_gguf(model_dir, registry_path, capsys):
    (model_dir / "not_a_gguf.txt").write_text("I am just a text file")
    modelfile = model_dir / "err.modelfile"
    modelfile.write_text("MODEL not_a_gguf.txt")

    with pytest.raises(SystemExit) as e:
        create_model(str(modelfile), "test:v1")
    assert e.value.code == 1

    out, _ = capsys.readouterr()
    assert "Error creating model:" in out
    assert "not a valid GGUF model" in out
    # nothing was registered
    assert ModelRegistry(str(registry_path)).models == {}


def test_cli_create_file_not_found(capsys):
    with pytest.raises(SystemExit) as e:
        create_model("nonexistent.modelfile", "test:v1")
    assert e.value.code == 1

    out, _ = capsys.readouterr()
    assert "Error: File nonexistent.modelfile not found." in out


def test_cli_main_wiring(mocker, capsys):
    # Mock create_model to avoid network/file deps
    mock_create = mocker.patch("jamma.entrypoint.cli.create_model")

    # Case 1: valid create command
    mocker.patch(
        "sys.argv", ["jamma", "create", "path/to/modelfile", "--name", "my-model"]
    )
    cli.main()
    mock_create.assert_called_once_with("path/to/modelfile", "my-model")

    mock_create.reset_mock()

    # Case 2: create without name
    mocker.patch("sys.argv", ["jamma", "create", "path/to/modelfile"])
    cli.main()
    mock_create.assert_called_once_with("path/to/modelfile", None)

    mock_create.reset_mock()

    # Case 3: no command (should print help)
    mocker.patch("sys.argv", ["jamma"])
    cli.main()
    mock_create.assert_not_called()
    out, _ = capsys.readouterr()
    assert "Jamma CLI" in out
