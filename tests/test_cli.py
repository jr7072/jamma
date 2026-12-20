import pytest
import requests
import requests_mock
from jamma.entrypoint import cli
from jamma.entrypoint.cli import create_model


def test_cli_create_success(mocker, tmp_path, capsys):
    # Setup real file
    modelfile = tmp_path / "my.modelfile"
    content = "MODEL test.gguf\nFLAG --mlock"
    modelfile.write_text(content)

    # Mock API
    with requests_mock.Mocker() as m:
        m.post(
            f"{cli.API_URL}/api/create",
            json={"status": "success", "model": "my-model:v1"},
            status_code=200,
        )

        create_model(str(modelfile), "my-model:v1")

        # Assert payload
        assert m.request_history[0].json() == {
            "name": "my-model:v1",
            "content": content,
        }

        # Assert output
        out, _ = capsys.readouterr()
        assert "Successfully created model: my-model:v1" in out


def test_cli_create_default_name(mocker, tmp_path, capsys):
    # Case 1: filename as name
    modelfile_1 = tmp_path / "llama3.modelfile"
    modelfile_1.write_text("MODEL test.gguf")

    # Case 2: Modelfile as default
    modelfile_2 = tmp_path / "Modelfile"
    modelfile_2.write_text("MODEL test.gguf")

    with requests_mock.Mocker() as m:
        m.post(f"{cli.API_URL}/api/create", json={"status": "success"}, status_code=200)

        # Test case 1
        create_model(str(modelfile_1), None)
        assert m.request_history[-1].json()["name"] == "llama3"

        # Test case 2
        create_model(str(modelfile_2), None)
        assert m.request_history[-1].json()["name"] == "default"


def test_cli_create_api_error(mocker, tmp_path, capsys):
    modelfile = tmp_path / "err.modelfile"
    modelfile.write_text("MODEL test.gguf")

    with requests_mock.Mocker() as m:
        m.post(
            f"{cli.API_URL}/api/create",
            json={"detail": "Invalid Modelfile syntax"},
            status_code=400,
        )

        with pytest.raises(SystemExit) as e:
            create_model(str(modelfile), "test:v1")
        assert e.value.code == 1

        out, _ = capsys.readouterr()
        assert "Error creating model: Invalid Modelfile syntax" in out


def test_cli_create_file_not_found(capsys):
    with pytest.raises(SystemExit) as e:
        create_model("nonexistent.modelfile", "test:v1")
    assert e.value.code == 1

    out, _ = capsys.readouterr()
    assert "Error: File nonexistent.modelfile not found." in out


def test_cli_create_connection_error(mocker, tmp_path, capsys):
    modelfile = tmp_path / "conn.modelfile"
    modelfile.write_text("MODEL test.gguf")

    with requests_mock.Mocker() as m:
        m.post(f"{cli.API_URL}/api/create", exc=requests.exceptions.ConnectionError)

        with pytest.raises(SystemExit) as e:
            create_model(str(modelfile), "test:v1")
        assert e.value.code == 1

        out, _ = capsys.readouterr()
        assert "Error: Could not connect to Jamma API" in out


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
