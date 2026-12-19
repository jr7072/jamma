import pytest
import requests
import requests_mock
from jamma.entrypoint.cli import create_model


def test_cli_create_success(mocker):
    # Mock the file read
    mocker.patch(
        "builtins.open",
        mocker.mock_open(read_data="FROM test-image\nMODEL /m\nVOLUME /h:/m"),
    )

    # Mock the API response
    with requests_mock.Mocker() as m:
        m.post(
            "http://localhost:8000/api/create",
            json={"status": "success", "model": "test:v1"},
            status_code=200,
        )

        # We can't easily test print, but we can check if it doesn't exit with 1
        create_model("dummy.modelfile", "test:v1")


def test_cli_create_api_error(mocker):
    mocker.patch("builtins.open", mocker.mock_open(read_data="invalid"))

    with requests_mock.Mocker() as m:
        m.post(
            "http://localhost:8000/api/create",
            json={"detail": "Invalid Modelfile"},
            status_code=400,
        )

        with pytest.raises(SystemExit) as e:
            create_model("dummy.modelfile", "test:v1")
        assert e.value.code == 1
