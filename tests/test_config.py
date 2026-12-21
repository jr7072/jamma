"""Tests for the state-dir and API-address configuration.

The config values are read from the environment at import time (with
``load_dotenv`` picking up ``.env``), so the env-var tests reload the
module with the env they need and restore the original state afterwards.
"""

import importlib
import os

from jamma import config as jamma_config


def _reload_config():
    importlib.reload(jamma_config)
    return jamma_config


def test_state_paths_derive_from_jamma_home():
    cfg = _reload_config()
    assert cfg.JAMMA_REGISTRY_PATH == os.path.join(cfg.JAMMA_HOME, "registry.json")
    assert cfg.JAMMA_MODEL_DIR == os.path.join(cfg.JAMMA_HOME, "models")


def test_container_model_dir_is_fixed():
    cfg = _reload_config()
    assert cfg.LLAMA_CPP_MODEL_DIR == "/models"
    assert cfg.DEFAULT_VOLUMES == {
        cfg.JAMMA_MODEL_DIR: {"bind": "/models", "mode": "ro"}
    }


def test_jamma_home_honours_env(tmp_path):
    state = str(tmp_path / "state")
    original = os.environ.get("JAMMA_HOME")
    os.environ["JAMMA_HOME"] = state
    try:
        cfg = _reload_config()
        assert cfg.JAMMA_HOME == state
        assert cfg.JAMMA_REGISTRY_PATH == os.path.join(state, "registry.json")
        assert cfg.JAMMA_MODEL_DIR == os.path.join(state, "models")
    finally:
        if original is None:
            del os.environ["JAMMA_HOME"]
        else:
            os.environ["JAMMA_HOME"] = original
        _reload_config()
