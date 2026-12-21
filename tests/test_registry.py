import json

import pytest

from jamma.models.registry import ModelConfig, ModelRegistry, RegistryCorruptionError


def test_registry_persistence(tmp_path):
    storage = tmp_path / "registry.json"
    reg = ModelRegistry(storage_path=str(storage))

    config = ModelConfig(
        image="test-img",
        model_path="/m",
        volumes={},
        runtime_args=[],
        details={"param": "val"},
        size=1024,
        digest="sha256:123",
        capabilities=["completion"],
        metadata={},
    )
    reg.add_model("test-model", config)

    # Reload from disk
    reg2 = ModelRegistry(storage_path=str(storage))
    assert reg2.get_model("test-model") == config


def test_registry_list(tmp_path):
    storage = tmp_path / "registry.json"
    reg = ModelRegistry(storage_path=str(storage))

    config = ModelConfig(
        image="i",
        model_path="p",
        volumes={},
        runtime_args=[],
        details={},
        size=0,
        digest="d",
        capabilities=[],
        metadata={},
    )
    reg.add_model("m1", config)
    reg.add_model("m2", config)

    assert set(reg.list_models()) == {"m1", "m2"}


def test_registry_save_creates_missing_parent_dir(tmp_path):
    # A fresh machine has no state dir yet; the first save must create it
    storage = tmp_path / "state" / "nested" / "registry.json"
    reg = ModelRegistry(storage_path=str(storage))

    config = ModelConfig(
        image="i",
        model_path="p",
        volumes={},
        runtime_args=[],
        details={},
        size=0,
        digest="d",
        capabilities=[],
        metadata={},
    )
    reg.add_model("m1", config)

    assert storage.exists()
    assert ModelRegistry(storage_path=str(storage)).get_model("m1") == config


def test_registry_reload_picks_up_out_of_band_writes(tmp_path):
    # A long-lived server sees entries added by another process (e.g. the
    # CLI) only after it refreshes from disk
    storage = tmp_path / "registry.json"
    config = ModelConfig(
        image="i",
        model_path="p",
        volumes={},
        runtime_args=[],
        details={},
        size=0,
        digest="d",
        capabilities=[],
        metadata={},
    )

    reader = ModelRegistry(storage_path=str(storage))
    writer = ModelRegistry(storage_path=str(storage))
    writer.add_model("m1", config)

    assert reader.get_model("m1") is None
    reader.reload()
    assert reader.get_model("m1") == config


def test_registry_load_corrupt_json_raises(tmp_path):
    storage = tmp_path / "registry.json"
    storage.write_text("this is not valid json {{{")

    with pytest.raises(RegistryCorruptionError, match="Model Registry Corrupted"):
        ModelRegistry(storage_path=str(storage))


def test_registry_load_invalid_model_config_falls_back(tmp_path):
    # Valid JSON but a malformed ModelConfig shape -> fall back to an empty registry
    storage = tmp_path / "registry.json"
    storage.write_text(json.dumps({"models": {"bad": {"not": "a real config"}}}))

    reg = ModelRegistry(storage_path=str(storage))

    assert reg.models == {}
    assert reg.list_models() == []
    assert reg.get_model("bad") is None
