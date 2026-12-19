import os
import json
import pytest
from jamma.models.registry import ModelRegistry, ModelConfig


def test_registry_persistence(tmp_path):
    storage = tmp_path / "registry.json"
    reg = ModelRegistry(storage_path=str(storage))

    config = ModelConfig(
        image="test-img", model_path="/m", volumes={}, runtime_args=[], metadata={}
    )
    reg.add_model("test-model", config)

    # Reload from disk
    reg2 = ModelRegistry(storage_path=str(storage))
    assert reg2.get_model("test-model") == config


def test_registry_list(tmp_path):
    storage = tmp_path / "registry.json"
    reg = ModelRegistry(storage_path=str(storage))

    config = ModelConfig(
        image="i", model_path="p", volumes={}, runtime_args=[], metadata={}
    )
    reg.add_model("m1", config)
    reg.add_model("m2", config)

    assert set(reg.list_models()) == {"m1", "m2"}
