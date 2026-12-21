import os

from jamma.config import JAMMA_MODEL_DIR
from jamma.models.inspector import ModelInspector
from jamma.models.parser import ModelfileParser
from jamma.models.registry import ModelConfig, ModelRegistry


def register_model(registry: ModelRegistry, name: str, content: str) -> ModelConfig:
    """Parse a Modelfile, validate and inspect the gguf, and register the
    model in ``registry`` (persisted to that registry's storage file).

    Shared by the ``jamma`` CLI (which writes the registry file directly)
    and the ``POST /api/create`` route: one pipeline, two entry points.
    """
    image, volumes, model_path, runtime_args = ModelfileParser.parse(content)

    host_path = os.path.join(JAMMA_MODEL_DIR, model_path.split("/")[-1])
    details = ModelInspector.inspect_gguf(host_path) or {}
    size = os.path.getsize(host_path)
    digest = ModelfileParser.calculate_digest(host_path)

    config = ModelfileParser.create_config(
        image, volumes, model_path, runtime_args, details, size, digest
    )
    registry.add_model(name, config)
    return config
