import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ModelConfig:
    image: str
    model_path: str
    volumes: Dict[str, Dict[str, str]]
    runtime_args: List[str]
    details: Dict[str, Any]
    size: int
    digest: str
    capabilities: List[str]
    metadata: Dict[str, Any]


class RegistryCorruptionError(Exception):
    """Raised when the model registry storage file cannot be parsed."""


class ModelRegistry:
    def __init__(self, storage_path: str = "registry.json"):
        self.storage_path = storage_path
        self.models: Dict[str, ModelConfig] = self._load()

    def _load(self) -> Dict[str, ModelConfig]:
        if not os.path.exists(self.storage_path):
            return {}
        with open(self.storage_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                raise RegistryCorruptionError("Model Registry Corrupted") from e
        try:
            return {k: ModelConfig(**v) for k, v in data.get("models", {}).items()}
        except TypeError:
            return {}

    def save(self):
        # the state dir (JAMMA_HOME) may not exist yet on a fresh machine
        parent = os.path.dirname(self.storage_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.storage_path, "w") as f:
            json.dump(
                {"models": {k: asdict(v) for k, v in self.models.items()}}, f, indent=2
            )

    def reload(self) -> None:
        """Re-read the storage file.

        The file is the source of truth: entries may be added out-of-band
        (e.g. ``jamma create`` from another process), so a long-lived
        server refreshes before reading or writing.
        """
        self.models = self._load()

    def add_model(self, model_id: str, config: ModelConfig):
        self.models[model_id] = config
        self.save()

    def get_model(self, model_id: str) -> Optional[ModelConfig]:
        return self.models.get(model_id)

    def list_models(self) -> List[str]:
        return list(self.models.keys())
