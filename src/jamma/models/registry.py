import json
import os
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict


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


class ModelRegistry:
    def __init__(self, storage_path: str = "registry.json"):
        self.storage_path = storage_path
        self.models: Dict[str, ModelConfig] = self._load()

    def _load(self) -> Dict[str, ModelConfig]:
        if not os.path.exists(self.storage_path):
            return {}
        try:
            with open(self.storage_path, "r") as f:
                data = json.load(f)
                return {k: ModelConfig(**v) for k, v in data.get("models", {}).items()}
        except (json.JSONDecodeError, TypeError):
            return {}

    def save(self):
        with open(self.storage_path, "w") as f:
            json.dump(
                {"models": {k: asdict(v) for k, v in self.models.items()}}, f, indent=2
            )

    def add_model(self, model_id: str, config: ModelConfig):
        self.models[model_id] = config
        self.save()

    def get_model(self, model_id: str) -> Optional[ModelConfig]:
        return self.models.get(model_id)

    def list_models(self) -> List[str]:
        return list(self.models.keys())
