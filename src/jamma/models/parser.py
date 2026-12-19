import datetime
import os
import hashlib
from typing import List, Dict, Tuple, Optional
from .registry import ModelConfig
from .inspector import ModelInspector
from jamma.config import (
    LLAMACPP_IMAGE,
    DEFAULT_VOLUMES,
    LLAMA_CPP_MODEL_DIR,
    JAMMA_MODEL_DIR,
)


class ModelfileParser:
    # Required flags and their recommended defaults
    REQUIRED_DEFAULTS = {
        "-c": "4096",
        "-ngl": "99",
        "--host": "0.0.0.0",
        "--port": "8080",
    }

    @staticmethod
    def calculate_digest(path: str) -> str:
        """Calculates SHA256 digest of a file in chunks."""
        sha256_hash = hashlib.sha256()
        with open(path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    @staticmethod
    def parse(content: str) -> Tuple[str, Dict[str, Dict[str, str]], str, List[str]]:
        # Use hardcoded defaults
        image = LLAMACPP_IMAGE
        volumes = DEFAULT_VOLUMES

        model_filename = ""
        runtime_args = []

        lines = content.splitlines()
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            if line.startswith("MODEL "):
                model_filename = line[6:].strip()
            elif line.startswith("FLAG "):
                flag_content = line[5:].strip()
                parts = flag_content.split(maxsplit=1)
                runtime_args.extend(parts)

        if not model_filename:
            raise ValueError("Modelfile must contain a 'MODEL' directive.")

        container_model_path = f"{LLAMA_CPP_MODEL_DIR}/{model_filename}"

        # Since I used JAMMA_MODEL_DIR in config, let's be explicit.
        # Re-checking imports... yes, JAMMA_MODEL_DIR is imported.
        host_model_path = f"{JAMMA_MODEL_DIR}/{model_filename}"

        if not ModelInspector.validate_gguf(host_model_path):
            raise ValueError(f"The file {host_model_path} is not a valid GGUF model.")

        for flag, default_val in ModelfileParser.REQUIRED_DEFAULTS.items():
            if flag not in runtime_args:
                runtime_args.append(flag)
                runtime_args.append(default_val)

        runtime_args.insert(0, "-m")
        runtime_args.insert(1, container_model_path)

        return image, volumes, container_model_path, runtime_args

    @staticmethod
    def create_config(
        image: str,
        volumes: Dict,
        model_path: str,
        runtime_args: List[str],
        details: Dict,
        size: int,
        digest: str,
    ) -> ModelConfig:
        return ModelConfig(
            image=image,
            model_path=model_path,
            volumes=volumes,
            runtime_args=runtime_args,
            details=details,
            size=size,
            digest=digest,
            capabilities=["completion"],  # Default for MVP
            metadata={"created_at": datetime.datetime.utcnow().isoformat()},
        )
