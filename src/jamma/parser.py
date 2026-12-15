import datetime
from typing import List, Dict, Tuple, Optional
from .registry import ModelConfig


class ModelfileParser:
    PARAMETER_MAP = {
        "ctx_size": "-c",
        "n_gpu_layers": "-ngl",
    }

    @staticmethod
    def parse(content: str) -> Tuple[str, Dict[str, Dict[str, str]], str, List[str]]:
        image = ""
        volumes = {}
        model_path = ""
        runtime_args = []

        lines = content.splitlines()
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            if line.startswith("FROM "):
                image = line[5:].strip()
            elif line.startswith("VOLUME "):
                parts = line[7:].strip().split(":", 1)
                if len(parts) == 2:
                    host_path, container_path = parts
                    volumes[host_path] = {"bind": container_path, "mode": "ro"}
            elif line.startswith("MODEL "):
                model_path = line[6:].strip()
            elif line.startswith("PARAMETER "):
                parts = line[10:].strip().split(maxsplit=1)
                if len(parts) == 2:
                    key, value = parts
                    flag = ModelfileParser.PARAMETER_MAP.get(key)
                    if flag:
                        runtime_args.extend([flag, value])
            elif line.startswith("FLAG "):
                flag = line[5:].strip()
                runtime_args.append(flag)

        # Validation: Ensure model_path is within one of the volumes
        if model_path:
            valid = False
            for v_info in volumes.values():
                if model_path.startswith(v_info["bind"]):
                    valid = True
                    break
            if not valid:
                raise ValueError(
                    f"Model path '{model_path}' must reside within one of the defined volumes."
                )

        # Add -m flag for the model path
        if model_path:
            runtime_args.insert(0, "-m")
            runtime_args.insert(1, model_path)

        return image, volumes, model_path, runtime_args

    @staticmethod
    def create_config(
        image: str, volumes: Dict, model_path: str, runtime_args: List[str]
    ) -> ModelConfig:
        return ModelConfig(
            image=image,
            model_path=model_path,
            volumes=volumes,
            runtime_args=runtime_args,
            metadata={"created_at": datetime.datetime.utcnow().isoformat()},
        )
