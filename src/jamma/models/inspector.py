import os
from collections import Counter
from typing import Any, Dict, Optional

import numpy as np
from gguf import GGUFReader


class ModelInspector:
    @staticmethod
    def memmap_to_int(value):
        """decode a singular memmap value to int"""
        if isinstance(value, np.ndarray) and len(value) == 1:
            return value.item()
        return value

    @staticmethod
    def memmap_to_str(value):
        """Decode a reader value that may be a raw byte ndarray into a Python str."""
        if isinstance(value, np.ndarray):
            return value.astype(np.uint8).tobytes().decode("utf-8")
        return value

    @staticmethod
    def get_gguf_field(reader, key, default=None, decode_fn=None):
        """Scalar or array value from reader.fields (index-based access)."""
        f = reader.fields.get(key)
        if f is None:
            return default
        if len(f.data) == 1:
            value = f.parts[f.data[0]]
        else:
            value = [f.parts[i] for i in f.data]

        if decode_fn:
            return decode_fn(value)

        return value

    @staticmethod
    def format_param_size(total_params: int) -> str:
        """Format a parameter count the way Ollama does: "%.2fB" / "%.2fM"."""
        if total_params >= 1_000_000_000:
            return f"{total_params / 1e9:.2f}B"
        if total_params >= 1_000_000:
            return f"{total_params / 1e6:.2f}M"
        return str(total_params)

    @staticmethod
    def extract_ollama_fields(gguf_file_path):
        """Extract the GGUF-derived fields that Ollama exposes via /api/tags."""
        reader = GGUFReader(gguf_file_path)

        # --- identity -----------------------------------------------------------
        parent_model = ModelInspector.get_gguf_field(
            reader,
            "general.basename",
            default="Unknown",
            decode_fn=ModelInspector.memmap_to_str,
        )
        family = ModelInspector.get_gguf_field(
            reader,
            "general.architecture",
            "Uknown",
            decode_fn=ModelInspector.memmap_to_str,
        )

        # --- parameter size (Ollama: sum of tensor elements, "%.2fB"/"%.2fM") ---
        total_params = sum(t.n_elements for t in reader.tensors)
        param_size = ModelInspector.format_param_size(total_params)

        # --- quantization level (Ollama: dominant tensor type) ------------------
        type_counts = Counter(t.tensor_type.name for t in reader.tensors)
        quant_level = type_counts.most_common(1)[0][0]  # e.g. "Q4_K_M"

        # --- optional extras you'll likely want ---------------------------------
        arch = family or "unknown"
        details = {
            "parent_model": parent_model,
            "format": "gguf",
            "family": family,
            "families": [family] if family else [],
            "parameter_size": param_size,
            "quantization_level": quant_level,
            # model-specific (prefix varies with architecture):
            "context_length": ModelInspector.get_gguf_field(
                reader,
                f"{arch}.context_length",
                decode_fn=ModelInspector.memmap_to_int,
            ),
            "embedding_length": ModelInspector.get_gguf_field(
                reader,
                f"{arch}.embedding_length",
                decode_fn=ModelInspector.memmap_to_int,
            ),
            "runner": "ggml",
        }

        return details

    @staticmethod
    def inspect_gguf(path: str) -> Optional[Dict[str, Any]]:
        """
        Inspects a GGUF file and extracts metadata.
        Returns None if the file is not a valid GGUF.
        """
        if not os.path.exists(path):
            return None

        try:
            return ModelInspector.extract_ollama_fields(path)

        except Exception as e:
            print(e)

    @staticmethod
    def validate_gguf(path: str) -> bool:
        """Checks if the file is a valid GGUF file."""
        return ModelInspector.inspect_gguf(path) is not None
