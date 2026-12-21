import gguf
import numpy as np
import pytest


@pytest.fixture
def make_gguf():
    """Helper to create a minimal valid GGUF file."""

    def _make(path: str, basename="TestModel"):
        w = gguf.GGUFWriter(path, "llama")
        w.add_basename(basename)
        w.add_context_length(8192)
        w.add_embedding_length(64)
        w.add_tensor("blk.0.weight", np.zeros((4, 64), dtype=np.float16))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    return _make


@pytest.fixture
def model_dir(tmp_path, make_gguf, monkeypatch):
    """
    Creates a temporary model directory with a sample GGUF
    and patches the application's model directory setting.
    """
    m_dir = tmp_path / "models"
    m_dir.mkdir()

    # Create a default test GGUF
    gguf_path = m_dir / "test.gguf"
    make_gguf(str(gguf_path))

    # Patch the JAMMA_MODEL_DIR in both the parser and the registration
    # pipeline (the /api/create route and the CLI both go through it)
    monkeypatch.setattr("jamma.models.parser.JAMMA_MODEL_DIR", str(m_dir))
    monkeypatch.setattr("jamma.models.registration.JAMMA_MODEL_DIR", str(m_dir))

    return m_dir
