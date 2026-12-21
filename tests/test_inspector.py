import numpy as np

from jamma.models.inspector import ModelInspector


class FakeField:
    """Mimics gguf.GGUFField: .data is a list of part indices, .parts a dict."""

    def __init__(self, data, parts):
        self.data = list(data)
        self.parts = parts


class FakeReader:
    """Mimics gguf.GGUFReader.fields for get_gguf_field tests."""

    def __init__(self, fields=None):
        self.fields = fields or {}


# --- validate_gguf ------------------------------------------------------------


def test_validate_gguf_valid(model_dir):
    assert ModelInspector.validate_gguf(str(model_dir / "test.gguf")) is True


def test_validate_gguf_invalid_file(model_dir):
    bad = model_dir / "not_a_gguf.txt"
    bad.write_text("just text, not a gguf")
    assert ModelInspector.validate_gguf(str(bad)) is False


def test_validate_gguf_missing_file(tmp_path):
    assert ModelInspector.validate_gguf(str(tmp_path / "missing.gguf")) is False


# --- inspect_gguf -------------------------------------------------------------


def test_inspect_gguf_valid(model_dir):
    details = ModelInspector.inspect_gguf(str(model_dir / "test.gguf"))
    assert details is not None
    assert details["format"] == "gguf"
    assert details["runner"] == "ggml"


def test_inspect_gguf_missing_file(tmp_path):
    assert ModelInspector.inspect_gguf(str(tmp_path / "missing.gguf")) is None


def test_inspect_gguf_invalid_file(model_dir):
    bad = model_dir / "not_a_gguf.txt"
    bad.write_text("just text, not a gguf")
    assert ModelInspector.inspect_gguf(str(bad)) is None


# --- extract_ollama_fields ----------------------------------------------------


def test_extract_ollama_fields_values(model_dir):
    details = ModelInspector.extract_ollama_fields(str(model_dir / "test.gguf"))

    # fixture: basename "TestModel", arch "llama", one (4, 64) f16 tensor
    assert details["parent_model"] == "TestModel"
    assert details["family"] == "llama"
    assert details["families"] == ["llama"]
    assert details["parameter_size"] == "256"  # 4 * 64 elements (< 1M -> raw int)
    assert details["quantization_level"] == "F16"
    assert details["context_length"] == 8192
    assert details["embedding_length"] == 64


# --- memmap_to_int ------------------------------------------------------------


def test_memmap_to_int_single_element():
    result = ModelInspector.memmap_to_int(np.array([5]))
    assert result == 5
    assert isinstance(result, int)


def test_memmap_to_int_unexpected_sizes_unchanged():
    empty = np.array([])
    assert ModelInspector.memmap_to_int(empty) is empty

    multi = np.array([1, 2, 3])
    assert ModelInspector.memmap_to_int(multi) is multi


def test_memmap_to_int_non_ndarray_unchanged():
    assert ModelInspector.memmap_to_int(42) == 42
    assert ModelInspector.memmap_to_int(None) is None


# --- memmap_to_str ------------------------------------------------------------


def test_memmap_to_str_byte_array():
    arr = np.array([ord("h"), ord("i")], dtype=np.uint8)
    assert ModelInspector.memmap_to_str(arr) == "hi"


def test_memmap_to_str_non_ndarray_unchanged():
    assert ModelInspector.memmap_to_str("hello") == "hello"
    assert ModelInspector.memmap_to_str(7) == 7


# --- get_gguf_field -----------------------------------------------------------


def test_get_gguf_field_missing_with_default():
    reader = FakeReader()
    assert (
        ModelInspector.get_gguf_field(reader, "missing.key", default="dflt") == "dflt"
    )


def test_get_gguf_field_missing_without_default():
    reader = FakeReader()
    assert ModelInspector.get_gguf_field(reader, "missing.key") is None


def test_get_gguf_field_single_value_raw():
    reader = FakeReader({"a.b": FakeField([0], {0: "raw"})})
    assert ModelInspector.get_gguf_field(reader, "a.b") == "raw"


def test_get_gguf_field_single_value_decoded():
    reader = FakeReader({"a.b": FakeField([0], {0: "x"})})
    assert ModelInspector.get_gguf_field(reader, "a.b", decode_fn=str.upper) == "X"


def test_get_gguf_field_multi_value_list():
    reader = FakeReader({"a.b": FakeField([0, 1], {0: "a", 1: "b"})})
    assert ModelInspector.get_gguf_field(reader, "a.b") == ["a", "b"]


def test_get_gguf_field_multi_value_decoded():
    # decode_fn is applied to the whole list (documents current behavior)
    reader = FakeReader({"a.b": FakeField([0, 1], {0: "a", 1: "b"})})
    assert ModelInspector.get_gguf_field(reader, "a.b", decode_fn=len) == 2


# --- format_param_size --------------------------------------------------------


def test_format_param_size_billions():
    assert ModelInspector.format_param_size(8_000_000_000) == "8.00B"
    assert ModelInspector.format_param_size(1_500_000_000) == "1.50B"


def test_format_param_size_millions():
    assert ModelInspector.format_param_size(1_000_000) == "1.00M"
    assert ModelInspector.format_param_size(770_000_000) == "770.00M"
    assert ModelInspector.format_param_size(135_000_000) == "135.00M"


def test_format_param_size_raw_count():
    assert ModelInspector.format_param_size(999_999) == "999999"
    assert ModelInspector.format_param_size(256) == "256"
    assert ModelInspector.format_param_size(0) == "0"
