from pathlib import Path


def test_py_typed_marker_is_packaged():
    root = Path(__file__).resolve().parents[1]
    assert (root / "src" / "heocr" / "py.typed").is_file()
    assert '"py.typed"' in (root / "pyproject.toml").read_text()




