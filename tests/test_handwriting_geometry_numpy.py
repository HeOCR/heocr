"""The NumPy-only geometry helpers reproduce the SciPy calls they replaced."""
import numpy as np
import pytest

from heocr import handwriting_geometry as g

ndimage = pytest.importorskip("scipy.ndimage")


@pytest.fixture(scope="module")
def ink():
    rng = np.random.default_rng(1)
    ink = ndimage.gaussian_filter(rng.random((300, 340)), 2) > 0.52
    ink[:, 100] = True
    return ink


def test_gaussian_blur_matches_scipy():
    a = np.random.default_rng(2).random((200, 230)).astype(np.float32) * 255
    assert np.abs(g._gaussian_blur(a, 9) - ndimage.gaussian_filter(a, 9)).max() < 1e-3


def test_label8_matches_scipy(ink):
    labels, count = g._label8(ink)
    expected, expected_count = ndimage.label(ink, structure=np.ones((3, 3)))
    assert count == expected_count and (labels == expected).all()


def test_edt_matches_scipy(ink):
    assert np.abs(g._edt(ink) - ndimage.distance_transform_edt(ink)).max() < 1e-9


def test_boxes_match_scipy(ink):
    labels, count = g._label8(ink)
    boxes = g._find_boxes(labels, count)
    for box, found in zip(boxes, ndimage.find_objects(labels)):
        assert tuple(box) == (found[0].start, found[0].stop, found[1].start, found[1].stop)


def test_empty_page_has_no_score():
    from PIL import Image

    assert g.handwriting_score(Image.new("L", (800, 1000), 255)) is None


def test_geometry_module_needs_no_scipy():
    import ast
    import inspect

    assert "scipy" not in {n.module.split(".")[0] for n in ast.walk(ast.parse(inspect.getsource(g)))
                           if isinstance(n, ast.ImportFrom) and n.module}
