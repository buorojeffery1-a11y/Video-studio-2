import importlib.util
from pathlib import Path
import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / "research" / "p53_variable_object_contract.py"
spec = importlib.util.spec_from_file_location("p53_contract", MODULE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def test_variable_counts_pad_to_batch_max_without_ten_object_cap():
    scenes = [np.ones((3, 4)), np.full((13, 4), 2.0), np.full((19, 4), 3.0)]
    batch, mask, counts = mod.pack_object_batch(scenes)
    assert batch.shape == (3, 19, 4)
    assert counts.tolist() == [3, 13, 19]
    assert mask.sum(axis=1).tolist() == [3, 13, 19]
    assert np.all(batch[1, 13:] == 0)
    assert np.all(batch[2, :19] == 3)

def test_zero_object_scene_is_represented_by_all_false_mask():
    batch, mask, counts = mod.pack_object_batch([np.zeros((0, 2)), np.ones((2, 2))])
    assert batch.shape == (2, 2, 2)
    assert counts.tolist() == [0, 2]
    assert mask.tolist() == [[False, False], [True, True]]

def test_feature_width_must_match():
    with pytest.raises(ValueError, match="feature width"):
        mod.pack_object_batch([np.zeros((2, 3)), np.zeros((4, 5))])

def test_non_finite_object_features_rejected():
    x = np.zeros((2, 3)); x[1, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        mod.pack_object_batch([x])

def test_segmentation_ids_preserved_and_validated():
    seg = np.array([[[0, 1], [2, 13]]], dtype=np.uint8)
    assert mod.validate_segmentation_ids(seg, 13).tolist() == [0, 1, 2, 13]

def test_singleton_segmentation_channel_supported():
    seg = np.array([[[[0], [1]], [[2], [3]]]], dtype=np.uint8)
    assert mod.validate_segmentation_ids(seg, 3).tolist() == [0, 1, 2, 3]

def test_invalid_segmentation_ids_rejected_without_renumbering():
    with pytest.raises(ValueError, match="within 0..2"):
        mod.validate_segmentation_ids(np.array([[[0, 3]]]), 2)

def test_non_integer_segmentation_rejected():
    with pytest.raises(ValueError, match="integer dtype"):
        mod.validate_segmentation_ids(np.array([[[0.0, 1.0]]]), 1)
