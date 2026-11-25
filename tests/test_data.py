"""Tests for deterministic dataset splits and held-out test lock."""

from __future__ import annotations

import numpy as np
import pytest

from src.data import (
    NUM_CLASSES,
    PIXEL_MAX,
    PIXEL_MIN,
    SPLIT_SEED,
    get_heldout_test,
    get_split_fingerprint,
    get_split_metadata,
    get_train_val,
)


def test_split_sizes_and_coverage() -> None:
    meta = get_split_metadata()
    train_val = get_train_val()
    heldout = get_heldout_test(confirm=True)

    assert meta["total_samples"] == 1797
    assert meta["seed"] == SPLIT_SEED
    assert len(train_val.X_train) == 1078
    assert len(train_val.X_val) == 359
    assert len(heldout.X_test) == 360
    assert len(train_val.X_train) + len(train_val.X_val) + len(heldout.X_test) == 1797
    assert train_val.X_train.shape[1] == 64
    assert train_val.X_train.min() >= PIXEL_MIN
    assert train_val.X_train.max() <= PIXEL_MAX


def test_stratification_balance() -> None:
    from sklearn.datasets import load_digits

    full_y = load_digits().target
    _, full_counts = np.unique(full_y, return_counts=True)
    full_props = full_counts / len(full_y)

    train_val = get_train_val()
    heldout = get_heldout_test(confirm=True)
    for y_split in (train_val.y_train, train_val.y_val, heldout.y_test):
        classes, counts = np.unique(y_split, return_counts=True)
        assert list(classes) == list(range(NUM_CLASSES))
        split_props = counts / len(y_split)
        np.testing.assert_allclose(split_props, full_props, atol=0.005)


def test_split_determinism_and_defensive_copies() -> None:
    s1 = get_train_val()
    s2 = get_train_val()

    assert s1.split_fingerprint == s2.split_fingerprint == get_split_fingerprint()
    np.testing.assert_array_equal(s1.train_idx, s2.train_idx)
    np.testing.assert_array_equal(s1.val_idx, s2.val_idx)

    # Mutating returned array must not corrupt subsequent loads
    s1.X_train[0, 0] = -999.0
    s3 = get_train_val()
    assert s3.X_train[0, 0] >= 0.0


def test_heldout_test_locked_by_default() -> None:
    with pytest.raises(PermissionError, match="locked"):
        get_heldout_test()
    with pytest.raises(PermissionError, match="locked"):
        get_heldout_test(confirm=False)
