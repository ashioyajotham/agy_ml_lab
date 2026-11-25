"""Deterministic image perturbations and train-only data augmentation for 8x8 digits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import ndimage

from src.data import IMAGE_SHAPE, PIXEL_MAX, PIXEL_MIN

DEFAULT_ROBUSTNESS_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "robustness.yaml"


def _to_images(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != IMAGE_SHAPE[0] * IMAGE_SHAPE[1]:
        raise ValueError(f"Expected array of shape (N, 64), got {arr.shape}")
    return arr.reshape(-1, IMAGE_SHAPE[0], IMAGE_SHAPE[1])


def _to_flat(images: np.ndarray) -> np.ndarray:
    clipped = np.clip(images, PIXEL_MIN, PIXEL_MAX)
    return clipped.reshape(len(images), -1).astype(np.float64)


def apply_gaussian_noise(X: np.ndarray, *, sigma: float, seed: int = 42) -> np.ndarray:
    """Add deterministic zero-mean Gaussian noise clipped to valid [0, 16] pixel range."""
    rng = np.random.default_rng(seed)
    noisy = np.asarray(X, dtype=np.float64) + rng.normal(loc=0.0, scale=float(sigma), size=X.shape)
    return np.clip(noisy, PIXEL_MIN, PIXEL_MAX)


def apply_rotation(X: np.ndarray, *, max_angle_deg: float, seed: int = 42) -> np.ndarray:
    """Deterministically rotate each 8x8 digit image by an angle in [-max_angle_deg, +max_angle_deg]."""
    rng = np.random.default_rng(seed)
    images = _to_images(X)
    angles = rng.uniform(-float(max_angle_deg), float(max_angle_deg), size=len(images))
    rotated = np.empty_like(images)
    for idx, (img, angle) in enumerate(zip(images, angles, strict=True)):
        rotated[idx] = ndimage.rotate(
            img,
            angle=float(angle),
            reshape=False,
            order=1,
            mode="constant",
            cval=0.0,
        )
    return _to_flat(rotated)


def apply_occlusion(X: np.ndarray, *, patch_size: int = 2, seed: int = 42) -> np.ndarray:
    """Zero out a deterministic random `patch_size x patch_size` square inside the central digit region."""
    if patch_size < 1 or patch_size > 6:
        raise ValueError(f"patch_size must be between 1 and 6 for 8x8 images, got {patch_size}")
    rng = np.random.default_rng(seed)
    images = _to_images(X).copy()
    # Confine patches to central rows/cols [1..6] so occlusions overlap digit strokes
    low = 1
    high = max(low + 1, IMAGE_SHAPE[0] - patch_size)
    rows = rng.integers(low, high, size=len(images))
    cols = rng.integers(low, high, size=len(images))
    for idx, (r, c) in enumerate(zip(rows, cols, strict=True)):
        images[idx, r : r + patch_size, c : c + patch_size] = 0.0
    return _to_flat(images)


def apply_intensity_shift(
    X: np.ndarray,
    *,
    contrast: float = 0.8,
    brightness: float = 1.0,
) -> np.ndarray:
    """Apply contrast scaling and brightness offset simulating sensor/exposure distribution shift."""
    shifted = np.asarray(X, dtype=np.float64) * float(contrast) + float(brightness)
    return np.clip(shifted, PIXEL_MIN, PIXEL_MAX)


def apply_translation(X: np.ndarray, *, max_shift_px: float = 0.75, seed: int = 42) -> np.ndarray:
    """Apply small subpixel 2D translations to each 8x8 digit image."""
    rng = np.random.default_rng(seed)
    images = _to_images(X)
    dy = rng.uniform(-float(max_shift_px), float(max_shift_px), size=len(images))
    dx = rng.uniform(-float(max_shift_px), float(max_shift_px), size=len(images))
    shifted = np.empty_like(images)
    for idx, (img, sy, sx) in enumerate(zip(images, dy, dx, strict=True)):
        shifted[idx] = ndimage.shift(
            img,
            shift=(float(sy), float(sx)),
            order=1,
            mode="constant",
            cval=0.0,
        )
    return _to_flat(shifted)


def apply_combined_shift(
    X: np.ndarray,
    *,
    sigma: float = 1.5,
    max_angle_deg: float = 18.0,
    patch_size: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """Apply a realistic compound distribution shift: rotation -> occlusion -> Gaussian noise."""
    out = apply_rotation(X, max_angle_deg=max_angle_deg, seed=seed)
    out = apply_occlusion(out, patch_size=patch_size, seed=seed + 101)
    out = apply_gaussian_noise(out, sigma=sigma, seed=seed + 202)
    return out


def apply_condition(
    X: np.ndarray,
    condition_spec: dict[str, Any],
    *,
    seed: int = 42,
) -> np.ndarray:
    """Apply a single perturbation condition defined in `configs/robustness.yaml`."""
    kind = condition_spec.get("type", "clean")
    params = dict(condition_spec.get("params") or {})
    if kind == "clean":
        return np.asarray(X, dtype=np.float64).copy()
    if kind == "gaussian_noise":
        return apply_gaussian_noise(X, sigma=float(params["sigma"]), seed=seed)
    if kind == "rotation":
        return apply_rotation(X, max_angle_deg=float(params["max_angle_deg"]), seed=seed)
    if kind == "occlusion":
        return apply_occlusion(X, patch_size=int(params["patch_size"]), seed=seed)
    if kind == "intensity_shift":
        return apply_intensity_shift(
            X,
            contrast=float(params.get("contrast", 1.0)),
            brightness=float(params.get("brightness", 0.0)),
        )
    if kind == "combined_shift":
        return apply_combined_shift(
            X,
            sigma=float(params.get("sigma", 1.5)),
            max_angle_deg=float(params.get("max_angle_deg", 18.0)),
            patch_size=int(params.get("patch_size", 2)),
            seed=seed,
        )
    raise ValueError(f"Unsupported perturbation type: {kind!r}")


def load_robustness_suite(config_path: Path = DEFAULT_ROBUSTNESS_CONFIG) -> dict[str, Any]:
    """Load perturbation suite definitions from YAML."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return dict(data)


def augment_training_set(
    X_train: np.ndarray,
    y_train: np.ndarray,
    aug_config: dict[str, Any],
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically augment training samples only (never called on val/test).

    Generates class-balanced perturbed copies of `X_train` combining mild rotation,
    subpixel shift, Gaussian noise, optional contrast jitter, and optional occlusion.
    """
    if not aug_config or not aug_config.get("enabled", False):
        return np.asarray(X_train, dtype=np.float64).copy(), np.asarray(y_train, dtype=np.int64).copy()

    copies = int(aug_config.get("copies", 2))
    noise_sigma = float(aug_config.get("noise_sigma", 1.2))
    max_angle_deg = float(aug_config.get("max_angle_deg", 15.0))
    max_shift_px = float(aug_config.get("max_shift_px", 0.5))
    occlusion_prob = float(aug_config.get("occlusion_prob", 0.25))
    occlusion_patch = int(aug_config.get("occlusion_patch_size", 2))
    contrast_range = aug_config.get("contrast_range", [0.85, 1.15])
    brightness_range = aug_config.get("brightness_range", [-0.5, 1.5])

    rng = np.random.default_rng(seed)
    X_parts = [np.asarray(X_train, dtype=np.float64).copy()]
    y_parts = [np.asarray(y_train, dtype=np.int64).copy()]

    for copy_idx in range(copies):
        copy_seed = seed + (copy_idx + 1) * 1009
        X_aug = np.asarray(X_train, dtype=np.float64).copy()
        if max_angle_deg > 0:
            X_aug = apply_rotation(X_aug, max_angle_deg=max_angle_deg, seed=copy_seed)
        if max_shift_px > 0:
            X_aug = apply_translation(X_aug, max_shift_px=max_shift_px, seed=copy_seed + 17)
        if occlusion_prob > 0:
            mask = rng.random(len(X_aug)) < occlusion_prob
            if np.any(mask):
                X_aug[mask] = apply_occlusion(
                    X_aug[mask],
                    patch_size=occlusion_patch,
                    seed=copy_seed + 31,
                )
        if contrast_range and brightness_range:
            c_vals = rng.uniform(float(contrast_range[0]), float(contrast_range[1]), size=(len(X_aug), 1))
            b_vals = rng.uniform(float(brightness_range[0]), float(brightness_range[1]), size=(len(X_aug), 1))
            X_aug = np.clip(X_aug * c_vals + b_vals, PIXEL_MIN, PIXEL_MAX)
        if noise_sigma > 0:
            X_aug = apply_gaussian_noise(X_aug, sigma=noise_sigma, seed=copy_seed + 53)

        X_parts.append(X_aug)
        y_parts.append(np.asarray(y_train, dtype=np.int64).copy())

    X_combined = np.vstack(X_parts)
    y_combined = np.concatenate(y_parts)

    perm = rng.permutation(len(y_combined))
    return X_combined[perm], y_combined[perm]
