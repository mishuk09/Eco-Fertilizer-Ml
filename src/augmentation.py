"""Augmentation of the complete real development set before validation splitting."""

from __future__ import annotations

import hashlib
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .config import FEATURES, TARGET, RunConfig

MIDPOINT = "within-stratum-midpoint-interpolation"
RANDOM_INTERPOLATION = "constrained-random-interpolation"
EMPIRICAL_NOISE = "empirically-calibrated-noise"
SMOGN = "smogn-sensitivity"
GAN = "gan-exploratory"
CTGAN = "ctgan-exploratory"
SUPPORTED_METHODS = {
    MIDPOINT,
    RANDOM_INTERPOLATION,
    EMPIRICAL_NOISE,
    SMOGN,
    GAN,
    CTGAN,
}

_GENERATION_CACHE: dict[tuple[Any, ...], pd.DataFrame] = {}
_DISK_CACHE_ROOT = Path(tempfile.gettempdir()) / "ammonia_post_split_generator_cache_v1"


def validate_augmentation_configuration(config: RunConfig) -> dict[str, Any]:
    if config.augmentation_enabled:
        if config.augmentation_method not in SUPPORTED_METHODS:
            raise ValueError("Unsupported augmentation method")
        if config.augmentation_method == EMPIRICAL_NOISE and not (config.replicate_structure_confirmed and config.measurement_variability_confirmed):
            raise ValueError("Empirical noise requires --confirm-replicates and --confirm-measurement-variability")
        if config.augmentation_method == SMOGN and not config.smogn_rare_response_objective_confirmed:
            raise ValueError("SMOGN sensitivity requires --confirm-smogn-rare-response-objective")
        if config.augmentation_method in {GAN, CTGAN} and not config.generative_model_sensitivity_confirmed:
            raise ValueError("GAN/CTGAN require --confirm-generative-model-sensitivity")
        return {"enabled": True, "method": config.augmentation_method, "synthetic_rows_generated": None, "training_data_origin": "Post-augmentation mixture of original and synthetic rows", "validation_data_origin": "Post-augmentation mixture; may include synthetic rows", "test_data_origin": "Original real only", "status": "Post-augmentation-split methodological sensitivity branch"}
    if config.augmentation_method not in {None, "", "none"}:
        raise ValueError("Augmentation method selected while augmentation is disabled")
    return {"enabled": False, "method": None, "synthetic_rows_generated": 0, "training_data_origin": "Original real only", "validation_data_origin": "Original real only", "test_data_origin": "Original real only", "status": "Post-split real-only reference branch"}


def _training_frame(X: pd.DataFrame, y: pd.Series | np.ndarray) -> pd.DataFrame:
    missing = [column for column in FEATURES if column not in X.columns]
    if missing:
        raise ValueError(f"Augmentation input is missing features: {missing}")
    frame = X[FEATURES].copy()
    frame[TARGET] = np.asarray(y, dtype=float)
    frame["_Parent_Source_Row_ID"] = [str(value) for value in X.index]
    if not np.isfinite(frame[FEATURES + [TARGET]].to_numpy(dtype=float)).all():
        raise ValueError("Augmentation requires finite real training values")
    return frame


def _row_count(real: pd.DataFrame, ratio: float) -> int:
    return max(1, int(round(len(real) * ratio)))


def _interpolated_rows(X, y, method: str, random_state: int) -> pd.DataFrame:
    real = _training_frame(X, y)
    rng = np.random.default_rng(random_state)
    records: list[dict[str, Any]] = []
    for (feed, pressure), stratum in real.groupby(["Feed_Rate_rpm", "Pressure_kPa"], sort=True):
        levels = []
        for temperature, observations in stratum.groupby("Temperature_C", sort=True):
            levels.append({"temperature": float(temperature), "mean_target": float(observations[TARGET].mean()), "source_ids": "|".join(sorted(observations["_Parent_Source_Row_ID"].tolist()))})
        for left, right in zip(levels[:-1], levels[1:]):
            midpoint = (left["temperature"] + right["temperature"]) / 2.0
            if np.isclose(midpoint, round(midpoint)):
                continue
            weight_left = 0.5 if method == MIDPOINT else float(rng.uniform(0.25, 0.75))
            weight_right = 1.0 - weight_left
            temperature = weight_left * left["temperature"] + weight_right * right["temperature"]
            target = weight_left * left["mean_target"] + weight_right * right["mean_target"]
            records.append({"Data_Origin": "Synthetic", "Augmentation_Method": method, "Parent_Source_Row_IDs_Left": left["source_ids"], "Parent_Source_Row_IDs_Right": right["source_ids"], "Interpolation_Weight_Left": weight_left, "Interpolation_Weight_Right": weight_right, "Temperature_C": temperature, "Feed_Rate_rpm": float(feed), "Pressure_kPa": float(pressure), TARGET: target, "Within_Parent_Temperature_Bounds": True, "Within_Parent_Target_Bounds": True})
    return pd.DataFrame(records)


def _pooled_within_condition_sd(real: pd.DataFrame) -> tuple[float, int]:
    grouped = real.groupby(FEATURES, sort=False)[TARGET]
    sizes = grouped.size()
    standard_deviations = grouped.std().fillna(0.0)
    degrees = int(np.maximum(sizes.to_numpy() - 1, 0).sum())
    if degrees < 1:
        raise RuntimeError("No replicated training conditions are available")
    numerator = float(np.sum((sizes.to_numpy() - 1) * standard_deviations.to_numpy() ** 2))
    sigma = float(np.sqrt(numerator / degrees))
    if not np.isfinite(sigma) or sigma <= 0:
        raise RuntimeError("Replicated training conditions have no usable variation")
    return sigma, degrees


def _empirical_noise_rows(X, y, random_state: int, ratio: float) -> pd.DataFrame:
    real = _training_frame(X, y)
    sigma, degrees = _pooled_within_condition_sd(real)
    rng = np.random.default_rng(random_state)
    count = _row_count(real, ratio)
    selected = rng.choice(len(real), size=count, replace=count > len(real))
    lower, upper = float(real[TARGET].min()), float(real[TARGET].max())
    records = []
    for position in selected:
        parent = real.iloc[int(position)]
        generated_target = float(np.clip(parent[TARGET] + rng.normal(0.0, sigma), lower, upper))
        records.append({"Data_Origin": "Synthetic", "Augmentation_Method": EMPIRICAL_NOISE, "Parent_Source_Row_ID": parent["_Parent_Source_Row_ID"], "Empirical_Pooled_SD_ppm": sigma, "Replicate_Degrees_of_Freedom": degrees, "Applied_Noise_ppm": generated_target - float(parent[TARGET]), **{feature: float(parent[feature]) for feature in FEATURES}, TARGET: generated_target})
    return pd.DataFrame(records)


def _smogn_rows(X, y, random_state: int, ratio: float) -> pd.DataFrame:
    real = _training_frame(X, y)
    low, high = float(real[TARGET].quantile(0.10)), float(real[TARGET].quantile(0.90))
    rare = real[(real[TARGET] <= low) | (real[TARGET] >= high)].copy()
    if len(rare) < 2:
        raise RuntimeError("Too few rare-response rows for SMOGN sensitivity")
    rng = np.random.default_rng(random_state)
    count = _row_count(real, ratio)
    scale = (real[FEATURES].max() - real[FEATURES].min()).mask(lambda s: s == 0, 1.0)
    normalized = rare[FEATURES].sub(real[FEATURES].min()).div(scale).to_numpy()
    bounds_low, bounds_high = real[FEATURES + [TARGET]].min(), real[FEATURES + [TARGET]].max()
    records = []
    for _ in range(count):
        parent_position = int(rng.integers(0, len(rare)))
        parent = rare.iloc[parent_position]
        same_tail = rare[TARGET] <= low if float(parent[TARGET]) <= low else rare[TARGET] >= high
        candidates = np.flatnonzero(same_tail.to_numpy())
        candidates = candidates[candidates != parent_position]
        if len(candidates) == 0:
            candidates = np.array([i for i in range(len(rare)) if i != parent_position])
        distances = np.linalg.norm(normalized[candidates] - normalized[parent_position], axis=1)
        neighbour_position = int(rng.choice(candidates[np.argsort(distances)[: min(5, len(candidates))]]))
        neighbour = rare.iloc[neighbour_position]
        weight = float(rng.uniform(0.0, 1.0))
        values = {column: weight * float(parent[column]) + (1.0 - weight) * float(neighbour[column]) for column in FEATURES + [TARGET]}
        values = {column: float(np.clip(values[column], bounds_low[column], bounds_high[column])) for column in FEATURES + [TARGET]}
        records.append({"Data_Origin": "Synthetic", "Augmentation_Method": SMOGN, "Parent_Source_Row_ID": parent["_Parent_Source_Row_ID"], "Neighbour_Source_Row_ID": neighbour["_Parent_Source_Row_ID"], "SMOGN_Low_Control_Point": low, "SMOGN_High_Control_Point": high, **values})
    return pd.DataFrame(records)


def _bounded_generated_frame(generated: pd.DataFrame, real: pd.DataFrame, method: str) -> pd.DataFrame:
    columns = FEATURES + [TARGET]
    bounded = generated[columns].astype(float).copy()
    lower, upper = real[columns].min(), real[columns].max()
    before = bounded.copy()
    bounded = bounded.clip(lower=lower, upper=upper, axis="columns")
    clipped = (before != bounded).any(axis=1)
    projected = pd.Series(False, index=bounded.index)
    for column in ["Feed_Rate_rpm", "Pressure_kPa"]:
        observed = np.sort(real[column].unique().astype(float))
        raw = bounded[column].to_numpy(dtype=float)
        nearest = observed[np.abs(raw[:, None] - observed[None, :]).argmin(axis=1)]
        projected |= ~np.isclose(raw, nearest)
        bounded[column] = nearest
    result = pd.DataFrame({"Data_Origin": "Synthetic", "Augmentation_Method": method, "Generated_Within_Training_Bounds": ((before >= lower) & (before <= upper)).all(axis=1).to_numpy(), "Clipped_To_Training_Bounds": clipped.to_numpy(), "Projected_To_Observed_Factor_Level": projected.to_numpy()})
    for column in columns:
        result[column] = bounded[column].to_numpy()
    return result


def _gan_rows(X, y, random_state: int, ratio: float, epochs: int) -> pd.DataFrame:
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise RuntimeError("GAN augmentation requires PyTorch") from error
    real = _training_frame(X, y)
    columns = FEATURES + [TARGET]
    count = _row_count(real, ratio)
    lower = real[columns].min().to_numpy(dtype=np.float32)
    upper = real[columns].max().to_numpy(dtype=np.float32)
    span = upper - lower
    span[span == 0] = 1.0
    scaled = 2.0 * (real[columns].to_numpy(dtype=np.float32) - lower) / span - 1.0
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    data = torch.tensor(scaled, dtype=torch.float32)
    noise_dim = 8
    generator = nn.Sequential(nn.Linear(noise_dim, 32), nn.LeakyReLU(0.2), nn.Linear(32, 32), nn.LeakyReLU(0.2), nn.Linear(32, len(columns)), nn.Tanh())
    discriminator = nn.Sequential(nn.Linear(len(columns), 32), nn.LeakyReLU(0.2), nn.Linear(32, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1))
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.9))
    loss_fn = nn.BCEWithLogitsLoss()
    batch_size = min(32, len(data))
    rng = np.random.default_rng(random_state)
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for start in range(0, len(data), batch_size):
            real_batch = data[order[start:start + batch_size]]
            size = len(real_batch)
            opt_d.zero_grad()
            real_loss = loss_fn(discriminator(real_batch), torch.ones((size, 1)))
            fake = generator(torch.randn(size, noise_dim)).detach()
            fake_loss = loss_fn(discriminator(fake), torch.zeros((size, 1)))
            (real_loss + fake_loss).backward()
            opt_d.step()
            opt_g.zero_grad()
            generated = generator(torch.randn(size, noise_dim))
            loss_fn(discriminator(generated), torch.ones((size, 1))).backward()
            opt_g.step()
    with torch.no_grad():
        torch.manual_seed(random_state + 10_000)
        generated_scaled = generator(torch.randn(count, noise_dim)).numpy()
    generated_values = lower + ((generated_scaled + 1.0) / 2.0) * span
    result = _bounded_generated_frame(pd.DataFrame(generated_values, columns=columns), real, GAN)
    result["GAN_Epochs"] = epochs
    result["GAN_Architecture"] = "Joint continuous MLP GAN"
    return result


def _ctgan_rows(X, y, random_state: int, ratio: float, epochs: int) -> pd.DataFrame:
    try:
        from ctgan import CTGAN
    except ImportError as error:
        raise RuntimeError("CTGAN augmentation requires the ctgan package") from error
    real = _training_frame(X, y)
    columns = FEATURES + [TARGET]
    count = _row_count(real, ratio)
    synthesizer = CTGAN(epochs=epochs, batch_size=50, pac=5, verbose=False, enable_gpu=False)
    if hasattr(synthesizer, "set_random_state"):
        synthesizer.set_random_state(random_state)
    synthesizer.fit(real[columns], discrete_columns=("Feed_Rate_rpm", "Pressure_kPa"))
    result = _bounded_generated_frame(synthesizer.sample(count)[columns], real, CTGAN)
    result["CTGAN_Epochs"] = epochs
    result["CTGAN_Discrete_Columns"] = "Feed_Rate_rpm|Pressure_kPa"
    return result


def generate_training_rows(X, y, method: str, random_state: int, synthetic_ratio: float = 1.0, gan_epochs: int = 300, ctgan_epochs: int = 300) -> pd.DataFrame:
    started = time.perf_counter()
    cache_status = "not_applicable"
    if method in {MIDPOINT, RANDOM_INTERPOLATION}:
        result = _interpolated_rows(X, y, method, random_state)
    elif method == EMPIRICAL_NOISE:
        result = _empirical_noise_rows(X, y, random_state, synthetic_ratio)
    elif method == SMOGN:
        result = _smogn_rows(X, y, random_state, synthetic_ratio)
    elif method in {GAN, CTGAN}:
        frame = _training_frame(X, y)
        fingerprint = hashlib.sha256(pd.util.hash_pandas_object(frame[FEATURES + [TARGET]], index=True).to_numpy().tobytes()).hexdigest()
        cache_key = (method, fingerprint, random_state, synthetic_ratio, gan_epochs, ctgan_epochs)
        if cache_key in _GENERATION_CACHE:
            result = _GENERATION_CACHE[cache_key].copy(deep=True)
            cache_status = "memory_hit"
        else:
            cache_path = _DISK_CACHE_ROOT / (hashlib.sha256(repr(cache_key).encode()).hexdigest() + ".pkl")
            if cache_path.exists():
                result = pd.read_pickle(cache_path)
                cache_status = "disk_hit"
            else:
                result = _gan_rows(X, y, random_state, synthetic_ratio, gan_epochs) if method == GAN else _ctgan_rows(X, y, random_state, synthetic_ratio, ctgan_epochs)
                _DISK_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
                result.to_pickle(cache_path)
                cache_status = "generated"
            _GENERATION_CACHE[cache_key] = result.copy(deep=True)
    else:
        raise ValueError(f"Unsupported augmentation method: {method}")
    if result.empty:
        raise RuntimeError(f"{method} produced no synthetic training rows")
    result = result.reset_index(drop=True)
    result.insert(0, "Synthetic_Row_ID", [f"SYN_{i:04d}" for i in range(1, len(result) + 1)])
    if result[FEATURES + [TARGET]].isna().any().any() or not np.isfinite(result[FEATURES + [TARGET]].to_numpy(dtype=float)).all():
        raise RuntimeError("Synthetic training data contain invalid values")
    result.attrs.update(
        {
            "generation_seconds": time.perf_counter() - started,
            "generation_cache_status": cache_status,
            "augmentation_input_rows": len(X),
            "predictor_features": len(FEATURES),
            "joint_dimensions_including_target": len(FEATURES) + 1,
            "synthetic_rows_generated": len(result),
        }
    )
    return result


class AugmentedRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, pipeline: Pipeline, method: str, random_state: int = 42, synthetic_ratio: float = 1.0, gan_epochs: int = 300, ctgan_epochs: int = 300):
        self.pipeline = pipeline
        self.method = method
        self.random_state = random_state
        self.synthetic_ratio = synthetic_ratio
        self.gan_epochs = gan_epochs
        self.ctgan_epochs = ctgan_epochs

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "AugmentedRegressor":
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=FEATURES)
        real_X = X[FEATURES].copy()
        real_y = np.asarray(y, dtype=float)
        provenance = generate_training_rows(real_X, real_y, self.method, self.random_state, self.synthetic_ratio, self.gan_epochs, self.ctgan_epochs)
        combined_X = pd.concat([real_X.reset_index(drop=True), provenance[FEATURES].reset_index(drop=True)], ignore_index=True)
        combined_y = np.concatenate([real_y, provenance[TARGET].to_numpy(dtype=float)])
        fitted = clone(self.pipeline)
        fitted.fit(combined_X, combined_y)
        self.fitted_pipeline_ = fitted
        self.synthetic_provenance_ = provenance
        self.synthetic_rows_generated_ = len(provenance)
        self.real_rows_seen_ = len(real_X)
        self.total_training_rows_seen_ = len(combined_X)
        self.n_features_in_ = real_X.shape[1]
        self.feature_names_in_ = np.asarray(real_X.columns, dtype=object)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "fitted_pipeline_")
        return np.asarray(self.fitted_pipeline_.predict(X))

    @property
    def named_steps(self) -> dict[str, Any]:
        check_is_fitted(self, "fitted_pipeline_")
        return self.fitted_pipeline_.named_steps
