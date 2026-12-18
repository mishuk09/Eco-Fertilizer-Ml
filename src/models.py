"""Definitions and unchanged search spaces for the five ML models."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .config import RunConfig
from .preprocessing import model_pipeline


ModelSpecification = tuple[Pipeline, dict[str, list[Any]]]


def build_ml_model_specs(config: RunConfig) -> dict[str, ModelSpecification]:
    """Return the existing five algorithms with their existing parameter grids."""
    return {
        "Random Forest": (
            model_pipeline(
                RandomForestRegressor(
                    random_state=config.random_state, n_jobs=config.n_jobs
                )
            ),
            {
                "model__n_estimators": [100, 300] if config.quick else [200, 500],
                "model__max_depth": [None, 8] if config.quick else [None, 5, 10],
                "model__min_samples_leaf": [1, 2] if config.quick else [1, 2, 4],
                "model__max_features": [1.0] if config.quick else [1.0, "sqrt"],
            },
        ),
        "K-Nearest Neighbors": (
            model_pipeline(KNeighborsRegressor(), scale=True),
            {
                "model__n_neighbors": [3, 7]
                if config.quick
                else [3, 5, 7, 9, 15],
                "model__weights": ["uniform", "distance"],
                "model__p": [2] if config.quick else [1, 2],
            },
        ),
        "Decision Tree": (
            model_pipeline(
                DecisionTreeRegressor(random_state=config.random_state)
            ),
            {
                "model__max_depth": [None, 5]
                if config.quick
                else [None, 3, 5, 10],
                "model__min_samples_split": [2, 5]
                if config.quick
                else [2, 5, 10],
                "model__min_samples_leaf": [1, 2] if config.quick else [1, 2, 4],
            },
        ),
        "Support Vector Regression": (
            model_pipeline(SVR(kernel="rbf"), scale=True),
            {
                "model__C": [1.0, 10.0]
                if config.quick
                else [0.1, 1.0, 10.0, 100.0],
                "model__gamma": ["scale", 0.1]
                if config.quick
                else ["scale", 0.01, 0.1, 1.0],
                "model__epsilon": [0.1] if config.quick else [0.01, 0.1, 0.2],
            },
        ),
        "Multi-Layer Perceptron": (
            model_pipeline(
                MLPRegressor(
                    solver="lbfgs",
                    max_iter=5000,
                    random_state=config.random_state,
                ),
                scale=True,
            ),
            {
                "model__hidden_layer_sizes": [(50,), (100,)]
                if config.quick
                else [(50,), (100,), (50, 50)],
                "model__alpha": [0.001]
                if config.quick
                else [0.0001, 0.001, 0.01],
            },
        ),
    }
