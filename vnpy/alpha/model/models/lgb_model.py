from typing import cast

import numpy as np
import polars as pl
import matplotlib.pyplot as plt

from vnpy.alpha.dataset import AlphaDataset, Segment
from vnpy.alpha.logger import logger
from vnpy.alpha.model import AlphaModel

try:
    import lightgbm as lgb      # type: ignore
except ImportError as exc:      # pragma: no cover
    lgb = None
    _LIGHTGBM_IMPORT_ERROR = exc
else:
    _LIGHTGBM_IMPORT_ERROR = None


class LgbModel(AlphaModel):
    """LightGBM regression model with robust sanitization and adaptive defaults."""

    def __init__(
        self,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        num_boost_round: int = 300,
        early_stopping_rounds: int = 50,
        log_evaluation_period: int = 20,
        min_data_in_leaf: int = 20,
        feature_fraction: float = 0.9,
        bagging_fraction: float = 0.8,
        bagging_freq: int = 1,
        lambda_l2: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.log_evaluation_period = log_evaluation_period
        self.min_data_in_leaf = min_data_in_leaf
        self.feature_fraction = feature_fraction
        self.bagging_fraction = bagging_fraction
        self.bagging_freq = bagging_freq
        self.lambda_l2 = lambda_l2
        self.seed = seed

        self.model = None
        self.feature_names: list[str] = []
        self.feature_mean: np.ndarray | None = None
        self.feature_std: np.ndarray | None = None
        self.fitted: bool = False

    def _feature_columns(self, df: pl.DataFrame) -> list[str]:
        if "label" in df.columns:
            return list(df.columns[2:-1])
        return list(df.columns[2:])

    def _extract_frame(self, dataset: AlphaDataset, segment: Segment, infer: bool = False) -> pl.DataFrame:
        fetcher = dataset.fetch_infer if infer else dataset.fetch_learn
        df: pl.DataFrame = fetcher(segment)
        return df.sort(["datetime", "vt_symbol"])

    def _fit_transformer(self, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        finite_mask = np.isfinite(X)
        valid_columns = finite_mask.any(axis=0)
        if not valid_columns.any():
            raise ValueError("No valid finite features available for LightGBM training")

        filtered_X = X[:, valid_columns]
        filtered_feature_names = [name for name, keep in zip(feature_names, valid_columns, strict=False) if keep]

        means = np.nanmean(filtered_X, axis=0)
        means = np.where(np.isfinite(means), means, 0.0)
        filled_X = np.where(np.isfinite(filtered_X), filtered_X, means)

        stds = np.std(filled_X, axis=0)
        informative_columns = stds > 1e-12
        if not informative_columns.any():
            raise ValueError("All candidate LightGBM features are constant after sanitization")

        self.feature_names = [name for name, keep in zip(filtered_feature_names, informative_columns, strict=False) if keep]
        self.feature_mean = means[informative_columns]
        self.feature_std = np.where(stds[informative_columns] > 1e-12, stds[informative_columns], 1.0)

        reduced_X = filled_X[:, informative_columns]
        return np.clip((reduced_X - self.feature_mean) / self.feature_std, -10.0, 10.0)

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if self.feature_mean is None or self.feature_std is None:
            raise ValueError("LightGBM feature transformer is not fitted")

        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, self.feature_mean)
        return np.clip((X - self.feature_mean) / self.feature_std, -10.0, 10.0)

    def fit(self, dataset: AlphaDataset) -> None:
        if lgb is None:
            raise ImportError("lightgbm is not available") from _LIGHTGBM_IMPORT_ERROR

        train_df = self._extract_frame(dataset, Segment.TRAIN)
        valid_df = self._extract_frame(dataset, Segment.VALID)

        full_feature_names = self._feature_columns(train_df)
        X_train = train_df.select(full_feature_names).to_numpy()
        y_train = np.asarray(train_df["label"], dtype=np.float64)

        train_mask = np.isfinite(y_train)
        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        if X_train.size == 0 or y_train.size == 0:
            raise ValueError("Training dataset is empty after removing invalid labels")

        X_train = self._fit_transformer(X_train, full_feature_names)
        adaptive_min_data = max(10, min(self.min_data_in_leaf, max(1, X_train.shape[0] // 20)))

        train_set = lgb.Dataset(X_train, label=y_train, feature_name=self.feature_names)
        valid_sets: list = [train_set]
        valid_names = ["train"]

        callbacks = []
        if self.log_evaluation_period > 0:
            callbacks.append(lgb.log_evaluation(self.log_evaluation_period))

        if valid_df.height:
            X_valid = valid_df.select(self.feature_names).to_numpy()
            y_valid = np.asarray(valid_df["label"], dtype=np.float64)
            valid_mask = np.isfinite(y_valid)
            X_valid = X_valid[valid_mask]
            y_valid = y_valid[valid_mask]
            if X_valid.size and y_valid.size:
                X_valid = self._transform(X_valid)
                valid_set = lgb.Dataset(X_valid, label=y_valid, feature_name=self.feature_names)
                valid_sets.append(valid_set)
                valid_names.append("valid")
                if self.early_stopping_rounds > 0:
                    callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))

        params = {
            "objective": "regression",
            "metric": "l2",
            "verbosity": -1,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": adaptive_min_data,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l2": self.lambda_l2,
            "seed": self.seed,
        }

        self.model = lgb.train(
            params,
            train_set,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )
        self.fitted = True

        train_pred = cast(np.ndarray, self.model.predict(X_train))
        train_mse = float(np.mean((train_pred - y_train) ** 2))
        logger.info(f"LightGBM训练完成: train_mse={train_mse:.6f}, feature_count={len(self.feature_names)}")

        if len(valid_sets) > 1:
            valid_pred = cast(np.ndarray, self.model.predict(X_valid))
            valid_mse = float(np.mean((valid_pred - y_valid) ** 2))
            logger.info(f"LightGBM验证完成: valid_mse={valid_mse:.6f}")

    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        if not self.fitted or self.model is None:
            raise ValueError("model is not fitted yet!")

        df = self._extract_frame(dataset, segment, infer=True)
        X = df.select(self.feature_names).to_numpy()
        X = self._transform(X)
        result: np.ndarray = cast(np.ndarray, self.model.predict(X))
        return result

    def detail(self) -> None:
        if not self.model:
            logger.info("LightGBM模型尚未训练")
            return

        for importance_type in ["split", "gain"]:
            ax: plt.Axes = lgb.plot_importance(
                self.model,
                max_num_features=50,
                importance_type=importance_type,
                figsize=(10, 20),
            )
            ax.set_title(f"Feature Importance ({importance_type})")
