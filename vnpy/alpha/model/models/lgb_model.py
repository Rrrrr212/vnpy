from typing import cast

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import lightgbm as lgb

from vnpy.alpha.dataset import AlphaDataset, Segment
from vnpy.alpha.logger import logger
from vnpy.alpha.model import AlphaModel


class LgbModel(AlphaModel):

    def __init__(
        self,
        num_leaves: int = 31,
        learning_rate: float = 0.1,
        num_boost_round: int = 1000,
        early_stopping_rounds: int = 50,
        log_evaluation_period: int = 1,
        seed: int | None = None
    ) -> None:
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.log_evaluation_period = log_evaluation_period
        self.seed = seed

        self.model: lgb.Booster | None = None
        self.feature_names: list[str] = []
        self.fitted: bool = False

    def fit(self, dataset: AlphaDataset) -> None:
        ds: list[lgb.Dataset] = self._prepare_data(dataset)

        params = {
            "num_leaves": self.num_leaves,
            "objective": "mse",
            "learning_rate": self.learning_rate,
            "verbose": -1,
        }

        if self.seed is not None:
            params["seed"] = self.seed

        callbacks = [
            lgb.early_stopping(self.early_stopping_rounds),
            lgb.log_evaluation(self.log_evaluation_period),
        ]

        self.model = lgb.train(
            params,
            ds[0],
            num_boost_round=self.num_boost_round,
            valid_sets=[ds[1]],
            callbacks=callbacks,
        )

        self.fitted = True
        logger.info(f"LightGBM训练完成: best_iteration={self.model.best_iteration}")

    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        if self.model is None:
            raise ValueError("model is not fitted yet!")

        df: pl.DataFrame = dataset.fetch_infer(segment)
        df = df.sort(["datetime", "vt_symbol"])

        data: np.ndarray = df.select(self.feature_names).to_numpy()
        data = np.where(np.isfinite(data), data, 0.0)

        result: np.ndarray = cast(np.ndarray, self.model.predict(data))
        return result

    def _prepare_data(self, dataset: AlphaDataset) -> list[lgb.Dataset]:
        ds: list[lgb.Dataset] = []

        for segment in [Segment.TRAIN, Segment.VALID]:
            df: pl.DataFrame = dataset.fetch_learn(segment)
            df = df.sort(["datetime", "vt_symbol"])

            feature_cols = df.columns[2:-1]
            if segment == Segment.TRAIN:
                self.feature_names = feature_cols

            data = df.select(feature_cols).to_numpy()
            data = np.where(np.isfinite(data), data, 0.0)

            label = np.asarray(df["label"], dtype=np.float64)
            label_mask = np.isfinite(label)
            data = data[label_mask]
            label = label[label_mask]

            if data.size == 0 or label.size == 0:
                raise ValueError(f"No valid data in segment {segment.name} for LightGBM training")

            d = lgb.Dataset(data, label=label, feature_name=self.feature_names)
            ds.append(d)

        return ds

    def detail(self) -> None:
        if not self.model:
            return

        for importance_type in ["split", "gain"]:
            ax: plt.Axes = lgb.plot_importance(
                self.model,
                max_num_features=50,
                importance_type=importance_type,
                figsize=(10, 20)
            )
            ax.set_title(f"Feature Importance ({importance_type})")
