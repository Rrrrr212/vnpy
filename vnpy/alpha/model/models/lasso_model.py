import numpy as np
import polars as pl
from sklearn.linear_model import Lasso      # type: ignore

from vnpy.alpha.dataset import AlphaDataset, Segment
from vnpy.alpha.logger import logger
from vnpy.alpha.model import AlphaModel


class LassoModel(AlphaModel):
    """Lasso regression model with robust feature sanitization."""

    def __init__(
        self,
        alpha: float = 0.0005,
        max_iter: int = 5000,
        fit_intercept: bool = False,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.alpha = alpha
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.random_state = random_state

        self.model = Lasso(
            alpha=self.alpha,
            max_iter=self.max_iter,
            fit_intercept=self.fit_intercept,
            tol=self.tol,
            random_state=self.random_state,
            selection="cyclic",
        )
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
            raise ValueError("No valid finite features available for Lasso training")

        filtered_X = X[:, valid_columns]
        filtered_feature_names = [name for name, keep in zip(feature_names, valid_columns, strict=False) if keep]

        means = np.nanmean(filtered_X, axis=0)
        means = np.where(np.isfinite(means), means, 0.0)
        filled_X = np.where(np.isfinite(filtered_X), filtered_X, means)

        stds = np.std(filled_X, axis=0)
        informative_columns = stds > 1e-12
        if not informative_columns.any():
            raise ValueError("All candidate Lasso features are constant after sanitization")

        self.feature_names = [name for name, keep in zip(filtered_feature_names, informative_columns, strict=False) if keep]
        self.feature_mean = means[informative_columns]
        self.feature_std = np.where(stds[informative_columns] > 1e-12, stds[informative_columns], 1.0)

        reduced_X = filled_X[:, informative_columns]
        return np.clip((reduced_X - self.feature_mean) / self.feature_std, -10.0, 10.0)

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if self.feature_mean is None or self.feature_std is None:
            raise ValueError("Lasso feature transformer is not fitted")

        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, self.feature_mean)
        return np.clip((X - self.feature_mean) / self.feature_std, -10.0, 10.0)

    def fit(self, dataset: AlphaDataset) -> None:
        train_df = self._extract_frame(dataset, Segment.TRAIN)
        valid_df = self._extract_frame(dataset, Segment.VALID)

        full_feature_names = self._feature_columns(train_df)
        X_train = train_df.select(full_feature_names).to_numpy()
        y_train = np.asarray(train_df["label"], dtype=np.float64)

        target_mask = np.isfinite(y_train)
        X_train = X_train[target_mask]
        y_train = y_train[target_mask]
        if X_train.size == 0 or y_train.size == 0:
            raise ValueError("Training dataset is empty after removing invalid labels")

        X_train = self._fit_transformer(X_train, full_feature_names)
        self.model.fit(X_train, y_train)
        self.fitted = True

        train_pred = self.model.predict(X_train)
        train_mse = float(np.mean((train_pred - y_train) ** 2))
        logger.info(f"LASSO训练完成: train_mse={train_mse:.6f}, feature_count={len(self.feature_names)}")

        if valid_df.height:
            X_valid = valid_df.select(self.feature_names).to_numpy()
            y_valid = np.asarray(valid_df["label"], dtype=np.float64)
            valid_mask = np.isfinite(y_valid)
            X_valid = X_valid[valid_mask]
            y_valid = y_valid[valid_mask]
            if X_valid.size and y_valid.size:
                X_valid = self._transform(X_valid)
                valid_pred = self.model.predict(X_valid)
                valid_mse = float(np.mean((valid_pred - y_valid) ** 2))
                logger.info(f"LASSO验证完成: valid_mse={valid_mse:.6f}")

    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Model has not been trained yet!")

        df = self._extract_frame(dataset, segment, infer=True)
        X = df.select(self.feature_names).to_numpy()
        X = self._transform(X)
        return self.model.predict(X)

    def detail(self) -> None:
        if not self.fitted:
            logger.info("LASSO模型尚未训练")
            return

        coef: np.ndarray = self.model.coef_
        data: list[tuple[str, float]] = list(zip(self.feature_names, coef, strict=False))
        data = [item for item in data if round(item[1], 6) != 0]
        data.sort(key=lambda item: abs(item[1]), reverse=True)
        logger.info(f"LASSO模型特征总数量: {len(data)}")
        for name, value in data[:20]:
            logger.info(f"{name}: {value:.6f}")
