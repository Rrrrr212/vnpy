import copy
from typing import cast

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim

from vnpy.alpha.dataset import AlphaDataset, Segment
from vnpy.alpha.logger import logger
from vnpy.alpha.model import AlphaModel


class MlpModel(AlphaModel):
    """Multi-layer perceptron regression model with stable preprocessing."""

    def __init__(
        self,
        input_size: int | None = None,
        hidden_sizes: tuple[int, ...] = (256, 128),
        lr: float = 0.001,
        n_epochs: int = 200,
        batch_size: int = 1024,
        early_stop_rounds: int = 20,
        eval_steps: int = 5,
        dropout: float = 0.1,
        weight_decay: float = 1e-4,
        gradient_clip: float = 5.0,
        device: str = "cpu",
        seed: int | None = 42,
    ) -> None:
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.early_stop_rounds = early_stop_rounds
        self.eval_steps = eval_steps
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.gradient_clip = gradient_clip
        self.seed = seed
        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.model: nn.Module | None = None
        self.feature_names: list[str] = []
        self.feature_mean: np.ndarray | None = None
        self.feature_std: np.ndarray | None = None
        self.fitted: bool = False
        self.best_epoch: int | None = None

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
            raise ValueError("No valid finite features available for MLP training")

        filtered_X = X[:, valid_columns]
        filtered_feature_names = [name for name, keep in zip(feature_names, valid_columns, strict=False) if keep]

        means = np.nanmean(filtered_X, axis=0)
        means = np.where(np.isfinite(means), means, 0.0)
        filled_X = np.where(np.isfinite(filtered_X), filtered_X, means)

        stds = np.std(filled_X, axis=0)
        informative_columns = stds > 1e-12
        if not informative_columns.any():
            raise ValueError("All candidate MLP features are constant after sanitization")

        self.feature_names = [name for name, keep in zip(filtered_feature_names, informative_columns, strict=False) if keep]
        self.feature_mean = means[informative_columns]
        self.feature_std = np.where(stds[informative_columns] > 1e-12, stds[informative_columns], 1.0)

        reduced_X = filled_X[:, informative_columns]
        return np.clip((reduced_X - self.feature_mean) / self.feature_std, -10.0, 10.0)

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if self.feature_mean is None or self.feature_std is None:
            raise ValueError("MLP feature transformer is not fitted")

        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, self.feature_mean)
        return np.clip((X - self.feature_mean) / self.feature_std, -10.0, 10.0)

    def _build_network(self, input_size: int) -> nn.Module:
        layers: list[nn.Module] = []
        in_features = input_size
        for hidden_size in self.hidden_sizes:
            layers.extend([
                nn.Linear(in_features, hidden_size),
                nn.ReLU(),
                nn.Dropout(self.dropout),
            ])
            in_features = hidden_size
        layers.append(nn.Linear(in_features, 1))
        return nn.Sequential(*layers).to(self.device)

    def fit(self, dataset: AlphaDataset) -> None:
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

        X_train = self._fit_transformer(X_train, full_feature_names).astype(np.float32)
        y_train = y_train.astype(np.float32)

        self.input_size = X_train.shape[1]
        self.model = self._build_network(self.input_size)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
        loss_fn = nn.MSELoss()

        train_x = torch.from_numpy(X_train).to(self.device)
        train_y = torch.from_numpy(y_train).to(self.device)

        valid_x = None
        valid_y = None
        if valid_df.height:
            X_valid = valid_df.select(self.feature_names).to_numpy()
            y_valid = np.asarray(valid_df["label"], dtype=np.float64)
            valid_mask = np.isfinite(y_valid)
            X_valid = X_valid[valid_mask]
            y_valid = y_valid[valid_mask]
            if X_valid.size and y_valid.size:
                X_valid = self._transform(X_valid).astype(np.float32)
                valid_x = torch.from_numpy(X_valid).to(self.device)
                valid_y = torch.from_numpy(y_valid.astype(np.float32)).to(self.device)

        best_score = np.inf
        best_state = None
        early_stop_count = 0

        for epoch in range(1, self.n_epochs + 1):
            self.model.train()
            permutation = torch.randperm(train_x.shape[0], device=self.device)
            epoch_loss = 0.0

            for start in range(0, train_x.shape[0], self.batch_size):
                indices = permutation[start:start + self.batch_size]
                batch_x = train_x[indices]
                batch_y = train_y[indices]

                optimizer.zero_grad()
                pred = cast(torch.Tensor, self.model(batch_x)).reshape(-1)
                loss = loss_fn(pred, batch_y)
                if not torch.isfinite(loss):
                    raise ValueError("MLP loss became non-finite during training")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                optimizer.step()

                epoch_loss += float(loss.item()) * len(indices)

            train_loss = epoch_loss / train_x.shape[0]
            score = train_loss

            if valid_x is not None and valid_y is not None:
                self.model.eval()
                with torch.no_grad():
                    valid_pred = cast(torch.Tensor, self.model(valid_x)).reshape(-1)
                    valid_loss = loss_fn(valid_pred, valid_y)
                    score = float(valid_loss.item())

            scheduler.step(score)

            if epoch == 1 or epoch % self.eval_steps == 0 or epoch == self.n_epochs:
                logger.info(f"MLP训练轮次 {epoch}: train_mse={train_loss:.6f}, monitor_mse={score:.6f}")

            if score + 1e-6 < best_score:
                best_score = score
                best_state = copy.deepcopy(self.model.state_dict())
                self.best_epoch = epoch
                early_stop_count = 0
            else:
                early_stop_count += 1
                if early_stop_count >= self.early_stop_rounds:
                    logger.info(f"MLP触发早停，最佳轮次: {self.best_epoch}")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.fitted = True
        logger.info(f"MLP训练完成: best_epoch={self.best_epoch}, feature_count={len(self.feature_names)}")

    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        if not self.fitted or self.model is None:
            raise ValueError("Model has not been trained yet!")

        df = self._extract_frame(dataset, segment, infer=True)
        X = df.select(self.feature_names).to_numpy()
        X = self._transform(X).astype(np.float32)

        self.model.eval()
        predictions: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, X.shape[0], self.batch_size):
                batch = torch.from_numpy(X[start:start + self.batch_size]).to(self.device)
                pred = cast(torch.Tensor, self.model(batch)).reshape(-1)
                predictions.append(pred.cpu().numpy())

        return np.concatenate(predictions) if predictions else np.array([])

    def detail(self) -> pd.DataFrame | None:
        if not self.fitted or self.model is None:
            logger.info("MLP模型尚未训练，无法显示详细信息")
            return None

        first_linear = next((module for module in self.model.modules() if isinstance(module, nn.Linear)), None)
        if first_linear is None:
            return None

        weight = first_linear.weight.detach().cpu().numpy()
        importance = np.mean(np.abs(weight), axis=0)
        importance_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": importance,
        }).sort_values("Importance", ascending=False)
        logger.info(f"MLP输入特征维度: {len(self.feature_names)}")
        logger.info(f"MLP最佳轮次: {self.best_epoch}")
        return importance_df.set_index("Feature")
