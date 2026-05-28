import copy
from collections import defaultdict
from typing import Literal, cast

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import mean_squared_error      # type: ignore
import torch
import torch.nn as nn
import torch.optim as optim

from vnpy.alpha import (
    AlphaDataset,
    AlphaModel,
    Segment,
    logger
)


class MlpModel(AlphaModel):
    """Multi-layer perceptron regression model with stable preprocessing."""

    def __init__(
        self,
        input_size: int | None = None,
        hidden_sizes: tuple[int, ...] = (256, 128),
        lr: float = 0.001,
        n_epochs: int = 300,
        batch_size: int = 2000,
        early_stop_rounds: int = 50,
        eval_steps: int = 20,
        dropout: float = 0.1,
        weight_decay: float = 0.0,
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
        self.seed = seed
        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"

        self.fitted: bool = False
        self.feature_names: list[str] = []
        self.feature_mean: np.ndarray | None = None
        self.feature_std: np.ndarray | None = None
        self.best_step: int | None = None

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self._scorer = mean_squared_error

    def _sanitize_features(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)

        if fit:
            finite_mask = np.isfinite(X)
            valid_columns = finite_mask.any(axis=0)
            if not valid_columns.any():
                raise ValueError("No valid finite features available for MLP training")

            X = X[:, valid_columns]
            feature_names = np.array(self.feature_names)
            self.feature_names = list(feature_names[valid_columns])

            self.feature_mean = np.nanmean(X, axis=0)
            self.feature_mean = np.where(np.isfinite(self.feature_mean), self.feature_mean, 0.0)
            self.feature_std = np.nanstd(X, axis=0)
            self.feature_std = np.where(np.isfinite(self.feature_std) & (self.feature_std > 1e-12), self.feature_std, 1.0)

            if self.input_size is None:
                self.input_size = X.shape[1]

        X = np.where(np.isfinite(X), X, self.feature_mean)
        X = np.clip((X - self.feature_mean) / self.feature_std, -10.0, 10.0)
        return X

    def fit(
        self,
        dataset: AlphaDataset,
        evaluation_results: dict | None = None,
    ) -> None:
        if evaluation_results is None:
            evaluation_results = {}

        train_valid_data: dict[str, dict] = defaultdict(dict)

        for segment in [Segment.TRAIN, Segment.VALID]:
            df: pl.DataFrame = dataset.fetch_learn(segment)
            df = df.sort(["datetime", "vt_symbol"])

            features = df.select(df.columns[2: -1]).to_numpy()
            labels = np.array(df["label"])

            if segment == Segment.TRAIN:
                self.feature_names = list(df.columns[2:-1])
                features = self._sanitize_features(features, fit=True)
            else:
                features = self._sanitize_features(features, fit=False)

            label_mask = np.isfinite(labels)
            features = features[label_mask]
            labels = labels[label_mask]

            train_valid_data["x"][segment] = torch.from_numpy(features).float().to(self.device)
            train_valid_data["y"][segment] = torch.from_numpy(labels).float().to(self.device)

            evaluation_results[segment] = []

        if self.input_size is None:
            self.input_size = len(self.feature_names)

        self.model: nn.Module = MlpNetwork(
            input_size=self.input_size,
            hidden_sizes=self.hidden_sizes,
        )
        self.model = self.model.to(self.device)

        self.optimizer: optim.Optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        self.scheduler: optim.lr_scheduler.ReduceLROnPlateau = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=10,
            threshold=0.0001,
            threshold_mode="rel",
            cooldown=0,
            min_lr=0.00001,
            eps=1e-08,
        )

        early_stop_count: int = 0
        train_loss: float = 0
        best_valid_score: float = np.inf
        best_params = None

        train_samples: int = train_valid_data["y"][Segment.TRAIN].shape[0]

        for step in range(1, self.n_epochs + 1):
            if early_stop_count >= self.early_stop_rounds:
                logger.info("达到早停条件,训练结束")
                break

            batch_loss = self._train_step(train_valid_data, train_samples)
            train_loss += batch_loss

            if step % self.eval_steps == 0 or step == self.n_epochs:
                early_stop_count, best_valid_score, best_params = self._evaluate_step(
                    train_valid_data,
                    evaluation_results,
                    step,
                    train_loss,
                    early_stop_count,
                    best_valid_score
                )
                train_loss = 0.0

        self.fitted = True

        if best_params:
            self.model.load_state_dict(best_params)

    def _train_step(
        self,
        train_valid_data: dict[str, dict[Segment, torch.Tensor]],
        train_samples: int
    ) -> float:
        batch_loss = AverageMeter()
        self.model.train()
        self.optimizer.zero_grad()

        batch_indices = np.random.choice(train_samples, self.batch_size, replace=True)
        batch_features = train_valid_data["x"][Segment.TRAIN][batch_indices]
        batch_labels = train_valid_data["y"][Segment.TRAIN][batch_indices]

        predictions = self.model(batch_features)
        cur_loss = self._loss_fn(predictions, batch_labels)
        cur_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)

        self.optimizer.step()
        batch_loss.update(cur_loss.item())

        return batch_loss.val

    def _evaluate_step(
        self,
        train_valid_data: dict[str, dict[Segment, torch.Tensor]],
        evaluation_results: dict[Segment, list[float]],
        step: int,
        train_loss: float,
        early_stop_count: int,
        best_valid_score: float
    ) -> tuple[int, float, dict[str, torch.Tensor] | None]:
        early_stop_count += 1
        train_loss /= self.eval_steps

        with torch.no_grad():
            self.model.eval()

            data: torch.Tensor = train_valid_data["x"][Segment.VALID]
            pred: torch.Tensor = cast(torch.Tensor, self._predict_batch(data, return_cpu=False))
            valid_loss = self._loss_fn(pred, train_valid_data["y"][Segment.VALID])

            loss_val = valid_loss.item()

        logger.info(f"[Step {step}]: train_loss {train_loss:.6f}, valid_loss {loss_val:.6f}")
        evaluation_results[Segment.TRAIN].append(train_loss)
        evaluation_results[Segment.VALID].append(loss_val)

        best_params = None
        if loss_val < best_valid_score:
            logger.info(f"\t验证集损失从 {best_valid_score:.6f} 降低到 {loss_val:.6f}")
            best_valid_score = loss_val
            self.best_step = step
            early_stop_count = 0
            best_params = copy.deepcopy(self.model.state_dict())

        if self.scheduler is not None:
            self.scheduler.step(metrics=valid_loss, epoch=step)

        return early_stop_count, best_valid_score, best_params

    def _loss_fn(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred, target = pred.reshape(-1), target.reshape(-1)
        loss: torch.Tensor = nn.MSELoss()(pred, target)
        return loss

    def _predict_batch(self, data: torch.Tensor, return_cpu: bool = True) -> np.ndarray | torch.Tensor:
        data = data.to(self.device)

        predictions: list[torch.Tensor] = []

        self.model.eval()

        with torch.no_grad():
            batch_size: int = 8096
            for i in range(0, len(data), batch_size):
                x: torch.Tensor = data[i: i + batch_size]
                predictions.append(self.model(x.to(self.device)).detach().reshape(-1))

        if return_cpu:
            return np.concatenate([pr.cpu().numpy() for pr in predictions])
        else:
            return torch.cat(predictions, dim=0)

    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Model has not been trained yet!")

        df: pl.DataFrame = dataset.fetch_infer(segment)
        df = df.sort(["datetime", "vt_symbol"])

        data: np.ndarray = df.select(self.feature_names).to_numpy()
        data = self._sanitize_features(data, fit=False)

        return cast(np.ndarray, self._predict_batch(torch.Tensor(data)))

    def detail(self) -> pd.DataFrame | None:
        if not self.fitted:
            logger.info("模型尚未训练，无法显示详细信息")
            return None

        logger.info(f"输入特征维度: {self.input_size}")
        logger.info(f"隐藏层大小: {self.hidden_sizes}")

        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"模型总参数量: {total_params:,}")

        logger.info(f"训练设备: {self.device}")
        logger.info(f"当前学习率: {self.lr}")
        logger.info(f"批次大小: {self.batch_size}")

        importance_df = self._calculate_feature_importance()
        return importance_df

    def _calculate_feature_importance(self) -> pd.DataFrame:
        self.model.eval()
        importance_dict: dict[str, float] = {}

        test_data = torch.randn(1000, self.input_size).to(self.device)
        base_pred = self.model(test_data).detach()

        for i, feature_name in enumerate(self.feature_names):
            perturbed = test_data.clone()
            perturbed[:, i] = 0.0
            perturbed_pred = self.model(perturbed).detach()
            importance = float(torch.mean(torch.abs(base_pred - perturbed_pred)).cpu())
            importance_dict[feature_name] = importance

        df: pd.DataFrame = pd.DataFrame({
            "Feature": list(importance_dict.keys()),
            "Importance": list(importance_dict.values())
        })
        df = df.sort_values("Importance", ascending=False)
        df = df.set_index("Feature")

        return df


class AverageMeter:

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val: float = 0
        self.avg: float = 0
        self.sum: float = 0
        self.count: int = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MlpNetwork(nn.Module):

    def __init__(
        self,
        input_size: int,
        output_size: int = 1,
        hidden_sizes: tuple[int] = (256,),
        activation: str = "LeakyReLU"
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        layer_sizes = [input_size] + list(hidden_sizes)

        layers.append(nn.Dropout(0.05))

        for in_size, out_size in zip(layer_sizes[:-1], layer_sizes[1:], strict=False):
            layers.extend([
                nn.Linear(in_size, out_size),
                nn.BatchNorm1d(out_size),
                self._get_activation(activation)
            ])

        layers.extend([
            nn.Dropout(0.05),
            nn.Linear(hidden_sizes[-1], output_size)
        ])

        self.network = nn.ModuleList(layers)
        self._initialize_weights()

    def _get_activation(self, name: str) -> nn.Module:
        if name == "LeakyReLU":
            return nn.LeakyReLU(negative_slope=0.1)
        elif name == "SiLU":
            return nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation function type: {name}")

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight,
                    a=0.1,
                    mode="fan_in",
                    nonlinearity="leaky_relu"
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.network:
            x = layer(x)
        return x