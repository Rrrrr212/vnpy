import numpy as np
import polars as pl
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, Callable
from enum import Enum, auto
from dataclasses import dataclass, field

from vnpy.alpha.logger import logger
from vnpy.alpha.dataset import AlphaDataset, Segment


class ModelType(Enum):
    """模型类型枚举"""
    LASSO = "lasso"
    LIGHTGBM = "lightgbm"
    MLP = "mlp"
    CUSTOM = "custom"


@dataclass
class ModelConfig:
    """模型配置基类"""
    model_type: ModelType = ModelType.CUSTOM
    name: str = "base_model"
    feature_names: list = field(default_factory=list)
    target_name: str = "label"
    random_state: Optional[int] = None
    use_validation: bool = True


@dataclass
class LassoConfig(ModelConfig):
    """Lasso模型配置"""
    model_type: ModelType = ModelType.LASSO
    alpha: float = 0.0005
    max_iter: int = 1000
    fit_intercept: bool = False
    copy_X: bool = False


@dataclass
class LightGBMConfig(ModelConfig):
    """LightGBM模型配置"""
    model_type: ModelType = ModelType.LIGHTGBM
    learning_rate: float = 0.1
    num_leaves: int = 31
    num_boost_round: int = 1000
    early_stopping_rounds: int = 50
    log_evaluation_period: int = 1
    objective: str = "mse"


@dataclass
class MLPConfig(ModelConfig):
    """MLP模型配置"""
    model_type: ModelType = ModelType.MLP
    input_size: int = 158
    hidden_sizes: Tuple[int, ...] = (256,)
    lr: float = 0.001
    n_epochs: int = 300
    batch_size: int = 2000
    early_stop_rounds: int = 50
    eval_steps: int = 20
    optimizer: str = "adam"
    weight_decay: float = 0.0
    device: str = "cpu"


@dataclass
class TrainingResult:
    """训练结果"""
    model: Any
    train_score: float
    valid_score: float
    feature_importance: Optional[Dict[str, float]] = None
    training_history: Optional[Dict[str, list]] = None
    config: Optional[ModelConfig] = None


class UnifiedBaseModel(ABC):
    """统一的模型基类"""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._model = None
        self._feature_names = []
        self._is_trained = False
        self._training_history: Dict[str, list] = {}

    @property
    def is_trained(self) -> bool:
        """是否已训练"""
        return self._is_trained

    @property
    def feature_names(self) -> list:
        """特征名称"""
        return self._feature_names

    @abstractmethod
    def _build_model(self) -> Any:
        """构建模型实例"""
        pass

    @abstractmethod
    def _prepare_data(
        self,
        dataset: AlphaDataset,
        segment: Segment
    ) -> Tuple[np.ndarray, np.ndarray]:
        """准备训练/推理数据"""
        pass

    @abstractmethod
    def _train_impl(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_valid: Optional[np.ndarray] = None,
        y_valid: Optional[np.ndarray] = None
    ) -> TrainingResult:
        """实际的训练逻辑"""
        pass

    @abstractmethod
    def _predict_impl(self, X: np.ndarray) -> np.ndarray:
        """实际的预测逻辑"""
        pass

    def fit(self, dataset: AlphaDataset) -> TrainingResult:
        """训练模型（统一接口）"""
        logger.info(f"Starting training for {self.config.name}...")

        # 构建模型
        self._model = self._build_model()

        # 准备数据
        X_train, y_train = self._prepare_data(dataset, Segment.TRAIN)
        X_valid, y_valid = None, None

        if self.config.use_validation:
            X_valid, y_valid = self._prepare_data(dataset, Segment.VALID)

        # 保存特征名称
        df = dataset.fetch_learn(Segment.TRAIN)
        self._feature_names = df.columns[2:-1]

        # 训练
        result = self._train_impl(X_train, y_train, X_valid, y_valid)
        self._is_trained = True
        result.config = self.config

        logger.info(f"Training completed for {self.config.name}")
        return result

    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        """预测（统一接口）"""
        if not self._is_trained:
            raise ValueError("Model is not trained yet")

        X, _ = self._prepare_data(dataset, segment)
        return self._predict_impl(X)

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """获取特征重要性"""
        return None

    def save(self, path: str) -> None:
        """保存模型"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> 'UnifiedBaseModel':
        """加载模型"""
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)

    def detail(self) -> None:
        """显示模型详情"""
        logger.info(f"Model: {self.config.name}")
        logger.info(f"Type: {self.config.model_type}")
        logger.info(f"Trained: {self._is_trained}")

        if self._feature_names:
            logger.info(f"Feature count: {len(self._feature_names)}")


# ==================== LASSO 实现 ====================
try:
    from sklearn.linear_model import Lasso

    class UnifiedLassoModel(UnifiedBaseModel):
        """统一的Lasso模型"""

        def __init__(self, config: LassoConfig) -> None:
            super().__init__(config)
            self.config: LassoConfig = config

        def _build_model(self) -> Lasso:
            return Lasso(
                alpha=self.config.alpha,
                max_iter=self.config.max_iter,
                random_state=self.config.random_state,
                fit_intercept=self.config.fit_intercept,
                copy_X=self.config.copy_X
            )

        def _prepare_data(
            self,
            dataset: AlphaDataset,
            segment: Segment
        ) -> Tuple[np.ndarray, np.ndarray]:
            df = dataset.fetch_learn(segment)
            df = df.sort(["datetime", "vt_symbol"])

            feature_cols = df.columns[2:-1]
            X = df.select(feature_cols).to_numpy()
            y = np.array(df["label"])

            return X, y

        def _train_impl(
            self,
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_valid: Optional[np.ndarray] = None,
            y_valid: Optional[np.ndarray] = None
        ) -> TrainingResult:
            # 合并训练和验证集
            if X_valid is not None and y_valid is not None:
                X = np.vstack([X_train, X_valid])
                y = np.hstack([y_train, y_valid])
            else:
                X = X_train
                y = y_train

            self._model.fit(X, y)

            # 计算得分
            train_score = self._model.score(X_train, y_train)
            valid_score = 0.0
            if X_valid is not None:
                valid_score = self._model.score(X_valid, y_valid)

            # 特征重要性
            feature_importance = {}
            for name, coef in zip(self._feature_names, self._model.coef_):
                if abs(coef) > 1e-6:
                    feature_importance[name] = float(coef)

            return TrainingResult(
                model=self._model,
                train_score=train_score,
                valid_score=valid_score,
                feature_importance=feature_importance
            )

        def _predict_impl(self, X: np.ndarray) -> np.ndarray:
            return self._model.predict(X)

        def get_feature_importance(self) -> Optional[Dict[str, float]]:
            if not self._is_trained:
                return None
            importance = {}
            for name, coef in zip(self._feature_names, self._model.coef_):
                importance[name] = float(coef)
            return importance

        def detail(self) -> None:
            super().detail()
            importance = self.get_feature_importance()
            if importance:
                logger.info("Top 10 important features:")
                sorted_features = sorted(
                    importance.items(),
                    key=lambda x: abs(x[1]),
                    reverse=True
                )[:10]
                for name, value in sorted_features:
                    logger.info(f"  {name}: {value:.6f}")

except ImportError:
    logger.warning("sklearn not available, UnifiedLassoModel skipped")


# ==================== LightGBM 实现 ====================
try:
    import lightgbm as lgb

    class UnifiedLightGBMModel(UnifiedBaseModel):
        """统一的LightGBM模型"""

        def __init__(self, config: LightGBMConfig) -> None:
            super().__init__(config)
            self.config: LightGBMConfig = config

        def _build_model(self) -> None:
            return None

        def _prepare_data(
            self,
            dataset: AlphaDataset,
            segment: Segment
        ) -> Tuple[np.ndarray, np.ndarray]:
            df = dataset.fetch_learn(segment)
            df = df.sort(["datetime", "vt_symbol"])

            feature_cols = df.columns[2:-1]
            X = df.select(feature_cols).to_numpy()
            y = np.array(df["label"])

            return X, y

        def _train_impl(
            self,
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_valid: Optional[np.ndarray] = None,
            y_valid: Optional[np.ndarray] = None
        ) -> TrainingResult:
            train_data = lgb.Dataset(X_train, label=y_train)
            valid_sets = [train_data]
            valid_names = ["train"]

            if X_valid is not None and y_valid is not None:
                valid_data = lgb.Dataset(X_valid, label=y_valid)
                valid_sets.append(valid_data)
                valid_names.append("valid")

            callbacks = []
            if self.config.early_stopping_rounds > 0:
                callbacks.append(lgb.early_stopping(self.config.early_stopping_rounds))
            if self.config.log_evaluation_period > 0:
                callbacks.append(lgb.log_evaluation(self.config.log_evaluation_period))

            self._model = lgb.train(
                {
                    "objective": self.config.objective,
                    "learning_rate": self.config.learning_rate,
                    "num_leaves": self.config.num_leaves,
                    "seed": self.config.random_state
                },
                train_data,
                num_boost_round=self.config.num_boost_round,
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=callbacks
            )

            # 计算得分
            train_pred = self._model.predict(X_train)
            train_score = -np.mean((train_pred - y_train) ** 2)
            valid_score = 0.0
            if X_valid is not None:
                valid_pred = self._model.predict(X_valid)
                valid_score = -np.mean((valid_pred - y_valid) ** 2)

            # 特征重要性
            feature_importance = {}
            for name, gain in zip(self._feature_names, self._model.feature_importance("gain")):
                feature_importance[name] = float(gain)

            return TrainingResult(
                model=self._model,
                train_score=train_score,
                valid_score=valid_score,
                feature_importance=feature_importance
            )

        def _predict_impl(self, X: np.ndarray) -> np.ndarray:
            return self._model.predict(X)

        def get_feature_importance(self, importance_type: str = "gain") -> Optional[Dict[str, float]]:
            if not self._is_trained:
                return None
            importance = {}
            for name, gain in zip(self._feature_names, self._model.feature_importance(importance_type)):
                importance[name] = float(gain)
            return importance

except ImportError:
    logger.warning("lightgbm not available, UnifiedLightGBMModel skipped")


# ==================== 模型工厂 ====================
class ModelFactory:
    """模型工厂类，支持无缝切换算法"""

    _model_classes: Dict[ModelType, type] = {}

    @classmethod
    def register_model(cls, model_type: ModelType, model_class: type) -> None:
        """注册模型类型"""
        cls._model_classes[model_type] = model_class

    @classmethod
    def create_model(cls, config: ModelConfig) -> UnifiedBaseModel:
        """创建模型实例"""
        if config.model_type not in cls._model_classes:
            raise ValueError(f"Model type {config.model_type} not registered")

        model_class = cls._model_classes[config.model_type]
        return model_class(config)

    @classmethod
    def list_available_models(cls) -> list[ModelType]:
        """列出可用模型"""
        return list(cls._model_classes.keys())


# 自动注册可用的模型
try:
    ModelFactory.register_model(ModelType.LASSO, UnifiedLassoModel)
except NameError:
    pass

try:
    ModelFactory.register_model(ModelType.LIGHTGBM, UnifiedLightGBMModel)
except NameError:
    pass
