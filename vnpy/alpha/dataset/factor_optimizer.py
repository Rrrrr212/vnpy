import time
import polars as pl
from typing import Dict, List, Tuple, Any, Union
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, auto
from vnpy.alpha.logger import logger


class FactorType(Enum):
    """因子类型枚举"""
    PRICE = auto()
    VOLUME = auto()
    TECHNICAL = auto()
    CUSTOM = auto()


@dataclass
class FactorDependency:
    """因子依赖关系"""
    name: str
    dependencies: List[str]
    compute_func: Any


class FactorCalculator:
    """优化的因子计算器"""

    def __init__(self, df: pl.DataFrame) -> None:
        self.df = df
        self.cache: Dict[str, pl.Series] = {}
        self.factor_defs: Dict[str, FactorDependency] = {}
        self.feature_groups: Dict[str, List[str]] = defaultdict(list)

        # 预定义常用窗口大小
        self.windows: List[int] = [5, 10, 20, 30, 60]

    def register_factor(
        self,
        name: str,
        dependencies: List[str],
        compute_func: Any,
        group: str = "default"
    ) -> None:
        """注册因子定义"""
        self.factor_defs[name] = FactorDependency(name, dependencies, compute_func)
        self.feature_groups[group].append(name)

    def compute_factor(self, name: str) -> pl.Series:
        """计算单个因子（带缓存）"""
        if name in self.cache:
            return self.cache[name]

        if name not in self.factor_defs:
            if name in self.df.columns:
                return self.df[name]
            raise ValueError(f"Factor {name} not found")

        dep = self.factor_defs[name]

        # 先计算依赖
        for dep_name in dep.dependencies:
            self.compute_factor(dep_name)

        # 计算当前因子
        start = time.time()
        result = dep.compute_func(self.df, self.cache)
        end = time.time()

        self.cache[name] = result
        logger.info(f"Factor {name} computed in {end - start:.3f}s")
        return result

    def compute_batch_factors(self, factor_names: List[str]) -> pl.DataFrame:
        """批量计算因子"""
        # 拓扑排序确定计算顺序
        compute_order = self._topological_sort(factor_names)

        # 逐个计算
        for name in compute_order:
            self.compute_factor(name)

        # 返回结果DataFrame
        result_df = self.df.clone()
        for name in factor_names:
            result_df = result_df.with_columns(self.cache[name].alias(name))

        return result_df

    def _topological_sort(self, factor_names: List[str]) -> List[str]:
        """拓扑排序确定计算顺序"""
        visited = set()
        order = []

        def dfs(name: str) -> None:
            if name in visited:
                return
            visited.add(name)

            if name in self.factor_defs:
                for dep in self.factor_defs[name].dependencies:
                    dfs(dep)

            order.append(name)

        for name in factor_names:
            dfs(name)

        return order

    def register_alpha158_factors(self) -> None:
        """注册Alpha158因子集合（优化版本）"""
        df = self.df

        # 注册基础价格字段
        for field in ["open", "high", "low", "close", "volume", "vwap"]:
            self.register_factor(
                field, [], lambda df, cache: df[field], group="basic"
            )

        # 注册中间依赖计算
        self.register_factor(
            "ts_delay_close_1", ["close"],
            lambda df, cache: cache["close"].shift(1), group="helper"
        )

        self.register_factor(
            "ts_delay_volume_1", ["volume"],
            lambda df, cache: cache["volume"].shift(1), group="helper"
        )

        # K线形态因子
        self.register_factor(
            "kmid", ["close", "open"],
            lambda df, cache: (cache["close"] - cache["open"]) / cache["open"], group="kline"
        )

        self.register_factor(
            "klen", ["high", "low", "open"],
            lambda df, cache: (cache["high"] - cache["low"]) / cache["open"], group="kline"
        )

        self.register_factor(
            "kmid_2", ["close", "open", "high", "low"],
            lambda df, cache: (cache["close"] - cache["open"]) / (cache["high"] - cache["low"] + 1e-12), group="kline"
        )

        # 价格比例因子（批量注册）
        for field in ["open", "high", "low", "vwap"]:
            self.register_factor(
                f"{field}_0", [field, "close"],
                lambda df, cache, f=field: cache[f] / cache["close"], group="price_ratio"
            )

        # 向量化窗口计算
        for w in self.windows:
            # 注册窗口移动均值
            self.register_factor(
                f"ts_mean_close_{w}", ["close"],
                lambda df, cache, window=w: cache["close"].rolling_mean(window), group="helper"
            )

            # 注册窗口标准差
            self.register_factor(
                f"ts_std_close_{w}", ["close"],
                lambda df, cache, window=w: cache["close"].rolling_std(window), group="helper"
            )

            # 注册窗口最小值
            self.register_factor(
                f"ts_min_low_{w}", ["low"],
                lambda df, cache, window=w: cache["low"].rolling_min(window), group="helper"
            )

            # 注册窗口最大值
            self.register_factor(
                f"ts_max_high_{w}", ["high"],
                lambda df, cache, window=w: cache["high"].rolling_max(window), group="helper"
            )

            # 注册窗口延迟
            self.register_factor(
                f"ts_delay_close_{w}", ["close"],
                lambda df, cache, window=w: cache["close"].shift(window), group="helper"
            )

            # 注册窗口斜率
            self.register_factor(
                f"ts_slope_close_{w}", ["close"],
                lambda df, cache, window=w: self._compute_slope(cache["close"], window), group="helper"
            )

            # ROC因子
            self.register_factor(
                f"roc_{w}", [f"ts_delay_close_{w}", "close"],
                lambda df, cache, window=w: cache[f"ts_delay_close_{window}"] / cache["close"], group="time_series"
            )

            # MA因子
            self.register_factor(
                f"ma_{w}", [f"ts_mean_close_{w}", "close"],
                lambda df, cache, window=w: cache[f"ts_mean_close_{window}"] / cache["close"], group="time_series"
            )

            # STD因子
            self.register_factor(
                f"std_{w}", [f"ts_std_close_{w}", "close"],
                lambda df, cache, window=w: cache[f"ts_std_close_{window}"] / cache["close"], group="time_series"
            )

            # Beta因子
            self.register_factor(
                f"beta_{w}", [f"ts_slope_close_{w}", "close"],
                lambda df, cache, window=w: cache[f"ts_slope_close_{window}"] / cache["close"], group="time_series"
            )

            # RSV因子
            self.register_factor(
                f"rsv_{w}", ["close", f"ts_min_low_{w}", f"ts_max_high_{w}"],
                lambda df, cache, window=w: (
                    (cache["close"] - cache[f"ts_min_low_{window}"]) /
                    (cache[f"ts_max_high_{window}"] - cache[f"ts_min_low_{window}"] + 1e-12)
                ), group="time_series"
            )

            # Max/Min因子
            self.register_factor(
                f"max_{w}", [f"ts_max_high_{w}", "close"],
                lambda df, cache, window=w: cache[f"ts_max_high_{window}"] / cache["close"], group="time_series"
            )

            self.register_factor(
                f"min_{w}", [f"ts_min_low_{w}", "close"],
                lambda df, cache, window=w: cache[f"ts_min_low_{window}"] / cache["close"], group="time_series"
            )

        logger.info("Alpha158 factors registered successfully")

    def _compute_slope(self, series: pl.Series, window: int) -> pl.Series:
        """计算滚动斜率"""
        # 使用Polars的rolling_apply或向量化方法
        n = len(series)
        slopes = []

        for i in range(n):
            if i < window - 1:
                slopes.append(None)
            else:
                window_data = series[i - window + 1:i + 1]
                x = list(range(window))
                y = window_data.to_list()
                slope = self._linear_regression_slope(x, y)
                slopes.append(slope)

        return pl.Series(values=slopes, dtype=pl.Float64)

    def _linear_regression_slope(self, x: List[float], y: List[float]) -> float:
        """简单线性回归计算斜率"""
        n = len(x)
        if n < 2:
            return 0.0

        sum_x = sum(x)
        sum_y = sum(y)
        sum_xy = sum(xi * yi for xi, yi in zip(x, y))
        sum_x2 = sum(xi * xi for xi in x)

        denominator = n * sum_x2 - sum_x * sum_x
        if denominator == 0:
            return 0.0

        slope = (n * sum_xy - sum_x * sum_y) / denominator
        return slope


class OptimizedAlpha158:
    """优化后的Alpha158因子集"""

    def __init__(
        self,
        df: pl.DataFrame,
        train_period: Tuple[str, str],
        valid_period: Tuple[str, str],
        test_period: Tuple[str, str]
    ) -> None:
        self.df = df
        self.train_period = train_period
        self.valid_period = valid_period
        self.test_period = test_period

        self.calculator = FactorCalculator(df)
        self.calculator.register_alpha158_factors()

        self.result_df: pl.DataFrame = None

    def compute_all_factors(self) -> pl.DataFrame:
        """计算所有因子"""
        logger.info("Starting optimized factor computation...")
        start = time.time()

        # 获取所有需要计算的因子
        all_factors = []
        for group, factors in self.calculator.feature_groups.items():
            if group not in ["basic", "helper"]:
                all_factors.extend(factors)

        # 批量计算
        self.result_df = self.calculator.compute_batch_factors(all_factors)

        end = time.time()
        logger.info(f"All factors computed in {end - start:.3f}s")

        return self.result_df

    def get_factor_names(self) -> List[str]:
        """获取所有因子名称"""
        names = []
        for group, factors in self.calculator.feature_groups.items():
            if group not in ["basic", "helper"]:
                names.extend(factors)
        return names
