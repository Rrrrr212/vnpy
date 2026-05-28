import time
import traceback
import yaml
import json
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Callable, Union
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum, auto
from datetime import datetime

import polars as pl

from vnpy.alpha.logger import logger
from vnpy.alpha.lab import AlphaLab
from vnpy.alpha.dataset import AlphaDataset, Segment
from vnpy.alpha.model import AlphaModel
from vnpy.alpha.strategy.backtesting import BacktestingEngine
from vnpy.trader.constant import Interval


class TaskStatus(Enum):
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    SKIPPED = auto()


@dataclass
class TaskResult:
    task_name: str
    status: TaskStatus
    output: Any = None
    error: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration: Optional[float] = None


@dataclass
class PipelineConfig:
    name: str = "alpha_pipeline"
    description: str = ""
    version: str = "1.0.0"
    data: Dict[str, Any] = field(default_factory=dict)
    dataset: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    signal: Dict[str, Any] = field(default_factory=dict)
    backtest: Dict[str, Any] = field(default_factory=dict)


class BaseTask(ABC):

    def __init__(self, name: str, config: Dict[str, Any] = None) -> None:
        self.name = name
        self.config = config or {}
        self.status = TaskStatus.PENDING
        self.result: Optional[TaskResult] = None
        self.dependencies: List[str] = []

    def add_dependency(self, task_name: str) -> None:
        self.dependencies.append(task_name)

    @abstractmethod
    def execute(self, context: Dict[str, Any]) -> Any:
        pass

    def run(self, context: Dict[str, Any]) -> TaskResult:
        start_time = datetime.now()
        self.status = TaskStatus.RUNNING

        try:
            output = self.execute(context)
            self.status = TaskStatus.COMPLETED
            end_time = datetime.now()

            result = TaskResult(
                task_name=self.name,
                status=self.status,
                output=output,
                start_time=start_time,
                end_time=end_time,
                duration=(end_time - start_time).total_seconds()
            )
        except Exception as e:
            self.status = TaskStatus.FAILED
            end_time = datetime.now()
            error_msg = f"{type(e).__name__}: {str(e)}"
            tb = traceback.format_exc()

            result = TaskResult(
                task_name=self.name,
                status=self.status,
                error=error_msg,
                start_time=start_time,
                end_time=end_time,
                duration=(end_time - start_time).total_seconds()
            )
            logger.error(f"Task [{self.name}] failed: {error_msg}")
            logger.debug(f"Task [{self.name}] traceback:\n{tb}")

        self.result = result
        return result


class DataLoadTask(BaseTask):

    def __init__(self, lab: AlphaLab, config: Dict[str, Any]) -> None:
        super().__init__("data_load", config)
        self.lab = lab

    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Executing DataLoadTask...")

        vt_symbols = self.config.get("vt_symbols", [])
        if not vt_symbols:
            raise ValueError("vt_symbols is empty in data config")

        interval_str = self.config.get("interval", "d")
        start = self.config.get("start", "2010-01-01")
        end = self.config.get("end", "2024-01-01")
        extended_days = self.config.get("extended_days", 252)

        interval = Interval(interval_str) if isinstance(interval_str, str) else interval_str

        df = self.lab.load_bar_df(
            vt_symbols=vt_symbols,
            interval=interval,
            start=start,
            end=end,
            extended_days=extended_days
        )

        if df is None:
            raise ValueError("Failed to load data: load_bar_df returned None")

        if df.is_empty():
            raise ValueError("Failed to load data: resulting DataFrame is empty")

        row_count = df.height
        symbol_count = df["vt_symbol"].n_unique()
        logger.info(f"DataLoadTask completed: {row_count} rows, {symbol_count} symbols loaded")

        return {
            "dataframe": df,
            "vt_symbols": vt_symbols,
            "interval": interval,
            "start": start,
            "end": end
        }


class DatasetBuildTask(BaseTask):

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__("dataset_build", config)

    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Executing DatasetBuildTask...")

        data_result = context.get("data_load")
        if not data_result:
            raise ValueError("DataLoadTask result not found in context")

        df = data_result["dataframe"]

        train_period = tuple(self.config.get("train_period", ("2010-01-01", "2018-01-01")))
        valid_period = tuple(self.config.get("valid_period", ("2018-01-01", "2020-01-01")))
        test_period = tuple(self.config.get("test_period", ("2020-01-01", "2024-01-01")))

        from vnpy.alpha.dataset.datasets.alpha_158 import Alpha158

        logger.info(f"Building Alpha158 dataset: train={train_period}, valid={valid_period}, test={test_period}")
        dataset = Alpha158(df, train_period, valid_period, test_period)

        logger.info("Preparing dataset features...")
        dataset.prepare_data()

        logger.info("Processing dataset (applying processors)...")
        dataset.process_data()

        feature_count = len(dataset.feature_expressions)
        infer_rows = dataset.infer_df.height
        learn_rows = dataset.learn_df.height
        logger.info(f"DatasetBuildTask completed: {feature_count} features, infer_rows={infer_rows}, learn_rows={learn_rows}")

        return {
            "dataset": dataset,
            "train_period": train_period,
            "valid_period": valid_period,
            "test_period": test_period
        }


class ModelTrainTask(BaseTask):

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__("model_train", config)

    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Executing ModelTrainTask...")

        dataset_result = context.get("dataset_build")
        if not dataset_result:
            raise ValueError("DatasetBuildTask result not found in context")

        dataset = dataset_result["dataset"]

        model_type = self.config.get("model_type", "lasso")
        model_name = self.config.get("model_name", "default_model")

        logger.info(f"Creating model: type={model_type}, name={model_name}")
        model = self._create_model(model_type)

        logger.info("Starting model training...")
        model.fit(dataset)

        logger.info(f"ModelTrainTask completed: model_type={model_type}, model_name={model_name}")

        return {
            "model": model,
            "model_name": model_name,
            "model_type": model_type
        }

    def _create_model(self, model_type: str) -> AlphaModel:
        if model_type == "lasso":
            from vnpy.alpha.model.models.lasso_model import LassoModel
            return LassoModel()
        elif model_type == "lightgbm":
            from vnpy.alpha.model.models.lgb_model import LgbModel
            return LgbModel()
        elif model_type == "mlp":
            from vnpy.alpha.model.models.mlp_model import MlpModel
            return MlpModel(input_size=158)
        else:
            raise ValueError(f"Unknown model type: {model_type}")


class SignalGenerateTask(BaseTask):

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__("signal_generate", config)

    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Executing SignalGenerateTask...")

        dataset_result = context.get("dataset_build")
        model_result = context.get("model_train")

        if not dataset_result or not model_result:
            raise ValueError("Required tasks not found in context")

        dataset = dataset_result["dataset"]
        model = model_result["model"]
        segment_str = self.config.get("segment", "test")
        segment = Segment[segment_str.upper()]

        logger.info(f"Generating predictions for segment: {segment_str}")
        predictions = model.predict(dataset, segment)

        nan_count = sum(1 for p in predictions if p != p)
        inf_count = sum(1 for p in predictions if abs(p) == float("inf"))
        logger.info(f"SignalGenerateTask: {len(predictions)} predictions, nan={nan_count}, inf={inf_count}")

        df = dataset.fetch_infer(segment)
        df = df.sort(["datetime", "vt_symbol"])

        signal_df = df.select(["datetime", "vt_symbol"]).with_columns(
            pl.Series("signal", predictions)
        )

        logger.info(f"SignalGenerateTask completed: {signal_df.height} signals generated")

        return {
            "signal": signal_df,
            "segment": segment
        }


class BacktestTask(BaseTask):

    def __init__(self, lab: AlphaLab, config: Dict[str, Any]) -> None:
        super().__init__("backtest", config)
        self.lab = lab

    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Executing BacktestTask...")

        data_result = context.get("data_load")
        signal_result = context.get("signal_generate")

        if not data_result or not signal_result:
            raise ValueError("Required tasks not found in context")

        vt_symbols = data_result["vt_symbols"]
        interval = data_result["interval"]
        signal_df = signal_result["signal"]

        engine = BacktestingEngine(self.lab)

        start_str = self.config.get("start")
        end_str = self.config.get("end")
        capital = self.config.get("capital", 1000000)
        risk_free = self.config.get("risk_free", 0)
        annual_days = self.config.get("annual_days", 240)

        strategy_class = self.config.get("strategy_class")
        strategy_setting = self.config.get("strategy_setting", {})

        if not strategy_class:
            raise ValueError("strategy_class not specified in config")

        if not start_str or not end_str:
            raise ValueError("backtest start/end dates not specified in config")

        start = datetime.strptime(start_str, "%Y-%m-%d")
        end = datetime.strptime(end_str, "%Y-%m-%d")

        engine.set_parameters(
            vt_symbols=vt_symbols,
            interval=interval,
            start=start,
            end=end,
            capital=capital,
            risk_free=risk_free,
            annual_days=annual_days
        )

        engine.add_strategy(strategy_class, strategy_setting, signal_df)

        logger.info("Loading backtest data...")
        engine.load_data()

        logger.info("Running backtesting...")
        engine.run_backtesting()

        daily_df = engine.calculate_result()
        statistics = engine.calculate_statistics()

        logger.info("BacktestTask completed")

        return {
            "engine": engine,
            "daily_df": daily_df,
            "statistics": statistics
        }


class AlphaPipeline:

    def __init__(self, name: str = "alpha_pipeline") -> None:
        self.name = name
        self.tasks: Dict[str, BaseTask] = {}
        self.task_order: List[str] = []
        self.context: Dict[str, Any] = {}
        self.results: Dict[str, TaskResult] = {}
        self.config: Optional[PipelineConfig] = None

    def add_task(self, task: BaseTask, order: int = None) -> None:
        self.tasks[task.name] = task
        if order is not None:
            while len(self.task_order) <= order:
                self.task_order.append("")
            self.task_order[order] = task.name
        else:
            self.task_order.append(task.name)

    def set_config(self, config: PipelineConfig) -> None:
        self.config = config

    def load_config_from_yaml(self, path: str) -> PipelineConfig:
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)

        self.config = PipelineConfig(**config_dict)
        return self.config

    def save_config_to_yaml(self, path: str) -> None:
        if not self.config:
            raise ValueError("No config to save")

        config_dict = {
            "name": self.config.name,
            "description": self.config.description,
            "version": self.config.version,
            "data": self.config.data,
            "dataset": self.config.dataset,
            "model": self.config.model,
            "signal": self.config.signal,
            "backtest": self.config.backtest
        }

        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)

    def build_from_config(self, lab: AlphaLab, config: PipelineConfig) -> None:
        self.config = config

        data_task = DataLoadTask(lab, config.data)
        self.add_task(data_task, 0)

        dataset_task = DatasetBuildTask(config.dataset)
        dataset_task.add_dependency("data_load")
        self.add_task(dataset_task, 1)

        model_task = ModelTrainTask(config.model)
        model_task.add_dependency("dataset_build")
        self.add_task(model_task, 2)

        signal_task = SignalGenerateTask(config.signal)
        signal_task.add_dependency("dataset_build")
        signal_task.add_dependency("model_train")
        self.add_task(signal_task, 3)

        backtest_task = BacktestTask(lab, config.backtest)
        backtest_task.add_dependency("data_load")
        backtest_task.add_dependency("signal_generate")
        self.add_task(backtest_task, 4)

    def run(self) -> Dict[str, TaskResult]:
        logger.info(f"Starting pipeline: {self.name}")
        start_time = time.time()

        for task_name in self.task_order:
            if not task_name:
                continue

            task = self.tasks[task_name]

            dep_failed = False
            for dep_name in task.dependencies:
                if dep_name not in self.results:
                    error_msg = f"Dependency [{dep_name}] not completed before [{task_name}]"
                    logger.error(error_msg)
                    task.status = TaskStatus.SKIPPED
                    task.result = TaskResult(
                        task_name=task_name,
                        status=TaskStatus.SKIPPED,
                        error=error_msg
                    )
                    self.results[task_name] = task.result
                    dep_failed = True
                    break

                if self.results[dep_name].status == TaskStatus.FAILED:
                    logger.warning(f"Skipping [{task_name}] due to failed dependency [{dep_name}]")
                    task.status = TaskStatus.SKIPPED
                    task.result = TaskResult(
                        task_name=task_name,
                        status=TaskStatus.SKIPPED,
                        error=f"Dependency [{dep_name}] failed"
                    )
                    self.results[task_name] = task.result
                    dep_failed = True
                    break

            if dep_failed:
                continue

            logger.info(f"Running task: [{task_name}]")
            result = task.run(self.context)
            self.results[task_name] = result

            if result.output:
                self.context[task_name] = result.output

            if result.status == TaskStatus.FAILED:
                logger.error(f"Pipeline stopped due to failed task: [{task_name}] - {result.error}")
                break

        end_time = time.time()
        logger.info(f"Pipeline [{self.name}] completed in {end_time - start_time:.2f}s")

        return self.results

    def get_summary(self) -> Dict[str, Any]:
        summary = {
            "pipeline_name": self.name,
            "total_tasks": len(self.tasks),
            "completed_tasks": 0,
            "failed_tasks": 0,
            "skipped_tasks": 0,
            "total_duration": 0.0,
            "tasks": {}
        }

        for name, result in self.results.items():
            summary["tasks"][name] = {
                "status": result.status.name,
                "duration": result.duration,
                "error": result.error
            }

            if result.status == TaskStatus.COMPLETED:
                summary["completed_tasks"] += 1
            elif result.status == TaskStatus.FAILED:
                summary["failed_tasks"] += 1
            elif result.status == TaskStatus.SKIPPED:
                summary["skipped_tasks"] += 1

            if result.duration:
                summary["total_duration"] += result.duration

        return summary


def create_sample_config() -> PipelineConfig:
    return PipelineConfig(
        name="sample_alpha_pipeline",
        description="示例Alpha投研流水线",
        version="1.0.0",
        data={
            "vt_symbols": [],
            "interval": "d",
            "start": "2010-01-01",
            "end": "2024-01-01",
            "extended_days": 252
        },
        dataset={
            "train_period": ("2010-01-01", "2018-01-01"),
            "valid_period": ("2018-01-01", "2020-01-01"),
            "test_period": ("2020-01-01", "2024-01-01")
        },
        model={
            "model_type": "lasso",
            "model_name": "my_model"
        },
        signal={
            "segment": "test"
        },
        backtest={
            "start": "2020-01-01",
            "end": "2024-01-01",
            "capital": 1000000,
            "risk_free": 0,
            "annual_days": 240
        }
    )
