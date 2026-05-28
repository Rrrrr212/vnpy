import time
import yaml
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from enum import Enum, auto
from datetime import datetime

import numpy as np
import polars as pl

from vnpy.alpha.logger import logger
from vnpy.alpha.lab import AlphaLab
from vnpy.alpha.dataset import Segment
from vnpy.alpha.model import AlphaModel
from vnpy.alpha.strategy.backtesting import BacktestingEngine
from vnpy.trader.constant import Interval


def _debug_report(hypothesis_id: str, location: str, msg: str, data: dict) -> None:
    try:
        import json
        import urllib.request

        env_path = ".dbg/quant-pipeline-bugs.env"
        url = "http://127.0.0.1:7777/event"
        session_id = "quant-pipeline-bugs"

        try:
            with open(env_path, encoding="utf-8") as f:
                content = f.read().splitlines()
            for line in content:
                if line.startswith("DEBUG_SERVER_URL="):
                    url = line.split("=", 1)[1]
                elif line.startswith("DEBUG_SESSION_ID="):
                    session_id = line.split("=", 1)[1]
        except OSError:
            pass

        payload = {
            "sessionId": session_id,
            "runId": "pre-fix",
            "hypothesisId": hypothesis_id,
            "location": location,
            "msg": msg,
            "data": data,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(request, timeout=0.2).read()
    except Exception:
        return


class TaskStatus(Enum):
    """任务状态"""
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    SKIPPED = auto()


@dataclass
class TaskResult:
    """任务结果"""
    task_name: str
    status: TaskStatus
    output: Any = None
    error: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration: Optional[float] = None


@dataclass
class PipelineConfig:
    """流水线配置"""
    name: str = "alpha_pipeline"
    description: str = ""
    version: str = "1.0.0"
    data: Dict[str, Any] = field(default_factory=dict)
    dataset: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    signal: Dict[str, Any] = field(default_factory=dict)
    backtest: Dict[str, Any] = field(default_factory=dict)


class BaseTask(ABC):
    """任务基类"""

    def __init__(self, name: str, config: Dict[str, Any] | None = None) -> None:
        self.name = name
        self.config = config or {}
        self.status = TaskStatus.PENDING
        self.result: Optional[TaskResult] = None
        self.dependencies: List[str] = []

    def add_dependency(self, task_name: str) -> None:
        """添加依赖任务"""
        self.dependencies.append(task_name)

    @abstractmethod
    def execute(self, context: Dict[str, Any]) -> Any:
        """执行任务"""
        pass

    def run(self, context: Dict[str, Any]) -> TaskResult:
        """运行任务（带状态管理）"""
        start_time = datetime.now()
        self.status = TaskStatus.RUNNING

        _debug_report(
            "D",
            "vnpy/alpha/workflow/pipeline.py:91",
            "[DEBUG] task start",
            {
                "task": self.name,
                "dependencies": list(self.dependencies),
                "context_keys": sorted(context.keys()),
            },
        )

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
                duration=(end_time - start_time).total_seconds(),
            )
            _debug_report(
                "D",
                "vnpy/alpha/workflow/pipeline.py:110",
                "[DEBUG] task success",
                {
                    "task": self.name,
                    "status": self.status.name,
                    "duration": result.duration,
                    "output_keys": sorted(output.keys()) if isinstance(output, dict) else [],
                },
            )
        except Exception as exc:
            self.status = TaskStatus.FAILED
            end_time = datetime.now()
            error_msg = f"{type(exc).__name__}: {exc}"
            result = TaskResult(
                task_name=self.name,
                status=self.status,
                error=error_msg,
                start_time=start_time,
                end_time=end_time,
                duration=(end_time - start_time).total_seconds(),
            )
            logger.exception(f"Task {self.name} failed: {error_msg}")
            _debug_report(
                "D",
                "vnpy/alpha/workflow/pipeline.py:131",
                "[DEBUG] task failed",
                {
                    "task": self.name,
                    "status": self.status.name,
                    "error": error_msg,
                },
            )

        self.result = result
        return result


class DataLoadTask(BaseTask):
    """数据加载任务"""

    def __init__(self, lab: AlphaLab, config: Dict[str, Any]) -> None:
        super().__init__("data_load", config)
        self.lab = lab

    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Executing DataLoadTask...")

        vt_symbols = self.config.get("vt_symbols", [])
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
            extended_days=extended_days,
        )

        if df is None or df.is_empty():
            raise ValueError(f"Failed to load data for vt_symbols={vt_symbols}")

        _debug_report(
            "E",
            "vnpy/alpha/workflow/pipeline.py:182",
            "[DEBUG] data loaded",
            {
                "vt_symbol_count": len(vt_symbols),
                "rows": df.height,
                "columns": df.width,
                "start": start,
                "end": end,
            },
        )

        return {
            "dataframe": df,
            "vt_symbols": vt_symbols,
            "interval": interval,
            "start": start,
            "end": end,
        }


class DatasetBuildTask(BaseTask):
    """数据集构建任务"""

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

        dataset = Alpha158(df, train_period, valid_period, test_period)
        dataset.prepare_data()
        dataset.process_data()

        train_df = dataset.fetch_learn(Segment.TRAIN)
        valid_df = dataset.fetch_learn(Segment.VALID)
        test_df = dataset.fetch_infer(Segment.TEST)
        if train_df.is_empty():
            raise ValueError("DatasetBuildTask produced empty training data")

        _debug_report(
            "A",
            "vnpy/alpha/workflow/pipeline.py:229",
            "[DEBUG] dataset built",
            {
                "train_rows": train_df.height,
                "valid_rows": valid_df.height,
                "test_rows": test_df.height,
                "feature_count": max(train_df.width - 3, 0),
            },
        )

        return {
            "dataset": dataset,
            "train_period": train_period,
            "valid_period": valid_period,
            "test_period": test_period,
        }


class ModelTrainTask(BaseTask):
    """模型训练任务"""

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

        train_df = dataset.fetch_learn(Segment.TRAIN)
        valid_df = dataset.fetch_learn(Segment.VALID)
        _debug_report(
            "B",
            "vnpy/alpha/workflow/pipeline.py:267",
            "[DEBUG] model training start",
            {
                "model_type": model_type,
                "train_rows": train_df.height,
                "valid_rows": valid_df.height,
                "feature_count": max(train_df.width - 3, 0),
            },
        )

        model = self._create_model(model_type)
        model.fit(dataset)

        return {
            "model": model,
            "model_name": model_name,
            "model_type": model_type,
        }

    def _create_model(self, model_type: str) -> AlphaModel:
        """根据类型创建模型"""
        if model_type == "lasso":
            from vnpy.alpha.model.models.lasso_model import LassoModel

            return LassoModel(
                alpha=self.config.get("alpha", 0.0005),
                max_iter=self.config.get("max_iter", 5000),
                fit_intercept=self.config.get("fit_intercept", False),
                tol=self.config.get("tol", 1e-4),
                random_state=self.config.get("random_state"),
            )

        if model_type == "lightgbm":
            from vnpy.alpha.model.models.lgb_model import LgbModel

            return LgbModel(
                learning_rate=self.config.get("learning_rate", 0.05),
                num_leaves=self.config.get("num_leaves", 31),
                num_boost_round=self.config.get("num_boost_round", 300),
                early_stopping_rounds=self.config.get("early_stopping_rounds", 50),
                log_evaluation_period=self.config.get("log_evaluation_period", 20),
                min_data_in_leaf=self.config.get("min_data_in_leaf", 20),
                feature_fraction=self.config.get("feature_fraction", 0.9),
                bagging_fraction=self.config.get("bagging_fraction", 0.8),
                bagging_freq=self.config.get("bagging_freq", 1),
                lambda_l2=self.config.get("lambda_l2", 1.0),
                seed=self.config.get("seed"),
            )

        if model_type == "mlp":
            from vnpy.alpha.model.models.mlp_model import MlpModel

            hidden_sizes = tuple(self.config.get("hidden_sizes", (256, 128)))
            return MlpModel(
                input_size=self.config.get("input_size"),
                hidden_sizes=hidden_sizes,
                lr=self.config.get("lr", 0.001),
                n_epochs=self.config.get("n_epochs", 200),
                batch_size=self.config.get("batch_size", 1024),
                early_stop_rounds=self.config.get("early_stop_rounds", 20),
                eval_steps=self.config.get("eval_steps", 5),
                dropout=self.config.get("dropout", 0.1),
                weight_decay=self.config.get("weight_decay", 1e-4),
                gradient_clip=self.config.get("gradient_clip", 5.0),
                device=self.config.get("device", "cpu"),
                seed=self.config.get("seed", 42),
            )

        raise ValueError(f"Unknown model type: {model_type}")


class SignalGenerateTask(BaseTask):
    """信号生成任务"""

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

        try:
            segment = Segment[segment_str.upper()]
        except KeyError as exc:
            raise ValueError(f"Unknown segment: {segment_str}") from exc

        df = dataset.fetch_infer(segment).sort(["datetime", "vt_symbol"])
        predictions = np.asarray(model.predict(dataset, segment), dtype=np.float64)
        if len(predictions) != df.height:
            raise ValueError(
                f"Prediction length mismatch: predictions={len(predictions)}, rows={df.height}"
            )

        invalid_mask = ~np.isfinite(predictions)
        if invalid_mask.any():
            logger.warning(f"SignalGenerateTask detected {int(invalid_mask.sum())} invalid predictions, replaced with 0")
            predictions = np.nan_to_num(predictions, nan=0.0, posinf=0.0, neginf=0.0)

        _debug_report(
            "D",
            "vnpy/alpha/workflow/pipeline.py:368",
            "[DEBUG] signal generated",
            {
                "segment": segment.name,
                "input_rows": df.height,
                "prediction_count": len(predictions),
                "prediction_nan_count": int((~np.isfinite(predictions)).sum()),
            },
        )

        signal_df = df.select(["datetime", "vt_symbol"]).with_columns(pl.Series("signal", predictions))
        return {
            "signal": signal_df,
            "segment": segment,
        }


class BacktestTask(BaseTask):
    """回测任务"""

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

        start = datetime.strptime(start_str, "%Y-%m-%d")
        end = datetime.strptime(end_str, "%Y-%m-%d")

        engine.set_parameters(
            vt_symbols=vt_symbols,
            interval=interval,
            start=start,
            end=end,
            capital=capital,
            risk_free=risk_free,
            annual_days=annual_days,
        )
        engine.add_strategy(strategy_class, strategy_setting, signal_df)
        engine.load_data()
        engine.run_backtesting()

        daily_df = engine.calculate_result()
        statistics = engine.calculate_statistics()
        return {
            "engine": engine,
            "daily_df": daily_df,
            "statistics": statistics,
        }


class AlphaPipeline:
    """Alpha投研流水线"""

    def __init__(self, name: str = "alpha_pipeline") -> None:
        self.name = name
        self.tasks: Dict[str, BaseTask] = {}
        self.task_order: List[str] = []
        self.context: Dict[str, Any] = {}
        self.results: Dict[str, TaskResult] = {}
        self.config: Optional[PipelineConfig] = None

    def add_task(self, task: BaseTask, order: int | None = None) -> None:
        """添加任务"""
        self.tasks[task.name] = task
        if order is not None:
            while len(self.task_order) <= order:
                self.task_order.append("")
            self.task_order[order] = task.name
        else:
            self.task_order.append(task.name)

    def set_config(self, config: PipelineConfig) -> None:
        """设置配置"""
        self.config = config

    def load_config_from_yaml(self, path: str) -> PipelineConfig:
        """从YAML文件加载配置"""
        with open(path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)

        self.config = PipelineConfig(**config_dict)
        return self.config

    def save_config_to_yaml(self, path: str) -> None:
        """保存配置到YAML文件"""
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
            "backtest": self.config.backtest,
        }

        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)

    def build_from_config(self, lab: AlphaLab, config: PipelineConfig) -> None:
        """从配置构建流水线"""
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
        """运行流水线"""
        logger.info(f"Starting pipeline: {self.name}")
        start_time = time.time()

        for task_name in self.task_order:
            if not task_name:
                continue

            task = self.tasks[task_name]
            failed_dependencies = [
                dep_name for dep_name in task.dependencies
                if dep_name not in self.results or self.results[dep_name].status == TaskStatus.FAILED
            ]
            skipped_dependencies = [
                dep_name for dep_name in task.dependencies
                if dep_name in self.results and self.results[dep_name].status == TaskStatus.SKIPPED
            ]

            if failed_dependencies or skipped_dependencies:
                reason = failed_dependencies or skipped_dependencies
                logger.warning(f"Skipping {task_name} due to unmet dependencies: {reason}")
                task.status = TaskStatus.SKIPPED
                result = TaskResult(
                    task_name=task_name,
                    status=TaskStatus.SKIPPED,
                    error=f"Skipped due to dependencies: {reason}",
                )
                task.result = result
                self.results[task_name] = result
                continue

            result = task.run(self.context)
            self.results[task_name] = result

            if result.output:
                self.context[task_name] = result.output

            if result.status == TaskStatus.FAILED:
                logger.error(f"Pipeline stopped due to failed task: {task_name}")
                break

        end_time = time.time()
        logger.info(f"Pipeline completed in {end_time - start_time:.2f}s")
        return self.results

    def get_summary(self) -> Dict[str, Any]:
        """获取执行摘要"""
        summary = {
            "pipeline_name": self.name,
            "total_tasks": len(self.tasks),
            "completed_tasks": 0,
            "failed_tasks": 0,
            "skipped_tasks": 0,
            "total_duration": 0.0,
            "tasks": {},
        }

        for name, result in self.results.items():
            summary["tasks"][name] = {
                "status": result.status.name,
                "duration": result.duration,
                "error": result.error,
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
    """创建示例配置"""
    return PipelineConfig(
        name="sample_alpha_pipeline",
        description="示例Alpha投研流水线",
        version="1.0.0",
        data={
            "vt_symbols": [],
            "interval": "d",
            "start": "2010-01-01",
            "end": "2024-01-01",
            "extended_days": 252,
        },
        dataset={
            "train_period": ("2010-01-01", "2018-01-01"),
            "valid_period": ("2018-01-01", "2020-01-01"),
            "test_period": ("2020-01-01", "2024-01-01"),
        },
        model={
            "model_type": "lasso",
            "model_name": "my_model",
            "alpha": 0.0005,
            "max_iter": 5000,
        },
        signal={
            "segment": "test",
        },
        backtest={
            "start": "2020-01-01",
            "end": "2024-01-01",
            "capital": 1000000,
            "risk_free": 0,
            "annual_days": 240,
        },
    )
