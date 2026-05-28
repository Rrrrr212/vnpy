"""
代码重构完整示例
展示如何使用优化后的三个模块：
1. 因子计算优化
2. 统一模型接口
3. 流程编排
"""

import sys
from pathlib import Path
from datetime import datetime

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))


def example_1_factor_optimization():
    """示例1：因子计算性能优化"""
    print("\n" + "="*80)
    print("示例1：因子计算性能优化")
    print("="*80)

    import polars as pl
    import numpy as np
    from vnpy.alpha.logger import logger

    # 创建模拟数据
    np.random.seed(42)
    n = 1000
    dates = [datetime(2020, 1, 1) + timedelta(days=i) for i in range(n)]

    # 创建模拟数据
    data = {
        "datetime": dates,
        "vt_symbol": ["000001.SZ"] * n,
        "open": np.cumprod(1 + np.random.normal(0, 0.02, n)),
        "high": np.cumprod(1 + np.random.normal(0, 0.02, n)) * 1.01,
        "low": np.cumprod(1 + np.random.normal(0, 0.02, n)) * 0.99,
        "close": np.cumprod(1 + np.random.normal(0, 0.02, n)),
        "volume": np.random.randint(1000000, 10000000, n),
        "turnover": np.random.randint(10000000, 100000000, n)
    }

    data["vwap"] = data["turnover"] / data["volume"]

    df = pl.DataFrame(data)

    # 使用优化后的因子计算器
    from vnpy.alpha.dataset.factor_optimizer import FactorCalculator, OptimizedAlpha158

    print("\n初始化因子计算器...")
    calculator = FactorCalculator(df)
    calculator.register_alpha158_factors()

    print("\n计算单个因子...")
    kmid = calculator.compute_factor("kmid")
    print(f"kmid因子计算完成，长度: {len(kmid)}")

    print("\n批量计算一组因子...")
    factors_to_compute = ["kmid", "klen", "kmid_2", "roc_5", "ma_10", "std_20"]
    result_df = calculator.compute_batch_factors(factors_to_compute)
    print(f"批量计算完成，结果DataFrame形状: {result_df.shape}")
    print(f"计算的因子列: {[col for col in result_df.columns if col not in df.columns]}")

    print("\n使用OptimizedAlpha158...")
    optimized = OptimizedAlpha158(
        df=df,
        train_period=("2020-01-01", "2022-01-01"),
        valid_period=("2022-01-01", "2023-01-01"),
        test_period=("2023-01-01", "2024-01-01")
    )

    # 获取所有因子名称
    factor_names = optimized.get_factor_names()
    print(f"Alpha158因子总数: {len(factor_names)}")
    print(f"前10个因子: {factor_names[:10]}")

    print("\n因子优化示例完成！")


def example_2_unified_model():
    """示例2：统一模型训练接口"""
    print("\n" + "="*80)
    print("示例2：统一模型训练接口")
    print("="*80)

    from vnpy.alpha.logger import logger

    try:
        # 使用统一的模型接口
        from vnpy.alpha.model.unified_model import (
            ModelFactory, ModelType,
            LassoConfig, LightGBMConfig,
            TrainingResult
        )

        # 列出可用模型
        available_models = ModelFactory.list_available_models()
        print(f"可用模型类型: {available_models}")

        # 配置Lasso模型
        print("\n配置Lasso模型...")
        lasso_config = LassoConfig(
            name="lasso_model_v1",
            alpha=0.0001,
            max_iter=2000,
            random_state=42
        )

        print(f"Lasso配置: {lasso_config}")

        # 配置LightGBM模型
        print("\n配置LightGBM模型...")
        lgb_config = LightGBMConfig(
            name="lgb_model_v1",
            learning_rate=0.05,
            num_leaves=31,
            num_boost_round=500,
            early_stopping_rounds=50,
            random_state=42
        )

        print(f"LightGBM配置: {lgb_config}")

        print("\n统一模型接口示例完成！")
        print("注意：完整训练需要实际的AlphaDataset数据")

    except ImportError as e:
        print(f"某些依赖库未安装: {e}")


def example_3_workflow_pipeline():
    """示例3：投研流程编排"""
    print("\n" + "="*80)
    print("示例3：投研流程编排")
    print("="*80)

    from vnpy.alpha.logger import logger
    from vnpy.alpha.workflow.pipeline import (
        AlphaPipeline, PipelineConfig,
        create_sample_config
    )

    # 创建示例配置
    print("\n创建示例配置...")
    config = create_sample_config()
    print(f"流水线名称: {config.name}")
    print(f"描述: {config.description}")

    # 展示配置结构
    print("\n配置结构:")
    print(f"  数据配置: {list(config.data.keys())}")
    print(f"  数据集配置: {list(config.dataset.keys())}")
    print(f"  模型配置: {list(config.model.keys())}")
    print(f"  信号配置: {list(config.signal.keys())}")
    print(f"  回测配置: {list(config.backtest.keys())}")

    # 保存和加载配置示例
    import tempfile
    config_file = Path(tempfile.mkdtemp()) / "pipeline_config.yaml"

    print(f"\n保存配置到: {config_file}")
    pipeline = AlphaPipeline("sample_pipeline")
    pipeline.set_config(config)
    pipeline.save_config_to_yaml(str(config_file))

    print(f"从文件加载配置...")
    loaded_config = pipeline.load_config_from_yaml(str(config_file))
    print(f"加载的配置名称: {loaded_config.name}")

    # 清理临时文件
    config_file.unlink()
    config_file.parent.rmdir()

    print("\n流程编排示例完成！")
    print("完整流水线执行需要:")
    print("  1. AlphaLab实例")
    print("  2. 实际的市场数据")
    print("  3. 策略类实现")


def example_4_complete_workflow():
    """示例4：完整的流程演示（伪代码，展示架构）"""
    print("\n" + "="*80)
    print("示例4：完整投研流程架构演示")
    print("="*80)

    print("""
完整投研流程架构：

┌─────────────────────────────────────────────────────────────┐
│                    AlphaPipeline 流水线                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │  DataLoad    │───▶│ DatasetBuild │───▶│  ModelTrain  │   │
│  │   Task       │    │    Task      │    │    Task      │   │
│  └──────────────┘    └──────────────┘    └──────────────┘   │
│         │                  │                  │             │
│         ▼                  ▼                  ▼             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              SignalGenerate Task                      │  │
│  └──────────────────────────────────────────────────────┘  │
│                          │                                   │
│                          ▼                                   │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                Backtest Task                          │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                              │
└─────────────────────────────────────────────────────────────┘

优化亮点：
1. 因子计算：依赖图 + 缓存 + 向量化操作
2. 模型训练：统一接口 + 工厂模式 + 配置化
3. 流程编排：任务依赖 + 配置驱动 + 模块化
    """)


if __name__ == "__main__":
    from datetime import timedelta

    print("="*80)
    print("量化投研项目代码重构示例")
    print("="*80)

    # 运行各示例
    example_1_factor_optimization()
    example_2_unified_model()
    example_3_workflow_pipeline()
    example_4_complete_workflow()

    print("\n" + "="*80)
    print("所有示例执行完成！")
    print("="*80)
