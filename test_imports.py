"""
简单的导入测试脚本
"""

print("="*60)
print("测试导入重构后的模块")
print("="*60)

# 测试1：因子优化模块
print("\n[1/3] 测试 factor_optimizer...")
try:
    from vnpy.alpha.dataset.factor_optimizer import FactorCalculator, OptimizedAlpha158
    print("  ✓ FactorCalculator 导入成功")
    print("  ✓ OptimizedAlpha158 导入成功")
except Exception as e:
    print(f"  ✗ 导入失败: {e}")
    import traceback
    traceback.print_exc()

# 测试2：统一模型模块
print("\n[2/3] 测试 unified_model...")
try:
    from vnpy.alpha.model.unified_model import (
        ModelType, ModelConfig, LassoConfig, LightGBMConfig,
        UnifiedBaseModel, ModelFactory
    )
    print("  ✓ ModelType 导入成功")
    print("  ✓ ModelConfig 导入成功")
    print("  ✓ LassoConfig 导入成功")
    print("  ✓ LightGBMConfig 导入成功")
    print("  ✓ UnifiedBaseModel 导入成功")
    print("  ✓ ModelFactory 导入成功")
except Exception as e:
    print(f"  ✗ 导入失败: {e}")
    import traceback
    traceback.print_exc()

# 测试3：流程编排模块
print("\n[3/3] 测试 workflow...")
try:
    from vnpy.alpha.workflow import (
        AlphaPipeline, PipelineConfig, create_sample_config,
        TaskStatus, BaseTask
    )
    print("  ✓ AlphaPipeline 导入成功")
    print("  ✓ PipelineConfig 导入成功")
    print("  ✓ create_sample_config 导入成功")
    print("  ✓ TaskStatus 导入成功")
    print("  ✓ BaseTask 导入成功")
except Exception as e:
    print(f"  ✗ 导入失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("测试完成！")
print("="*60)
