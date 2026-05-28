# [OPEN] quant-pipeline-bugs

## 背景
- 项目：量化投研项目
- 目标：定位并修复 Alpha158 因子计算异常、Lasso/LightGBM/MLP 训练不收敛、数据加载→模型训练→信号生成工作流中断问题。

## 当前假设
- H1：Alpha158 因子流水线在缺失值/无穷值替换后仍保留全空列、全常数列或极端值，导致后续训练阶段崩溃。
- H2：Lasso/MLP 对输入特征缺少稳定标准化与异常值裁剪，导致数值不收敛。
- H3：LightGBM 默认参数未根据数据规模自适应，导致有效分裂不足或训练行为退化。
- H4：工作流异常传播缺少统一捕获与依赖跳过机制，某一步抛错后直接中断且上下文缺失。
- H5：数据加载阶段的 vwap/停牌数据会引入空值和无穷值，并在后续链路被放大。

## 调试计划
1. 定位 Alpha158、模型训练器、投研工作流入口代码。
2. 先加入最小化调试埋点，采集缺失值比例、无穷值计数、特征方差、标准化统计、异常链路信息。
3. 复现并收集运行时证据，验证/排除上述假设。
4. 基于证据实施最小修复并进行验证。

## 证据记录
- 静态检查确认 `vnpy/alpha/dataset/processor.py`、`vnpy/alpha/dataset/__init__.py`、`vnpy/alpha/model/models/lasso_model.py`、`vnpy/alpha/model/models/lgb_model.py`、`vnpy/alpha/model/models/mlp_model.py` 存在截断/残缺实现，足以直接触发训练或导入失败。
- `vnpy/alpha/lab.py` 中 `vwap = turnover / volume` 在 `volume == 0` 时会生成无穷值或空值，是 Alpha158 因子异常的上游来源。
- `vnpy/alpha/workflow/pipeline.py` 的依赖跳过逻辑仅 `continue` 内层循环，导致失败依赖后续任务仍可能继续运行。
- 调试服务器启动受到当前环境沙箱限制，无法通过运行命令获取实时日志，因此本轮以静态证据 + 防御性修复为主，同时保留安全埋点代码。

## 修复记录
- 重建 `processor.py`，补齐缺失值/无穷值处理、特征丢弃、时序标准化、稳健标准化与截面标准化实现。
- 在 `alpha_158.py` 中串联 `replace_inf -> cs_fill_na -> drop_invalid_features -> robust_zscore_norm -> fill_na -> drop_invalid_labels`，避免缺失数据导致训练崩溃。
- 重写 Lasso/LightGBM/MLP 三个模型，实现统一的特征净化、列筛选、标准化、异常值裁剪与更稳定的训练超参数。
- 修复 `lab.py` 中的数据加载，避免零成交量导致 `vwap` 无穷值，并在无可用数据时返回 `None`。
- 修复 `pipeline.py` 中的数据加载校验、模型参数透传、预测长度校验、异常捕获、依赖跳过与摘要输出。
- 将调试埋点改为失败安全模式，避免调试服务器不可用时反向影响业务流程。
