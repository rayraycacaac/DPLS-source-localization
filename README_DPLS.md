# DPLS-main

当前仓库项目名为 `DPLS-main`。  
如果本地目录路径仍显示为 `.`，那只是磁盘上的文件夹名尚未改动。

## 环境安装

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

如果复用仓库现有环境：

```powershell
.venv\Scripts\python.exe -V
```

## TGASI baseline 命令

完整 TGASI 原入口仍然是：

```powershell
.venv\Scripts\python.exe code\main.py
```

这会触发原始 10-fold 训练。做快速基线验活时，建议先运行最小单步训练烟雾：

```powershell
.venv\Scripts\python.exe experiments\tgasi_smoke.py
```

原仓库还带有两个历史脚本：

```powershell
.venv\Scripts\python.exe mytest.py
.venv\Scripts\python.exe mytest2.py
```

截至 2026-07-17，这两个脚本分别因为 `args` 导入路径和缺少 `dgl` 依赖而失败，当前不作为稳定测试入口。

## DPLS tiny test

生成一个 tiny synthetic bundle：

```powershell
.venv\Scripts\python.exe experiments\generate_dual_relation_cascades.py --topology karate --simulator ic --seed 17 --num-event-families 4 --cascades-per-family 2 --output-root results
```

运行全部 DPLS 单元测试：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

## DPLS synthetic training

```powershell
.venv\Scripts\python.exe experiments\train_dpls.py --bundle results/dual_relation_synthetic/karate/17/synthetic_bundle.json --epochs 2 --seed 17 --experiment dpls_synthetic_train --results-root results
```

训练输出目录：

```text
results/dpls_synthetic_train/karate/17/
```

## DPLS evaluation

确定性消融：

```powershell
.venv\Scripts\python.exe experiments\evaluate_dpls.py --bundle results/dual_relation_synthetic/karate/17/synthetic_bundle.json --mode deterministic_test --seed 17 --experiment dpls_synthetic_eval_det --results-root results
```

## leakage audit

```powershell
.venv\Scripts\python.exe experiments\leakage_audit.py
```

## Monte Carlo inference

默认 Monte Carlo 推理：

```powershell
.venv\Scripts\python.exe experiments\evaluate_dpls.py --bundle results/dual_relation_synthetic/karate/17/synthetic_bundle.json --mode mc_test --num-mc-samples 10 --seed 17 --experiment dpls_synthetic_eval_mc --results-root results
```

评估输出目录：

```text
results/dpls_synthetic_eval_mc/karate/17/
```

## 结果汇总

```powershell
.venv\Scripts\python.exe aggregate_results.py --root . --output-dir results/aggregate_final
```

汇总文件：

```text
results/aggregate_final/aggregate_metrics.csv
results/aggregate_final/aggregate_metrics.tex
```

## 配置字段说明

主要配置定义在 `dpls/config.py` 和 `dpls/synthetic.py`：

- `hidden_dim`：DPLS 隐表示维度。
- `num_attention_heads`：Graphformer 注意力头数。
- `k_aff`：affinity KNN 候选规模。
- `delta_t_max`：cross-community 候选最大时间差。
- `k_t`：cross 候选按时间最近保留数。
- `k_d`：cross 候选按行为差异保留数。
- `rho_max_aff` / `rho_max_cross`：候选空间最大归一化密度系数。
- `implicit_budget_temperature`：隐式预算投影温度。
- `mc_num_samples`：Monte Carlo 推理采样次数。
- `use_focal_loss` / `focal_gamma` / `focal_alpha`：定位损失配置。
- `lambda_sem` / `lambda_bin`：语义先验与二值熵正则权重。
- `lambda_cal`：主机制恢复实验必须保持为 `0`。
- `enable_oracle_calibration`：oracle calibration 默认关闭，只能单独运行。

## 数据目录说明

- `data/`：TGASI 原始数据与快照文件。
- `data/social_net_data/`：基础网络边文件。
- `results/dual_relation_synthetic/<topology>/<seed>/`：双关系合成数据 bundle。
- `results/<experiment>/<dataset>/<seed>/metrics.json`：真实评估结果。
- `results/<experiment>/<dataset>/<seed>/predictions.pt`：预测张量与附带输出。
- `results/<experiment>/<dataset>/<seed>/config.yaml`：运行配置快照。

## 已知限制

- `power_grid` 已在合成生成器中注册，但如果本地没有对应边文件，会显式报错。
- `code/main.py` 仍是完整训练脚本，不适合每次都直接作为 smoke test。
- synthetic 训练入口当前是 tiny 规模验收入口，不代表正式实验规模。
- `mytest.py` 和 `mytest2.py` 不是稳定的正式测试入口。
- `aggregate_results.py` 只聚合数值指标；字符串字段如 `mode` 会被自动跳过。
- synthetic `activation_times` 目前仍基于离散快照构造，未激活节点与最早激活节点的分离表达还不够强，需要在正式机制恢复实验前进一步收紧。
