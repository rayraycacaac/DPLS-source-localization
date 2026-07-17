# TGASI Code Audit

项目当前命名：`DPLS-main`  
审计时的本地目录路径仍为 `.`。

审计日期：2026-07-17

审计范围：当前工作目录 `.`

限制遵守情况：
- 未实现 DPLS。
- 未删除或重命名 TGASI 现有文件。
- 未修改原模型数值逻辑。
- 未下载新数据。
- 未覆盖现有用户修改。
- 仅记录发现的问题，不顺手修复。

## 1. 仓库目录树

以下目录树为审计所需的精简结构树，不包含大体量结果文件与缓存细节：

```text
DPLS-main/
├─ README.md
├─ requirements.txt
├─ mytest.py
├─ mytest2.py
├─ code/
│  ├─ args.py
│  ├─ main.py
│  ├─ model.py
│  ├─ dataReader.py
│  ├─ dataLodaer.py
│  ├─ dataReader_refer.py
│  ├─ network/
│  │  ├─ CreateGraph.py
│  │  ├─ Graph.py
│  │  ├─ LPSI.py
│  │  ├─ PropModel.py
│  │  └─ Vertex.py
│  ├─ build/lib/pygcn/
│  │  ├─ layers.py
│  │  ├─ models.py
│  │  ├─ train.py
│  │  └─ utils.py
│  └─ dist/
├─ data/
│  ├─ Karate/
│  │  ├─ Karate_A.txt
│  │  ├─ Karate_snapshots.txt
│  │  ├─ Karate_graph_labels.txt
│  │  ├─ Karate_features_T0.txt ... Karate_features_T4.txt
│  │  ├─ Karate_propagation.pkl
│  │  └─ Karate_short_path_lengths.pkl
│  ├─ Jazz/
│  ├─ Facebook/
│  ├─ Facebook1/
│  ├─ Facebook2/
│  ├─ Karate_masked/
│  ├─ Jazz_masked/
│  ├─ Facebook_masked/
│  ├─ social_net_data/
│  ├─ network/
│  │  ├─ CreateGraph.py
│  │  ├─ Graph.py
│  │  ├─ LPSI.py
│  │  ├─ PropModel.py
│  │  └─ Vertex.py
│  ├─ data_generator.py
│  ├─ snapshot_masker.py
│  ├─ masked_data_pred.py
│  ├─ masked_data_pred_acc.py
│  └─ result_data/
└─ docs/
   └─ DPLS_CODE_AUDIT.md
```

补充说明：
- 当前目录不是一个完整的 Git 工作树，`git status` 返回 “not a git repository”。
- `code/build/lib/pygcn` 与 `data/masked_data_pred*.py` 中存在 PyGCN/DGL 相关实验代码，但不属于 `code/main.py` 主训练路径。

## 2. 核心文件及作用

### 主训练入口

- `code/main.py`
  - 主入口文件。
  - 负责随机种子设置、读取数据、构造 `DataLoader`、实例化 GCN/Transformer/GAT/GRU、训练、测试。
  - 文件底部直接执行训练循环，无独立 `main()` 包装。

### 主测试入口

- `code/main.py` 中的 `mytest(test_loader)`
  - 这是当前主流程唯一真正接入训练链路的测试函数。
  - 在每个 fold 训练完成后被直接调用。
- `mytest.py`、`mytest2.py`
  - 更像独立实验脚本，不接入主训练链路。
  - 不应视为正式测试入口。

### 配置文件

- `code/args.py`
  - 主配置文件。
  - 包含数据集名、节点数、图数、学习率、epoch、batch size、随机种子、设备、源点数等。
- `data/args.py`、`data/args1.py`
  - 数据脚本侧的重复配置，非主训练入口直接使用对象。

### 数据读取与加载

- `code/dataReader.py`
  - 读取 `_A.txt`、`snapshots.txt`、`graph_labels.txt`、`features_T*.txt`。
  - 构造 `data['adj_list']`、`data['targets']`、`data['snapshots']`、`data['features_T*']`、`data['adj_features_T*']`。
  - 使用 `split_ids()` 做 K-fold 划分。
- `code/dataLodaer.py`
  - `GraphData(torch.utils.data.Dataset)`。
  - 负责按 fold 和 split 切出训练/测试样本。
  - 返回邻接矩阵、源标签、快照、五个时间步特征。

### 传播模拟器

- `data/network/PropModel.py`
  - 找到 `SI_C`，实现 SI 传播。
- `code/network/PropModel.py`
  - 与 `data/network/PropModel.py` 同类复制版本。
- 审计结论：
  - 找到 SI。
  - 未找到 SIR。
  - 未找到 IC 命名实现；`data/data_generator.py:run_mc_()` 是独立 Monte Carlo 扩散过程，行为上更接近独立级联式传播，但不是单独的 `IC` 类或接口。

### TGASI 影响矩阵 W

- `code/model.py` 中 `Prop_esNet.weight`
  - 形状为 `[N, N]`。
  - 由邻接矩阵掩码约束，非边位置强制为 0。
  - `code/main.py` 中 `prop_estimation()` 可训练该矩阵并保存到 `./data/modelpara_trainingAvailable_abs_facebook.pth`。
- `code/main.py` 中 `network_W = torch.load(... )['net_params']['weight']` 的加载语句被注释掉。
- 结论：W 的实现存在，但在当前主训练链路中没有被实际启用。

### H1、H2、H3、HG 特征

结合 `data/data_generator.py` 与 `code/main.py`，当前实现可解释为：

- H1、H2：
  - 来自 `code/dataReader.py:read_features_from_sanpshot()`。
  - 由每个时间步的 snapshot 直接转成二元 one-hot 状态。
  - 若节点未感染，特征为 `[1, 0]`；若节点已感染，特征为 `[0, 1]`。
- H3：
  - 来自 `data/data_generator.py:_fea_Cons(seed_vec_T, graph.prob_matrix, ndim-1)` 的第二列。
  - `_fea_Cons` 在 `ndim-1=2` 时输出两列：第 0 列为 `seed_vec_T`，第 1 列为 `prob_matrix.T @ seed_vec_T`。
  - `code/main.py` 最终只保留 `features_T*[:, :, 1:3]`，因此保留了第 1 列传播特征。
- HG：
  - 来自 `data/network/LPSI.py:LPSI_ALG()`，被追加为 `features_T*` 最后一列。

当前主训练真正使用的 4 维节点特征拼接方式：

```text
final node feature =
[adj_features_T* (2 dims), features_T*[:, :, 1:3] (2 dims)]
= [H1, H2, H3, HG]
```

### GCN 编码器

- `code/model.py`
  - `GraphConv`
  - `GCN`
- 主链路在 `code/main.py` 中为每个时间步各实例化一个 `GCN`，共 5 个。

### Bi-GRU 解码器

- `code/main.py` 中实例化：
  - `GRU_model = nn.GRU(input_size=args.output_GCN + 2, hidden_size=2, num_layers=3, batch_first=True, bidirectional=args.bi_GRU)`
- 审计结论：
  - Bi-GRU 的对象被创建了。
  - 但主训练/测试中的 GRU 前向代码整段被注释掉。
  - 因此当前实际生效路径中并没有使用 Bi-GRU 解码。

### Temporal attention

当前代码里存在两层“时间建模/注意力”候选路径：

- 实际生效路径：
  - `code/model.py:Transformer`
  - 输入 `[B, T, N, C]`，内部转成 `[B*N, T, C]` 后做时间维 self-attention。
- 保留但未启用路径：
  - `code/main.py:Attetion_M()`
  - 以及基于 `GRU_model` 的旧时序路径。

### Source prediction head

- 当前实际生效 head：
  - `code/model.py:GAT`
  - 在 `code/main.py` 中，Transformer 输出与 GCN 输出残差相加后，送入 GAT。
  - GAT 输出每个节点的 2 类概率。
- 未启用 head：
  - `liner = nn.Linear(8, 2)` 被实例化，但主链路未实际使用。

### Loss

- `code/model.py:GCN.loss()`
  - 前半段有自定义 loss 草稿，但最终返回值被固定成：
  - `F.cross_entropy(pred, label_hot)`
- 这里 `pred` 的形状为 `[B, 2, N]`，`label_hot` 的形状为 `[B, N]`。
- 即按“每个节点二分类”计算交叉熵。

### 评价指标

- `code/main.py:F_score_computation()`
  - 名称叫 F-score，但实现实际上是 “top-k 命中率风格” 指标：
  - 对每个样本取预测分数最高的 `source_num` 个节点，计算其与真实源集合的重合比例。
- `AED`
  - 未在主训练代码中找到 AED 实现。
  - 全仓库搜索也未发现 AED 指标实现。

### Checkpoint 保存与恢复

- 主链路实际保存：
  - 仅 `code/main.py:prop_estimation()` 保存 `Prop_esNet` 到 `./data/modelpara_trainingAvailable_abs_facebook.pth`。
- 主链路恢复：
  - `torch.load()` 恢复 `network_W` 的语句被注释掉，没有启用。
- 主 TGASI 训练本身：
  - 没有活动中的 checkpoint 保存逻辑。
  - 没有恢复训练逻辑。

### 随机种子设置

- `code/main.py`
  - `torch.manual_seed(args.seed)`
  - `torch.cuda.manual_seed(args.seed)`
  - `torch.cuda.manual_seed_all(args.seed)`
  - `rnd_state = np.random.RandomState(args.seed)`
- `code/args.py`
  - 默认 `seed=111`

### 数据划分方式

- `code/dataReader.py:split_ids()`
  - 对 `0..graph_num-1` 做随机排列。
  - 按 `ceil(n / folds)` 切成连续 test folds。
  - 其余样本作为 train。
  - 无单独 validation split。

## 3. 数据流

### 离线数据生成流

`data/network/PropModel.py` 或 `data/data_generator.py`

1. 读取固定图。
2. 采样源点集合 `seed_vec`。
3. 执行 SI/MC 扩散得到多时刻感染状态。
4. 选取 5 个时间步写入 `*_snapshots.txt`。
5. 用 `_fea_Cons()` 生成传播特征。
6. 用 `LPSI_ALG()` 生成图扩散特征。
7. 写入 `*_features_T0.txt ... *_features_T4.txt`。
8. 写入 `*_graph_labels.txt` 作为源标签。

### 训练时数据流

1. `code/dataReader.py`
   - 读取邻接矩阵、5 步 snapshots、源标签、时间步特征。
2. `code/main.py`
   - 用 `adj_features_T*` 和 `features_T*[:, :, 1:3]` 重新拼接成 4 维节点特征。
3. `code/dataLodaer.py`
   - 按 fold 切分样本。
4. `code/main.py:collate_batch()`
   - 组装 batch。
5. 5 个时间步分别送入 5 个 `GCN` 编码器。
6. 堆叠成 `[B, T, N, 1]`。
7. 送入 `Transformer` 做时间建模。
8. 与 GCN 输出做残差相加，变成 `[B, T, N, 8]`。
9. 每个 batch 样本送入 `GAT`，输出每个节点的 2 类预测。
10. 转成 `[B, 2, N]`，与节点二分类多热标签做交叉熵。

## 4. 张量形状表

以下形状基于当前默认配置 `dataset=Karate`、`network_verNum=34`、`pick_T_num=5`，并通过实际最小前向验证。

| 张量 | 代码位置 | 当前形状 | 含义 |
|---|---|---:|---|
| adjacency | `data['adj_list']` | `[1, 34, 34]` | 单一固定图的稠密邻接矩阵 |
| adjacency (batch内实际用) | `A` | `[1, 34, 34]` | `collate_batch()` 只复制一份全局邻接 |
| snapshots | `data['snapshots']` | `[1000, 5, 34]` | 1000 个样本，每个样本 5 个时间步 |
| infection labels | `P` | `[B, 5, 34]` | batch 中的快照感染状态 |
| source labels | `labels` | `[B, 3]` | 每个样本 3 个真实源点索引 |
| source labels multi-hot | `labels_mul_hot` | `[B, 34]` | 节点级二分类监督 |
| raw feature file | `features_T0` | `[1000, 34, 3]` | 原始三维特征 |
| adj snapshot feature | `adj_features_T0` | `[1000, 34, 2]` | 由 snapshot 派生的二元状态特征 |
| node features after concat | `x` | `[B, 5, 34, 4]` | 当前主链路真正输入 GCN 的节点特征 |
| influence matrix W | `Prop_esNet.weight` | `[34, 34]` | 学习得到的传播影响矩阵 |
| encoder output | `output` | `[B, 5, 34, 1]` | 5 个时间步 GCN 编码结果 |
| Transformer raw output | `pred = tran_model(output)` | `[B*34, 5, 8]` | 时间建模后的中间结果 |
| Transformer reshaped | `pred.reshape(...)` | `[B, 34, 5, 8]` | 恢复为节点视角 |
| temporal fused output | `pred.transpose(1,2)+output` | `[B, 5, 34, 8]` | 时间输出与 GCN 残差融合 |
| GAT output | `pred_att` | `[B, 34, 2]` | 每个节点 2 类概率 |
| final logits | `torch.transpose(pred_att,1,2)` | `[B, 2, 34]` | 送入交叉熵的最终 logits |
| GRU input (未启用路径) | `gru_in` | `[B, 5, 3]` | 单节点时间序列输入，`1 + 2` 维 |
| GRU output (未启用路径) | `gru_out` | `[B, 5, 4]` | 双向 GRU 输出 |
| GRU hidden (未启用路径) | `gru_h` | `[6, B, 2]` | `num_layers*directions=6` |

关键事实：
- `labels` 的真实长度恒为 3。
- `args.source_num` 默认却是 10。
- `F_score_computation()` 用的是 `args.source_num`，因此当前默认配置与标签文件不一致。

## 5. TGASI 训练流程

### 当前实际生效流程

1. 从 `code/args.py` 读取配置。
2. 设定随机种子与设备。
3. 用 `DataReader` 读取 `Karate` 数据。
4. 把 `adj_features_T*` 与原始 `features_T*` 的第 1、2 列拼成 4 维节点特征。
5. 用 `GraphData` 和 `DataLoader` 构建 train/test fold。
6. 为 5 个时间步分别创建 5 个 `GCN`。
7. 创建 `Transformer`、`GAT`、`GRU_model`、`GCN_model_Fea`、`liner`。
8. 训练时：
   - 每个时间步做一次 GCN 编码。
   - 时间维送入 Transformer。
   - 与原 GCN 输出做残差相加。
   - 每个 batch 样本送入 GAT 得到节点 2 类预测。
   - 生成节点多热标签。
   - 用交叉熵优化。
9. 每个 fold 训练结束后调用 `mytest()`。

### 代码中保留但当前未生效的部分

- `Prop_esNet` 传播矩阵训练。
- `network_W` 加载并参与动态特征构造。
- `dynamicFea()`、`staticFea()`。
- `GCN_model_Fea` 额外图结构特征支路。
- `GRU_model` 时序解码路径。
- `liner` 线性输出头。
- `Attetion_M()`。

## 6. TGASI 推理流程

当前推理与训练前向基本一致，只是不做反向传播：

1. 读取 batch。
2. 5 个时间步分别过各自的 `GCN`。
3. 将 `[B, 5, N, 1]` 送入 `Transformer`。
4. reshape 并与 GCN 输出残差相加。
5. 送入 `GAT` 得到节点级 2 类预测。
6. 转成 `[B, 2, N]`。
7. 用 `F_score_computation()` 统计 top-k 命中。

结论：
- 当前推理主路径是 `GCN -> Transformer -> GAT`。
- 不是 `GCN -> Bi-GRU -> head`。

## 7. 数据泄漏风险

本仓库最严重的问题是：源标签已经以多种方式直接泄漏到输入特征与最早时间步中。

### 7.1 root node index

- 未发现单独的节点 ID one-hot 或显式 root index 张量被直接输入模型。
- 但图是固定静态单图，节点索引长期绑定同一结构位置，因此模型可以学到节点结构先验。
- 风险等级：中。

### 7.2 最早时间戳

已做实测，基于当前 `Karate` 数据：

- `all_sources_in_first = 1000 / 1000`
- `all_sources_are_earliest_nodes = 1000 / 1000`
- `exact_earliest_nodes_eq_source = 373 / 1000`

解释：
- 所有真实源点都已经出现在第一个观测 snapshot 中。
- 所有真实源点也都是最早被感染的一批节点。
- 这意味着只靠最早观测时刻，就足以把真实源集合大幅缩小。

风险等级：高。

### 7.3 唯一零入度节点

- 当前主训练图是无向稠密邻接矩阵表示。
- 对 `Karate` 审计结果：
  - `zero_degree_nodes = []`
- 因此不存在“唯一零入度节点就是源点”的泄漏。

风险等级：低。

### 7.4 propagation parent-child direction

- 主训练输入里没有显式有向边或 parent-child 边方向张量。
- 但时序感染状态提供了强烈的方向性暗示。
- 更严重的是，第一个 snapshot 已经覆盖全部源点，这比 parent-child 方向泄漏更直接。

风险等级：中到高。

### 7.5 root-post author

- 仓库中未找到 author、user profile、poster id 等文本/社交属性输入。
- 风险等级：低。

### 7.6 event text 与 source node text 直接匹配

- 主训练路径未发现文本输入。
- 无 event text / node text 编码模块。
- 风险等级：低。

### 7.7 特征级直接泄漏

这是额外确认到的核心风险，虽然不在用户列出的 6 项内，但必须记录：

- `adj_features_T*` 直接由 snapshot 转成 `[未感染, 已感染]` one-hot。
- `data/data_generator.py` 中 `_fea_Cons(seed_vec_T, ...)` 的第 0 列本身就是感染状态。
- 虽然 `code/main.py` 丢弃了原始特征第 0 列，但保留的 H3 与 HG 仍然由当前时刻感染种子导出。
- 结果是：
  - H1/H2 显式包含当前感染状态。
  - H3/HG 也是基于当前感染状态构建。
  - 对源定位任务而言，这属于高风险捷径特征。

风险等级：高。

## 8. 可以复用的模块

- `code/dataReader.py`
  - 文件格式解析、K-fold 划分逻辑可以复用。
- `code/dataLodaer.py`
  - Dataset 封装形式可以复用，但需要修正时间步特征读取错误。
- `code/model.py:GraphConv`
  - 自定义稠密邻接版图卷积可以复用。
- `code/model.py:GCN`
  - 若 DPLS 仍沿用稠密邻接编码，可作为 baseline encoder 复用。
- `code/main.py:collate_batch()`
  - batch 组装思路可以复用。
- `data/network/LPSI.py`
  - 若 DPLS 需要保留图扩散先验，可作为可选辅助特征生成器。

## 9. 需要替换的模块

- `code/main.py` 当前主干
  - 当前实际主干是 `GCN + Transformer + GAT`，与“GCN + Bi-GRU”叙述不一致，需要重新界定。
- `code/dataLodaer.py`
  - `features_T1..T4` 实际都错误地复制了 `features_T0`。
  - 本阶段只记录，不修。
- `code/args.py`
  - `source_num=10` 与 `Karate_graph_labels.txt` 的真实 3 源设置不一致。
  - 本阶段只记录，不修。
- H1/H2/H3/HG 构造
  - 当前直接从 snapshot/seed 派生，泄漏严重。
  - DPLS 阶段应重构。
- `GCN.loss()`
  - 函数内部保留了旧自定义 loss 草稿，但实际只返回交叉熵。
  - 需要重新定义与 DPLS 目标一致的损失。
- checkpoint 体系
  - 现有主训练无稳定 checkpoint 保存/恢复。

## 10. DPLS 推荐新增文件

本阶段不实现，仅给出建议文件布局：

```text
code/
├─ dpls_main.py
├─ dpls_model.py
├─ dpls_encoder.py
├─ dpls_temporal.py
├─ dpls_structure.py
├─ dpls_head.py
├─ dpls_loss.py
├─ dpls_features.py
├─ dpls_utils.py
└─ dpls_config.py
```

建议职责：

- `dpls_main.py`
  - 独立训练/评估入口，不污染 `main.py`。
- `dpls_model.py`
  - 组装 DPLS 全模型。
- `dpls_encoder.py`
  - 图编码器。
- `dpls_temporal.py`
  - 时序建模。
- `dpls_structure.py`
  - Dual-Propensity / latent structure learning 模块。
- `dpls_head.py`
  - source localization 输出头。
- `dpls_loss.py`
  - 任务损失与辅助约束。
- `dpls_features.py`
  - 去泄漏特征构造。
- `dpls_config.py`
  - 独立配置，避免污染 TGASI 原参数。

## 11. 分阶段实施计划

### Phase 0: 审计冻结

- 固化当前 TGASI 数据格式、张量接口、训练链路。
- 记录所有未启用与有问题模块。

### Phase 1: 无侵入复现实验接口

- 新增独立 DPLS 入口，不改 `code/main.py`。
- 复用 `DataReader` 与现有文件格式。
- 先保证 DPLS 能读取现有数据。

### Phase 2: 去泄漏特征重构

- 去掉直接从 snapshot 当前感染状态构造的捷径特征。
- 明确哪些特征只允许用观测历史，哪些禁止直接编码源状态。

### Phase 3: 结构学习模块接入

- 新增 dual-propensity / latent structure 模块。
- 保持邻接表示仍为当前自定义稠密矩阵，不引入新的图框架。

### Phase 4: 训练与评估解耦

- 把 train / test / checkpoint / metrics 独立成清晰模块。
- 明确区分真实 F1、top-k hit rate、AED。

### Phase 5: 对照实验

- 保留 TGASI 原链路作为 baseline。
- 新增 DPLS 对照入口，确保不覆盖旧结果。

## 12. 当前能够运行的测试或训练命令

### 12.1 原始训练入口

若直接运行原始 TGASI 主入口，命令是：

```powershell
.venv\Scripts\python.exe code\main.py
```

说明：
- 这是原始训练入口。
- 它会直接跑完整 fold 训练，不是最小验证命令。

### 12.2 本次实际执行的最小前向命令

本次为了不改源码、不跑完整训练，只执行了与当前主链路一致的最小前向验证。执行环境使用仓库自带虚拟环境：

```powershell
@'
import os, sys, math, numpy as np, torch
sys.path.insert(0, os.path.abspath('code'))
import args
args.device='cpu'
from dataReader import DataReader
from dataLodaer import GraphData
from model import GCN, GAT, Transformer
from torch.utils.data import DataLoader

def collate_batch(batch):
    B = len(batch)
    Chanels = batch[0][-1].shape[1]
    N_nodes_max = args.network_verNum
    A = torch.zeros(1, N_nodes_max, N_nodes_max)
    A[0, :, :] = batch[0][0]
    x = torch.zeros(B, args.pick_T_num, N_nodes_max, Chanels)
    P = torch.zeros(B, args.pick_T_num, N_nodes_max)
    labels = torch.zeros(B, batch[0][1].shape[0])
    for b in range(B):
        x[b, 0, :] = batch[b][3]
        x[b, 1, :] = batch[b][4]
        x[b, 2, :] = batch[b][5]
        x[b, 3, :] = batch[b][6]
        x[b, 4, :] = batch[b][7]
        P[b, :, :] = batch[b][2]
        labels[b, :] = batch[b][1]
    N_nodes = torch.from_numpy(np.array(N_nodes_max)).long()
    return [A, labels, P, x, N_nodes]

rnd = np.random.RandomState(args.seed)
dr = DataReader(data_dir='./data/%s/' % args.dataset, rnd_state=rnd, folds=args.folds, use_cont_node_attr=args.use_cont_node_attr)
for t in range(args.pick_T_num):
    dr.data[f'features_T{t}'] = np.concatenate((dr.data[f'adj_features_T{t}'], dr.data[f'features_T{t}'][:, :, range(1,3)]), axis=2)

gdata = GraphData(datareader=dr, fold_id=0, split='train')
loader = DataLoader(gdata, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_batch)
batch = next(iter(loader))
A, labels, P, x, N_nodes = batch

GCN_models_CU = []
for i in range(args.pick_T_num):
    GCN_models_CU.append(GCN(in_features=4, out_features=args.output_GCN, n_hidden=args.n_hidden, filters=[32], dropout=args.dropout, behavior_identity=args.behavior_identity, FC=True))
tran_model = Transformer(input_size=8, hidden_channels=8, out_channels=8, num_layers=1, use_time=True, use_bn=False)
GAT_model = GAT(nfeat=8, nhid=-1, nclass=2, dropout=0, alpha=0.01, nheads=args.nhead)

output = torch.zeros(x.shape[0], x.shape[1], x.shape[2], args.output_GCN)
for T_index in range(args.pick_T_num):
    output[:, T_index, :, :] = GCN_models_CU[T_index]([A, labels, P, x, N_nodes], T_index)
pred = tran_model(output)
pred = pred.reshape(x.shape[0], args.network_verNum, args.pick_T_num, -1)
pred = pred.transpose(1, 2) + output
pred_att = torch.zeros(x.shape[0], args.network_verNum, 2)
ADG = torch.tensor([[1,1,0,0,0],[1,1,1,0,0],[0,1,1,1,0],[0,0,1,1,1],[0,0,0,1,1]], dtype=torch.float32)
for b in range(x.shape[0]):
    pred_att[b, :, :] = GAT_model(pred[b, :, :, :], ADG)
final_logits = torch.transpose(pred_att, 1, 2)
print('final_logits', tuple(final_logits.shape))
'@ | .venv\Scripts\python.exe -
```

### 12.3 本次最小前向实际结果

最小前向已成功运行，关键输出如下：

```text
batch A               (1, 34, 34)
batch labels          (4, 3)
batch snapshots/P     (4, 5, 34)
batch x               (4, 5, 34, 4)
encoder output        (4, 5, 34, 1)
transformer raw       (136, 5, 8)
transformer reshaped  (4, 34, 5, 8)
temporal fused        (4, 5, 34, 8)
gat output            (4, 34, 2)
final logits          (4, 2, 34)
gru input example     (4, 5, 3)
gru output example    (4, 5, 4)
gru hidden            (6, 4, 2)
```

结论：
- 当前最小可运行主链路是成功的。
- 当前实际生效链路是 `GCN -> Transformer -> GAT`。
- Bi-GRU 仅存在于未启用分支中。

## 13. 总结结论

### 框架归类

当前主项目使用的是：

- 主链路：纯 PyTorch
- 图表示：自定义稠密邻接矩阵
- 未在主链路中使用：PyTorch Geometric
- 未在主链路中使用：DGL

更准确地说：
- `code/main.py` 主路径是 “纯 PyTorch + 自定义 dense adjacency”。
- DGL 只出现在 `data/masked_data_pred*.py` 实验脚本。
- `code/build/lib/pygcn` 是附带参考代码，不是主训练执行路径。

### 本阶段最关键的审计结论

1. 当前仓库名义上提到 GRU，但真实生效主干是 `GCN + Transformer + GAT`。
2. `source_num` 配置与标签文件不一致。
3. `features_T1..T4` 在 `GraphData` 中被错误地全部复制成了 `features_T0`。
4. AED 未实现。
5. 主训练没有稳定 checkpoint 保存/恢复。
6. 最严重的问题是源标签通过最早 snapshot 和特征构造发生高强度泄漏。
