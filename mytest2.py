import torch
import dgl
import numpy as np
import dgl.nn as dglnn
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

# 参数设置
K = 1000  # 假设有10个snapshot，这个数字应该根据实际的snapshot数量来设置
source_num = 1  # 节点特征维度
ndim = 1  # 假设每个节点的特征是一个实数

# 读取节点标签
with open('Facebook_graph_labels.txt', 'r') as f:
    graph_labels = list(map(int, f.read().strip().split()))

# 读取所有边的索引
edge_indices = []
for i in range(K):
    with open(f'facebook_edge_index0.txt', 'r') as f:
        edge_indices.append(np.array(list(map(int, f.read().strip().split()))).reshape(-1, 2))


# 读取节点快照并创建DGL图
def create_graphs_from_snapshots(snapshots_path, edge_indices, graph_labels):
    graphs = []
    for i, edge_index in enumerate(edge_indices):
        # 读取snapshot
        with open(snapshots_path, 'r') as f:
            snapshot = np.array(list(map(float, f.read().strip().split())))

        # 创建DGL图
        graph = dgl.graph((edge_index[:, 0], edge_index[:, 1]))

        # 设置节点特征
        node_feats = torch.tensor(snapshot[graph_labels], dtype=torch.float32)
        graph.ndata['feat'] = node_feats.view(-1, source_num, ndim)

        # 设置节点标签
        graph.ndata['label'] = torch.tensor(graph_labels, dtype=torch.long)

        graphs.append(graph)
    return graphs


# 创建DGL图列表
snapshots_path = '../data/Facebook/Facebook_snapshots.txt'
graphs = create_graphs_from_snapshots(snapshots_path, edge_indices, graph_labels)


# 定义SAGE模型
class SAGE(nn.Module):
    def __init__(self, in_feats, hid_feats, out_feats):
        super(SAGE, self).__init__()
        self.conv1 = SAGEConv(in_feats, hid_feats, aggregator_type='mean')
        self.conv2 = SAGEConv(hid_feats, out_feats, aggregator_type='mean')

    def forward(self, graph, features):
        h = self.conv1(graph, features)
        h = F.relu(h)
        h = self.conv2(graph, h)
        return h


# 划分训练、验证和测试集
def split_dataset(graph, labels, train_ratio, val_ratio):
    num_nodes = graph.number_of_nodes()
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    # 使用sklearn的train_test_split来划分数据集
    train_nodes, test_nodes = train_test_split(range(num_nodes), test_size=(1 - train_ratio), random_state=42)
    train_nodes, val_nodes = train_test_split(train_nodes, test_size=(val_ratio / (1 - train_ratio)), random_state=42)

    # 设置mask
    train_mask[train_nodes] = True
    val_mask[val_nodes] = True
    test_mask[test_nodes] = True

    graph.ndata['train_mask'] = train_mask
    graph.ndata['val_mask'] = val_mask
    graph.ndata['test_mask'] = test