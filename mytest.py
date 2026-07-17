import random
import args
import os

K = args.graph_num
pick_T_num = 5
source_num = args.source_num
ndim = args.ndim
snapshot_path = os.path.join('data', 'Facebook', 'Facebook_snapshots.txt')
snapshots=[]
for i in range(K):
    snapshot_index = i
    snapshot = []
    # 读取文件并提取指定索引的快照
    with open(snapshot_path, 'r') as file:
        # 跳过到指定索引之前的所有快照
        for _ in range(snapshot_index):
            for _ in range(pick_T_num):
                file.readline()

        # 读取指定索引的快照并进行遮罩处理
        for _ in range(pick_T_num):
            line = file.readline().strip()
            node_state = [float(node_state) for node_state in line.split()]
            snapshot.append(node_state)

    snapshots.append(snapshot)

print(snapshots[0])
print(len(snapshots))

