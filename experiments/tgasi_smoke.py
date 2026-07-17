from __future__ import annotations

import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_ROOT = os.path.join(ROOT, "code")
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

os.chdir(CODE_ROOT)

import args
from dataLodaer import GraphData
from dataReader import DataReader
from model import GCN


def collate_batch(batch: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    batch_size = len(batch)
    channels = batch[0][-1].shape[1]
    num_nodes = args.network_verNum

    adjacency = torch.zeros(1, num_nodes, num_nodes)
    adjacency[0, :, :] = batch[0][0]

    features = torch.zeros(batch_size, args.pick_T_num, num_nodes, channels)
    snapshots = torch.zeros(batch_size, args.pick_T_num, num_nodes)
    labels = torch.zeros(batch_size, batch[0][1].shape[0])

    for batch_index in range(batch_size):
        features[batch_index, 0, :] = batch[batch_index][3]
        features[batch_index, 1, :] = batch[batch_index][4]
        features[batch_index, 2, :] = batch[batch_index][5]
        features[batch_index, 3, :] = batch[batch_index][6]
        features[batch_index, 4, :] = batch[batch_index][7]
        snapshots[batch_index, :, :] = batch[batch_index][2]
        labels[batch_index, :] = batch[batch_index][1]

    node_count = torch.from_numpy(np.array(num_nodes)).long()
    return [adjacency, labels, snapshots, features, node_count]


def main() -> None:
    args.device = "cpu"
    rnd_state = np.random.RandomState(args.seed)
    datareader = DataReader(
        data_dir=os.path.join(ROOT, "data", args.dataset),
        rnd_state=rnd_state,
        folds=args.folds,
        use_cont_node_attr=args.use_cont_node_attr,
    )

    for time_index in range(args.pick_T_num):
        datareader.data[f"features_T{time_index}"] = np.concatenate(
            (
                datareader.data[f"adj_features_T{time_index}"],
                datareader.data[f"features_T{time_index}"][:, :, range(1, 3)],
            ),
            axis=2,
        )

    gdata = GraphData(datareader=datareader, fold_id=0, split="train")
    loader = DataLoader(gdata, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_batch)
    batch = next(iter(loader))

    model = GCN(
        in_features=4,
        out_features=2,
        n_hidden=0,
        filters=[32],
        dropout=0.2,
        behavior_identity=args.behavior_identity,
        FC=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    model.train()
    optimizer.zero_grad()
    output = model(batch, 0)
    prediction = output.transpose(1, 2)
    labels = batch[1]
    labels_mul_hot = torch.zeros(prediction.shape[0], args.network_verNum)
    for batch_index in range(prediction.shape[0]):
        seed_vec = labels[batch_index].long()
        labels_mul_hot[batch_index, :][seed_vec] = 1
    loss = model.loss(
        pred=prediction,
        label_sourceNum=labels.long(),
        label_hot=labels_mul_hot.long(),
        prob_pred=output,
    )
    loss.backward()
    optimizer.step()

    print(
        {
            "batch_size": int(prediction.shape[0]),
            "output_shape": tuple(output.shape),
            "loss": float(loss.item()),
        }
    )


if __name__ == "__main__":
    main()
