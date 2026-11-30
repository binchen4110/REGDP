from collections import defaultdict

import dgl
import numpy as np
import torch


def snapshots(path):
    rows = np.loadtxt(path, dtype=np.int64, ndmin=2)[:, :4]
    return [rows[rows[:, 3] == t] for t in np.unique(rows[:, 3])]


# 4.1 为每个历史快照建立双向关系图，并统计每类关系关联的实体集合。
def make_graph(rows, num_entities, num_relations, device):
    s, r, o = rows[:, :3].T
    source = torch.as_tensor(np.concatenate([s, o]), device=device)
    dest = torch.as_tensor(np.concatenate([o, s]), device=device)
    graph = dgl.graph((source, dest), num_nodes=num_entities, device=device)
    graph.edata["type"] = torch.as_tensor(np.concatenate([r, r + num_relations]), device=device)
    graph.ndata["norm"] = graph.in_degrees().float().clamp_min(1).reciprocal()[:, None]
    incident = defaultdict(set)
    for h, rel, t in rows[:, :3]:
        incident[int(rel)].update((int(h), int(t)))
    graph.relation_entities = []
    for rel, ids in sorted(incident.items()):
        ids = torch.tensor(sorted(ids), device=device)
        graph.relation_entities.extend([(rel, ids), (rel + num_relations, ids)])
    return graph


def inverse_queries(rows, num_relations, device):
    q = torch.as_tensor(rows.copy(), device=device)
    inverse = q[:, [2, 1, 0, 3]].clone()
    inverse[:, 1] += num_relations
    return torch.cat([q, inverse])
