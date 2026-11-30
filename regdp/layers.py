import dgl.function as fn
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 4.1 CompGCN，将源实体与关系组合后构造邻居消息。
class CompGCNLayer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        num_relations,
        num_bases=-1,
        bias=None,
        activation=None,
        self_loop=False,
        dropout=0.0,
        skip_connect=False,
        relation_embeddings=None,
    ):
        super(CompGCNLayer, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.bias = bias
        self.activation = activation
        self.self_loop = self_loop
        self.num_relations = num_relations
        self.relation_embeddings = None
        self.skip_connect = skip_connect
        self.neighbor_projection = nn.Parameter(torch.Tensor(self.input_dim, self.output_dim))
        nn.init.xavier_uniform_(self.neighbor_projection, gain=nn.init.calculate_gain("relu"))
        if self.self_loop:
            self.active_self_loop_projection = nn.Parameter(torch.Tensor(input_dim, output_dim))
            nn.init.xavier_uniform_(
                self.active_self_loop_projection, gain=nn.init.calculate_gain("relu")
            )
            self.inactive_self_loop_projection = nn.Parameter(torch.Tensor(input_dim, output_dim))
            nn.init.xavier_uniform_(
                self.inactive_self_loop_projection, gain=nn.init.calculate_gain("relu")
            )
        if self.skip_connect:
            self.skip_connect_weight = nn.Parameter(torch.Tensor(output_dim, output_dim))
            nn.init.xavier_uniform_(self.skip_connect_weight, gain=nn.init.calculate_gain("relu"))
            self.skip_connect_bias = nn.Parameter(torch.Tensor(output_dim))
            nn.init.zeros_(self.skip_connect_bias)
        if dropout:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = None
        channels = 1
        kernel_size = 1
        self.composition_conv = torch.nn.Conv1d(
            2, channels, kernel_size, stride=1, padding=int(math.floor(kernel_size / 2))
        )
        torch.nn.Linear(self.output_dim * channels, self.output_dim)
        self.composition_norm = torch.nn.BatchNorm1d(2)

    def propagate(self, snapshot_graph):
        snapshot_graph.update_all(
            lambda x: self.compute_edge_messages(x),
            fn.sum(msg="msg", out="h"),
            self.normalize_node_messages,
        )

    def forward(self, snapshot_graph, H_prev, R_t):
        self.relation_embeddings = R_t
        if self.self_loop:
            active_entity_ids = torch.masked_select(
                torch.arange(
                    0,
                    snapshot_graph.number_of_nodes(),
                    dtype=torch.long,
                    device=snapshot_graph.device,
                ),
                snapshot_graph.in_degrees(range(snapshot_graph.number_of_nodes())) > 0,
            )
            self_loop_messages = torch.mm(
                snapshot_graph.ndata["h"], self.inactive_self_loop_projection
            )
            self_loop_messages[active_entity_ids, :] = torch.mm(
                snapshot_graph.ndata["h"], self.active_self_loop_projection
            )[active_entity_ids, :]
        if len(H_prev) != 0 and self.skip_connect:
            skip_weights = F.sigmoid(
                torch.mm(H_prev, self.skip_connect_weight) + self.skip_connect_bias
            )
        self.propagate(snapshot_graph)
        H_t = snapshot_graph.ndata["h"]
        if len(H_prev) != 0 and self.skip_connect:
            if self.self_loop:
                H_t = H_t + self_loop_messages
            H_t = skip_weights * H_t + (1 - skip_weights) * H_prev
        elif self.self_loop:
            H_t = H_t + self_loop_messages
        if self.activation:
            H_t = self.activation(H_t)
        if self.dropout is not None:
            H_t = self.dropout(H_t)
        snapshot_graph.ndata["h"] = H_t
        return H_t

    # 4.1 通过一维卷积组合源实体和边关系，并投影为邻居消息。
    def compute_edge_messages(self, edges):
        r_t = self.relation_embeddings.index_select(0, edges.data["type"]).view(-1, self.output_dim)
        h_s = edges.src["h"].view(-1, self.output_dim)
        batch_size = h_s.shape[0]
        h_s = h_s.unsqueeze(1)
        r_t = r_t.unsqueeze(1)
        entity_relation_features = torch.cat([h_s, r_t], 1)
        entity_relation_features = self.composition_norm(entity_relation_features)
        edge_messages = self.composition_conv(entity_relation_features)
        edge_messages = edge_messages.view(batch_size, -1)
        edge_messages = torch.mm(edge_messages, self.neighbor_projection)
        return {"msg": edge_messages}

    # 4.1 按节点入度归一化聚合消息。
    def normalize_node_messages(self, entity_nodes):
        return {"h": entity_nodes.data["h"] * entity_nodes.data["norm"]}
