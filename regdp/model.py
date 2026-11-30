import torch
from torch import nn
from torch.nn import functional as F
from regdp.layers import CompGCNLayer
from regdp.decoder import TimeConvTransE


def _advance_decoder_initialization(channels, embedding_dim):
    nn.Conv1d(channels, 50, 3, padding=1)
    nn.Linear(50 * embedding_dim, embedding_dim)


def write_shared_entity_embeddings(H_t, subject_ids, h_s_f):
    last_query_indices = torch.full((len(H_t),), -1, device=subject_ids.device, dtype=torch.long)
    query_positions = torch.arange(len(subject_ids), device=subject_ids.device)
    last_query_indices.scatter_reduce_(
        0, subject_ids, query_positions, reduce="amax", include_self=True
    )
    updated_entity_ids = (last_query_indices >= 0).nonzero(as_tuple=True)[0]
    H_t_f = H_t.clone()
    H_t_f[updated_entity_ids] = h_s_f[last_query_indices[updated_entity_ids]]
    return H_t_f


# 论文 4.1—4.4，依次执行演化图编码、双通道检索、演化感知提示生成和实体预测。
class ReGDP(nn.Module):
    def __init__(
        self,
        num_entities,
        num_relations,
        embedding_dim=200,
        num_layers=2,
        dropout=0.2,
        te_topk=50,
        semantic_neighbor_ids=None,
        es=True,
        te=True,
        attention=True,
        gate=True,
        normalize=True,
        time_interval=24,
        attention_dropout=0.2,
    ):
        super().__init__()
        self.num_entities, self.num_relations = (num_entities, num_relations)
        self.embedding_dim, self.te_topk = (embedding_dim, te_topk)
        self.es, self.te, self.attention, self.gate = (es, te, attention, gate)
        self.use_normalization = normalize
        self.entity_embeddings = nn.Parameter(torch.empty(num_entities, embedding_dim))
        self.relation_embeddings = nn.Parameter(torch.empty(2 * num_relations, embedding_dim))
        nn.init.normal_(self.entity_embeddings)
        nn.init.xavier_normal_(self.relation_embeddings)
        self.graph_layers = nn.ModuleList(
            [
                CompGCNLayer(
                    embedding_dim,
                    embedding_dim,
                    2 * num_relations,
                    activation=F.relu,
                    dropout=dropout,
                    self_loop=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.entity_gru = nn.GRUCell(embedding_dim, embedding_dim)
        self.relation_gru = nn.GRUCell(2 * embedding_dim, embedding_dim)
        self.query_projection = nn.Linear(embedding_dim, embedding_dim)
        self.key_projections = nn.ModuleDict(
            {c: nn.Linear(embedding_dim, embedding_dim) for c in ("te", "es")}
        )
        self.value_projections = nn.ModuleDict(
            {c: nn.Linear(embedding_dim, embedding_dim) for c in ("te", "es")}
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(3 * embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 2 * embedding_dim),
            nn.Sigmoid(),
        )
        self.register_buffer("semantic_neighbor_ids", semantic_neighbor_ids, persistent=False)
        if es and semantic_neighbor_ids is None:
            raise ValueError("Semantic channel requires description-based neighbors")
        _advance_decoder_initialization(2, embedding_dim)
        self.linear_time_weight = nn.Parameter(torch.randn(1, self.embedding_dim))
        self.linear_time_bias = nn.Parameter(torch.randn(1, self.embedding_dim))
        self.periodic_time_weight = nn.Parameter(torch.randn(1, self.embedding_dim))
        self.periodic_time_bias = nn.Parameter(torch.randn(1, self.embedding_dim))
        self.entity_decoder = TimeConvTransE(self.embedding_dim, dropout)
        _advance_decoder_initialization(4, embedding_dim)
        self.time_interval = time_interval
        self.attention_dropout = attention_dropout
        self.stage = 3
        for layer in self.graph_layers:
            layer.activation = F.rrelu

    def normalize_embeddings(self, embeddings):
        return F.normalize(embeddings, dim=-1) if self.use_normalization else embeddings

    # 4.1 EGE，按历史快照更新实体与关系，最后一张图的实体 GRU 在提示融合后执行。
    def encode_history(self, history_graphs):
        if not history_graphs:
            raise ValueError("Historical graph sequence is empty")
        H_t, R_t = (
            self.normalize_embeddings(self.entity_embeddings),
            self.relation_embeddings,
        )
        for snapshot_index, snapshot_graph in enumerate(history_graphs):
            # 4.1 汇聚每类关系关联的实体，形成关系 GRU 的上下文输入。
            relation_context = H_t.new_zeros((2 * self.num_relations, self.embedding_dim))
            for relation_id, entity_ids in snapshot_graph.relation_entities:
                relation_context[relation_id] = H_t[entity_ids].mean(0)
            R_t = self.normalize_embeddings(
                self.relation_gru(torch.cat([relation_context, self.relation_embeddings], -1), R_t)
            )
            with snapshot_graph.local_scope():
                snapshot_graph.ndata["h"] = H_t
                for graph_layer in self.graph_layers:
                    graph_layer(snapshot_graph, [], R_t)
                H_compgcn = snapshot_graph.ndata["h"]
            if snapshot_index == len(history_graphs) - 1:
                self.previous_entity_embeddings = H_t
                return (H_compgcn, R_t)
            H_t = self.normalize_embeddings(
                self.entity_gru(self.normalize_embeddings(H_compgcn), H_t)
            )

    # 4.2.1 DCR 的 TE 通道，在历史动态图表示中检索余弦相似的实体并排除自身。
    def retrieve_temporal_neighbors(self, H_t, subject_ids):
        neighbor_count = min(self.te_topk, len(H_t) - 1)
        if neighbor_count < 1:
            raise ValueError("Temporal retrieval requires at least two entities")
        with torch.no_grad():
            H_normalized = F.normalize(H_t, dim=-1)
            neighbor_chunks = []
            for subject_chunk in subject_ids.split(256):
                similarity_scores = H_normalized[subject_chunk] @ H_normalized.T
                similarity_scores.scatter_(1, subject_chunk[:, None], float("-inf"))
                neighbor_chunks.append(similarity_scores.topk(neighbor_count, dim=-1).indices)
        return torch.cat(neighbor_chunks)

    # 4.3 EPG，主体与关系共同构造 Query，检索邻居提供 Key 和 Value。
    def generate_channel_prompt(self, H_t, r_t, subject_ids, neighbor_ids, channel):
        X_c = H_t[neighbor_ids]
        h_s_r = H_t[subject_ids] + r_t if self.attention else H_t[subject_ids]
        Q = self.query_projection(h_s_r).unsqueeze(1)
        K, V = (
            self.key_projections[channel](X_c),
            self.value_projections[channel](X_c),
        )
        # 4.3 缩放点积注意力，权重 dropout 后生成通道提示并进行 LayerNorm。
        attention_weights = (Q @ K.transpose(1, 2) / self.embedding_dim ** 0.5).softmax(-1)
        attention_weights = F.dropout(
            attention_weights, p=self.attention_dropout, training=self.training
        )
        return F.layer_norm((attention_weights @ V).squeeze(1), (self.embedding_dim,))

    # 4.3 动态融合门控制 TE 与 ES 提示的增强强度，并残差加回主体表示。
    def enhance_entity_embeddings(self, H_t, R_t, queries):
        subject_ids, r_t = (queries[:, 0], R_t[queries[:, 1]])
        h_s = H_t[subject_ids]
        p_te, p_es = (
            torch.zeros_like(h_s),
            torch.zeros_like(h_s),
        )
        if self.te:
            p_te = self.generate_channel_prompt(
                H_t,
                r_t,
                subject_ids,
                self.retrieve_temporal_neighbors(H_t, subject_ids),
                "te",
            )
        # 4.2.2 ES 读取固定语义邻居编号，聚合的是这些实体的动态图表示。
        if self.es:
            p_es = self.generate_channel_prompt(
                H_t,
                r_t,
                subject_ids,
                self.semantic_neighbor_ids[subject_ids],
                "es",
            )
        if self.gate:
            g_1, g_2 = self.fusion_gate(torch.cat([h_s, p_te, p_es], -1)).chunk(2, -1)
            h_s_f = h_s + g_1 * p_te + g_2 * p_es
            return h_s_f
        return h_s + p_te + p_es

    # 4.3 将增强表示写回共享候选表，每个主体采用当前批次最后一次写入。
    def build_query_and_candidate_embeddings(self, H_t, R_t, queries):
        h_s_f = self.enhance_entity_embeddings(H_t, R_t, queries)
        H_t_f = write_shared_entity_embeddings(H_t, queries[:, 0], h_s_f)
        H_t_f = self.normalize_embeddings(
            self.entity_gru(
                self.normalize_embeddings(F.relu(H_t_f)),
                self.previous_entity_embeddings,
            )
        )
        return (H_t_f[queries[:, 0]], H_t_f)

    # 4.4 当前实现采用 TimeConvTransE，将实体、关系与两路时间编码共同用于预测。
    def score_entities(self, H_t, R_t, queries):
        h_s_f, H_t_f = self.build_query_and_candidate_embeddings(H_t, R_t, queries)
        time_index = (queries[:, 3] // self.time_interval).float()[:, None]
        linear_time_embeddings = self.linear_time_weight * time_index + self.linear_time_bias
        periodic_time_embeddings = (
            self.periodic_time_weight * time_index + self.periodic_time_bias
        ).sin()
        logits = self.entity_decoder(
            h_s_f,
            R_t[queries[:, 1]],
            linear_time_embeddings,
            periodic_time_embeddings,
            H_t_f,
        )
        return F.log_softmax(logits, dim=-1)
