import torch
from torch import nn
from torch.nn import functional as F

# 4.4 卷积预测层，将四路输入堆叠并投影后，与候选实体表计算分数。
class TimeConvTransE(nn.Module):
    def __init__(self, embedding_dim, dropout=0.2):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(4)
        self.convolution = nn.Conv1d(4, 50, 3, padding=1)
        self.convolution_norm = nn.BatchNorm1d(50)
        self.projection = nn.Linear(50 * embedding_dim, embedding_dim)
        self.output_norm = nn.BatchNorm1d(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_s_f,
        r_t,
        linear_time_embeddings,
        periodic_time_embeddings,
        H_t_f,
    ):
        query_features = torch.stack(
            [
                h_s_f.tanh(),
                r_t,
                linear_time_embeddings,
                periodic_time_embeddings,
            ],
            dim=1,
        )
        query_features = self.dropout(self.input_norm(query_features))
        query_features = self.dropout(
            F.relu(self.convolution_norm(self.convolution(query_features)))
        )
        query_features = self.dropout(self.projection(query_features.flatten(1)))
        if self.training and len(query_features) == 1:
            query_features = F.batch_norm(
                query_features,
                self.output_norm.running_mean,
                self.output_norm.running_var,
                self.output_norm.weight,
                self.output_norm.bias,
                training=False,
            )
        else:
            query_features = self.output_norm(query_features)
        return F.relu(query_features) @ H_t_f.tanh().T
