# -*- coding: utf-8 -*-
# LSTM情感分类模型
# 一个基础版，一个改进版，方便对比效果

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 基础LSTM —— 先搭个简单的试试效果
# ============================================================

class BaseLSTM(nn.Module):
    """最基础的LSTM分类器，就一层单向LSTM加一个全连接层"""

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64,
                 num_layers=1, num_classes=2, pad_idx=0):
        super(BaseLSTM, self).__init__()

        # 词嵌入层，把每个词变成向量
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        # 单层单向LSTM
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=False)

        # 最后接一个全连接层做二分类
        self.fc = nn.Linear(hidden_dim, num_classes)

        # 加个dropout防止过拟合
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # x形状: (batch, seq_len)
        emb = self.embedding(x)                        # → (batch, seq_len, embed_dim)
        lstm_out, (h_n, c_n) = self.lstm(emb)          # → (batch, seq_len, hidden)
        last_hidden = lstm_out[:, -1, :]                # 取最后时刻的输出作为句子表示
        last_hidden = self.dropout(last_hidden)
        logits = self.fc(last_hidden)                   # → (batch, 2)
        return logits


# ============================================================
# 改进LSTM —— 加了很多东西，希望效果更好
# 改进点：
#   1. 用双向LSTM，能同时看到上下文
#   2. 堆了两层LSTM，增加模型深度
#   3. 隐藏维度从64提到256
#   4. 加了注意力机制，让模型关注重要的词
#   5. 分类器也从一层改成两层
# ============================================================

class Attention(nn.Module):
    """加性注意力 —— 让模型学会关注更重要的词"""

    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        # 注意这里输入是hidden_dim*2，因为双向LSTM输出是拼接的
        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        # v是随机初始化的参数，训练过程中会自己学
        self.v = nn.Parameter(torch.randn(hidden_dim))

    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden_dim * 2)
        energy = torch.tanh(self.attn(lstm_output))     # 先过一层线性变换+tanh
        energy = energy @ self.v                         # 和v做点积得到注意力分数
        attn_weights = F.softmax(energy, dim=1)          # softmax归一化成权重
        # 用权重对所有时刻的输出加权求和
        context = torch.bmm(attn_weights.unsqueeze(1), lstm_output)
        return context.squeeze(1), attn_weights


class ImprovedLSTM(nn.Module):
    """改进版的LSTM，加入了双向、多层、注意力等机制"""

    def __init__(self, vocab_size, embed_dim=256, hidden_dim=256,
                 num_layers=2, num_classes=2, pad_idx=0, dropout=0.4):
        super(ImprovedLSTM, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        # 双层双向LSTM，层之间加dropout
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0)

        # 注意力层
        self.attention = Attention(hidden_dim)

        # 两层全连接做分类，比一层表达能力更强
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        emb = self.embedding(x)
        emb = self.dropout(emb)                          # embedding后面也加个dropout
        lstm_out, (h_n, c_n) = self.lstm(emb)            # → (batch, seq_len, hidden*2)
        context, attn_weights = self.attention(lstm_out)  # 注意力加权求和
        logits = self.fc(context)
        return logits
