# -*- coding: utf-8 -*-
# 数据加载和预处理的工具函数
# 包括构建词表、数据加载器啥的

import torch
from torch.utils.data import Dataset, DataLoader
import jieba
import pandas as pd
from collections import Counter


class Vocab:
    """词表 —— 把中文词映射成数字，模型只认数字"""

    def __init__(self, texts, max_size=8000, min_freq=2):
        # 先统计词频
        counter = Counter()
        for t in texts:
            counter.update(jieba.cut(t))

        # 按频率排序，只保留出现次数>=min_freq的词，最多max_size个
        self.itos = ["<PAD>", "<UNK>"]  # PAD是填充符，UNK是未知词
        for w, c in counter.most_common():
            if c >= min_freq and len(self.itos) < max_size:
                self.itos.append(w)
        self.stoi = {w: i for i, w in enumerate(self.itos)}  # 词到id的映射

    def encode(self, text, max_len=50):
        """把一句话变成固定长度的数字序列"""
        tokens = list(jieba.cut(text))
        ids = [self.stoi.get(t, self.stoi["<UNK>"]) for t in tokens]
        # 截断或填充到max_len
        ids = ids[:max_len]
        ids += [self.stoi["<PAD>"]] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return len(self.itos)


class SentimentDataset(Dataset):
    """情感分类数据集，继承torch的Dataset类"""

    def __init__(self, csv_path, vocab, max_len=50):
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        self.texts = df["text"].tolist()
        self.labels = df["label"].tolist()
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        # 把文本编码成数字序列
        inputs = self.vocab.encode(text, self.max_len)
        return inputs, torch.tensor(label, dtype=torch.long)


def create_dataloaders(train_csv, val_csv, test_csv, vocab, batch_size=64, max_len=50):
    """创建三个数据加载器，训练/验证/测试各一个"""
    train_ds = SentimentDataset(train_csv, vocab, max_len)
    val_ds = SentimentDataset(val_csv, vocab, max_len)
    test_ds = SentimentDataset(test_csv, vocab, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def build_vocab(train_csv, max_size=8000, min_freq=2):
    """从训练集构建词表"""
    df = pd.read_csv(train_csv, encoding="utf-8-sig")
    texts = df["text"].tolist()
    return Vocab(texts, max_size, min_freq)
