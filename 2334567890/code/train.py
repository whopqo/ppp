# -*- coding: utf-8 -*-
# 训练和评估两个LSTM模型，生成对比结果
# 一个是基础版，一个是改进版，跑完比较两者的差距

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")  # 不弹窗，直接保存图片
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os
import time

from model import BaseLSTM, ImprovedLSTM
from utils import build_vocab, create_dataloaders

# 设置中文字体，不然图表里的中文会变成方块
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 训练参数（这些都可以调，我试了几组选了个差不多的）
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
MAX_LEN = 50
EPOCHS = 20
LR = 0.001
PAD_IDX = 0

# 切到脚本所在目录，方便用相对路径
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def train_epoch(model, loader, criterion, optimizer, device):
    """跑一个epoch的训练"""
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for inputs, labels in tqdm(loader, desc="  Training", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(loader), acc


def evaluate(model, loader, criterion, device):
    """在验证集或测试集上评估模型"""
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    # 算一堆指标
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="macro")
    rec = recall_score(all_labels, all_preds, average="macro")
    f1 = f1_score(all_labels, all_preds, average="macro")
    cm = confusion_matrix(all_labels, all_preds)

    return total_loss / len(loader), acc, prec, rec, f1, cm


def train_model(model, train_loader, val_loader, model_name, epochs=EPOCHS):
    """完整的训练流程，包含学习率调度和模型保存"""
    print(f"\n{'='*60}")
    print(f"正在训练: {model_name}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")

    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    # 当验证损失不下降时自动降低学习率
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = 0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        start = time.time()

        # 训练+验证
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc, _, _, _, _ = evaluate(model, val_loader, criterion, DEVICE)

        scheduler.step(val_loss)
        elapsed = time.time() - start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), f"../models/{model_name}.pth")
            marker = " ← 最佳"

        print(f"  Epoch {epoch:2d}/{epochs} | "
              f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
              f"Val Loss {val_loss:.4f} Acc {val_acc:.4f} | "
              f"耗时 {elapsed:.1f}s{marker}")

    print(f"\n  最佳验证准确率: {best_acc:.4f} (第{best_epoch}轮)")
    print(f"  模型保存到: ../models/{model_name}.pth")

    # 加载最佳模型用于后续测试
    model.load_state_dict(torch.load(f"../models/{model_name}.pth"))
    return model, history


def plot_training_curves(base_hist, imp_hist, save_path):
    """画训练曲线对比图 —— 左边loss右边acc"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(base_hist["train_loss"]) + 1)

    # 损失曲线
    ax = axes[0]
    ax.plot(epochs, base_hist["train_loss"], "b-", label="Base LSTM 训练loss", linewidth=1.5)
    ax.plot(epochs, base_hist["val_loss"], "b--", label="Base LSTM 验证loss", linewidth=1.5)
    ax.plot(epochs, imp_hist["train_loss"], "r-", label="Improved LSTM 训练loss", linewidth=1.5)
    ax.plot(epochs, imp_hist["val_loss"], "r--", label="Improved LSTM 验证loss", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("损失曲线对比 —— Base LSTM vs Improved LSTM")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 准确率曲线
    ax = axes[1]
    ax.plot(epochs, base_hist["train_acc"], "b-", label="Base LSTM 训练acc", linewidth=1.5)
    ax.plot(epochs, base_hist["val_acc"], "b--", label="Base LSTM 验证acc", linewidth=1.5)
    ax.plot(epochs, imp_hist["train_acc"], "r-", label="Improved LSTM 训练acc", linewidth=1.5)
    ax.plot(epochs, imp_hist["val_acc"], "r--", label="Improved LSTM 验证acc", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("准确率曲线对比 —— Base LSTM vs Improved LSTM")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  训练曲线图已保存: {save_path}")


def plot_confusion_matrices(base_cm, imp_cm, save_path):
    """画混淆矩阵对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, cm, title in [
        (axes[0], base_cm, "Base LSTM 混淆矩阵"),
        (axes[1], imp_cm, "Improved LSTM 混淆矩阵")
    ]:
        im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["负面", "正面"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["负面", "正面"])

        # 在每个格子里写上数字
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                        fontsize=16, fontweight="bold",
                        color="white" if cm[i][j] > cm.max() / 2 else "black")
        plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  混淆矩阵图已保存: {save_path}")


def plot_metrics_bar(base_metrics, imp_metrics, save_path):
    """画指标对比柱状图"""
    labels = ["准确率", "精确率", "召回率", "F1分数"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, base_metrics, width, label="Base LSTM", color="#5B9BD5", edgecolor="white")
    bars2 = ax.bar(x + width / 2, imp_metrics, width, label="Improved LSTM", color="#ED7D31", edgecolor="white")

    # 在柱子上标数值
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=10)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Score")
    ax.set_title("测试集评估指标对比 —— Base LSTM vs Improved LSTM")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  指标对比图已保存: {save_path}")


def print_comparison(name1, metrics1, params1, name2, metrics2, params2):
    """打印一个对比表格，方便直接看结果"""
    print(f"\n{'='*70}")
    print(f"模型对比分析")
    print(f"{'='*70}")
    print(f"{'指标':<15} {'Base LSTM':>18} {'Improved LSTM':>18} {'提升':>12}")
    print(f"{'-'*65}")
    metric_names = ["准确率", "精确率", "召回率", "F1分数"]
    for i, name in enumerate(metric_names):
        diff = metrics2[i] - metrics1[i]
        print(f"{name:<15} {metrics1[i]:>18.4f} {metrics2[i]:>18.4f} {diff:>+11.4f}")
    print(f"{'-'*65}")
    print(f"{'参数量':<15} {params1:>18,} {params2:>18,} {params2-params1:>+11,}")
    print(f"{'='*70}")


def main():
    print("=" * 60)
    print("LSTM情感分类 —— 模型训练与对比实验")
    print(f"使用设备: {DEVICE}")
    print("=" * 60)

    # 第一步：构建词表（只用训练集，避免信息泄露）
    print("\n构建词表...")
    vocab = build_vocab("../data/train.csv", max_size=8000, min_freq=2)
    print(f"  词表大小: {len(vocab)} 个词")

    # 第二步：创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(
        "../data/train.csv", "../data/val.csv", "../data/test.csv",
        vocab, batch_size=BATCH_SIZE, max_len=MAX_LEN
    )
    print(f"  训练批数: {len(train_loader)}, 验证批数: {len(val_loader)}, 测试批数: {len(test_loader)}")

    # ---- 训练基础LSTM ----
    base_model = BaseLSTM(
        vocab_size=len(vocab), embed_dim=64, hidden_dim=64,
        num_layers=1, num_classes=2, pad_idx=PAD_IDX
    )
    base_model, base_hist = train_model(base_model, train_loader, val_loader, "base_lstm")

    # ---- 训练改进LSTM ----
    imp_model = ImprovedLSTM(
        vocab_size=len(vocab), embed_dim=256, hidden_dim=256,
        num_layers=2, num_classes=2, pad_idx=PAD_IDX, dropout=0.4
    )
    imp_model, imp_hist = train_model(imp_model, train_loader, val_loader, "improved_lstm")

    # ---- 在测试集上最终评估 ----
    print(f"\n{'='*60}")
    print("测试集最终评估")
    print(f"{'='*60}")

    criterion = nn.CrossEntropyLoss()
    base_test_loss, base_test_acc, base_prec, base_rec, base_f1, base_cm = \
        evaluate(base_model, test_loader, criterion, DEVICE)
    imp_test_loss, imp_test_acc, imp_prec, imp_rec, imp_f1, imp_cm = \
        evaluate(imp_model, test_loader, criterion, DEVICE)

    base_metrics = [base_test_acc, base_prec, base_rec, base_f1]
    imp_metrics = [imp_test_acc, imp_prec, imp_rec, imp_f1]
    base_params = sum(p.numel() for p in base_model.parameters())
    imp_params = sum(p.numel() for p in imp_model.parameters())

    print(f"  Base LSTM     → Acc: {base_test_acc:.4f}, Prec: {base_prec:.4f}, Rec: {base_rec:.4f}, F1: {base_f1:.4f}")
    print(f"  Improved LSTM → Acc: {imp_test_acc:.4f}, Prec: {imp_prec:.4f}, Rec: {imp_rec:.4f}, F1: {imp_f1:.4f}")

    print_comparison("Base LSTM", base_metrics, base_params,
                     "Improved LSTM", imp_metrics, imp_params)

    # ---- 生成结果图表 ----
    print(f"\n生成对比图表...")
    plot_training_curves(base_hist, imp_hist, "../results/training_curves.png")
    plot_confusion_matrices(base_cm, imp_cm, "../results/confusion_matrices.png")
    plot_metrics_bar(base_metrics, imp_metrics, "../results/metrics_comparison.png")

    # ---- 保存评估结果到JSON，方便后续查看 ----
    import json
    results = {
        "base_lstm": {
            "accuracy": float(base_test_acc), "precision": float(base_prec),
            "recall": float(base_rec), "f1": float(base_f1),
            "params": base_params,
            "history": {k: [float(x) for x in v] for k, v in base_hist.items()}
        },
        "improved_lstm": {
            "accuracy": float(imp_test_acc), "precision": float(imp_prec),
            "recall": float(imp_rec), "f1": float(imp_f1),
            "params": imp_params,
            "history": {k: [float(x) for x in v] for k, v in imp_hist.items()}
        }
    }
    with open("../results/eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print("全部完成！")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
