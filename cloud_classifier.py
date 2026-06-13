"""
基于CNN的地基云图分类
==========================
数据集: Clouds Photos (Kaggle)
7类: cirriform, clear sky, cumulonimbus, cumulus, high cumuliform, stratiform, stratocumulus
模型: ResNet-18 (迁移学习) + 数据增强
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models, datasets
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

# ===================== 配置 =====================
DATA_ROOT = Path(r'E:\study\临时\kagglehub\datasets\jockeroika\clouds-photos\versions\1')
OUTPUT_DIR = Path(r'E:\study\临时\results')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 7
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 80
LEARNING_RATE = 0.001
PATIENCE = 12          # 早停耐心值
RANDOM_SEED = 42

CLASS_NAMES = [
    'cirriform', 'clear sky', 'cumulonimbus',
    'cumulus', 'high cumuliform', 'stratiform', 'stratocumulus'
]
CLASS_NAMES_CN = [
    '卷云', '晴空', '积雨云',
    '积云', '高积云', '层云', '层积云'
]

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

print(f"设备: {DEVICE}")
print(f"数据路径: {DATA_ROOT}")


# ===================== 数据预处理 =====================

# 训练集: 数据增强
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 测试集: 仅调整大小和归一化
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 加载数据
train_dir = DATA_ROOT / 'clouds_train'
test_dir = DATA_ROOT / 'clouds_test'

train_dataset = datasets.ImageFolder(str(train_dir), transform=train_transform)
test_dataset = datasets.ImageFolder(str(test_dir), transform=test_transform)

# 再从训练集中分一部分作为验证集
train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size
train_subset, val_subset = torch.utils.data.random_split(
    train_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(RANDOM_SEED)
)

train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True)
val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=0, pin_memory=True)

print(f"训练集: {len(train_subset)} 张, 验证集: {len(val_subset)} 张, 测试集: {len(test_dataset)} 张")
print(f"类别映射: {train_dataset.class_to_idx}")

# 统计各类别样本数
train_counts = {}
for i in range(NUM_CLASSES):
    name = CLASS_NAMES[i]
    train_counts[name] = sum(1 for _, y in train_subset if y == i)
    val_counts = {}
for i in range(NUM_CLASSES):
    val_counts[CLASS_NAMES[i]] = sum(1 for _, y in val_subset if y == i)
print(f"训练集各类别: {train_counts}")
print(f"验证集各类别: {val_counts}")


# ===================== 模型定义 =====================

def create_model():
    """加载预训练ResNet-18并修改最后一层"""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # 冻结前几层参数（前两层冻结，后面的微调）
    # 对于小数据集，冻结更多层可以防止过拟合
    ct = 0
    for child in model.children():
        if ct < 6:  # 冻结前6层（conv1, bn1, layer1, layer2, layer3）
            for param in child.parameters():
                param.requires_grad = False
        ct += 1

    # 替换分类头
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES)
    )
    return model


model = create_model().to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"模型总参数: {total_params:,}")
print(f"可训练参数: {trainable_params:,}")


# ===================== 训练函数 =====================

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for inputs, labels in tqdm(loader, desc='训练'):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='评估'):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc, all_preds, all_labels


# ===================== 训练过程 =====================

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                        lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
)

best_val_loss = float('inf')
best_val_acc = 0.0
patience_counter = 0

train_losses, val_losses = [], []
train_accs, val_accs = [], []

print("\n========== 开始训练 ==========")
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]['lr']

    print(f"Epoch [{epoch+1:2d}/{EPOCHS}]  "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}  "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}  "
          f"LR: {current_lr:.2e}")

    # 早停与最佳模型保存
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), str(OUTPUT_DIR / 'best_model.pth'))
        print(f"  → 保存最佳模型 (Val Loss: {val_loss:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"  → 早停! {PATIENCE}个epoch未改善")
            break

print(f"\n训练结束! 最佳验证准确率: {best_val_acc:.4f}")


# ===================== 测试评估 =====================

print("\n========== 测试集评估 ==========")
model.load_state_dict(torch.load(str(OUTPUT_DIR / 'best_model.pth'), map_location=DEVICE))
test_loss, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion)

# 各类别指标
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average=None, labels=range(NUM_CLASSES)
)

print(f"\n测试集结果:")
print(f"  Accuracy:  {test_acc:.4f}")
print(f"  Avg F1:    {np.mean(f1):.4f}")
print(f"  Avg Precision: {np.mean(precision):.4f}")
print(f"  Avg Recall: {np.mean(recall):.4f}")

print("\n各类别指标:")
print(f"{'类别':<20} {'Precision':<12} {'Recall':<12} {'F1-score':<12} {'样本数':<8}")
print("-" * 64)
for i in range(NUM_CLASSES):
    n_samples = sum(1 for y in y_true if y == i)
    print(f"{CLASS_NAMES_CN[i]:<12} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f} {n_samples:<8}")

# 混淆矩阵
cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
print("\n混淆矩阵:")
print("      " + "  ".join(f"{c:<8}" for c in CLASS_NAMES_CN))
for i in range(NUM_CLASSES):
    print(f"{CLASS_NAMES_CN[i]:<4} " + "  ".join(f"{cm[i,j]:<8}" for j in range(NUM_CLASSES)))

# 保存指标到JSON
metrics = {
    'test_accuracy': float(test_acc),
    'test_loss': float(test_loss),
    'avg_precision': float(np.mean(precision)),
    'avg_recall': float(np.mean(recall)),
    'avg_f1': float(np.mean(f1)),
    'per_class': {}
}
for i in range(NUM_CLASSES):
    metrics['per_class'][CLASS_NAMES[i]] = {
        'precision': float(precision[i]),
        'recall': float(recall[i]),
        'f1': float(f1[i]),
        'samples': int(sum(1 for y in y_true if y == i))
    }
with open(str(OUTPUT_DIR / 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)


# ===================== 可视化 =====================

plt.rcParams['font.family'] = 'sans-serif'
# 尝试中文字体
for font_name in ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']:
    try:
        plt.rcParams['font.sans-serif'] = [font_name]
        plt.rcParams['axes.unicode_minus'] = False
        fig_test, ax = plt.subplots(figsize=(4, 3))
        ax.set_title('中文测试')
        plt.close(fig_test)
        print(f"使用字体: {font_name}")
        break
    except Exception:
        continue


def plot_loss_curve():
    """绘制训练和验证损失曲线"""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss', linewidth=2, color='#2196F3')
    plt.plot(val_losses, label='Validation Loss', linewidth=2, color='#FF5722', linestyle='--')
    plt.xlabel('Epoch', fontsize=13)
    plt.ylabel('Loss', fontsize=13)
    plt.title('Training and Validation Loss Curves', fontsize=15, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(OUTPUT_DIR / 'loss_curve.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("损失曲线已保存")


def plot_accuracy_curve():
    """绘制训练和验证准确率曲线"""
    plt.figure(figsize=(10, 5))
    plt.plot(train_accs, label='Training Accuracy', linewidth=2, color='#4CAF50')
    plt.plot(val_accs, label='Validation Accuracy', linewidth=2, color='#FF9800', linestyle='--')
    plt.xlabel('Epoch', fontsize=13)
    plt.ylabel('Accuracy', fontsize=13)
    plt.title('Training and Validation Accuracy Curves', fontsize=15, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(OUTPUT_DIR / 'accuracy_curve.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("准确率曲线已保存")


def plot_confusion_matrix():
    """绘制混淆矩阵热力图"""
    from sklearn.utils.multiclass import unique_labels
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, shrink=0.8)

    classes = CLASS_NAMES_CN
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, fontsize=11)
    ax.set_yticklabels(classes, fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=13)
    ax.set_ylabel('True Label', fontsize=13)
    ax.set_title('Confusion Matrix', fontsize=15, fontweight='bold')

    # 显示数值
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11)
    fig.tight_layout()
    fig.savefig(str(OUTPUT_DIR / 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("混淆矩阵已保存")


def plot_sample_predictions():
    """展示部分测试样本的预测结果"""
    # 获取一批测试样本
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    images, labels = images[:16], labels[:16]

    model.eval()
    with torch.no_grad():
        outputs = model(images.to(DEVICE))
        _, preds = torch.max(outputs, 1)
        preds = preds.cpu()

    # 反归一化显示
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for idx in range(16):
        row, col = idx // 4, idx % 4
        ax = axes[row, col]

        img = images[idx].cpu().numpy().transpose(1, 2, 0)
        img = img * std + mean
        img = np.clip(img, 0, 1)

        ax.imshow(img)
        true_name = CLASS_NAMES_CN[labels[idx]]
        pred_name = CLASS_NAMES_CN[preds[idx]]
        color = 'green' if labels[idx] == preds[idx] else 'red'
        ax.set_title(f'True: {true_name}\nPred: {pred_name}',
                     fontsize=9, color=color, fontweight='bold')
        ax.axis('off')

    plt.suptitle('Test Set Predictions (Green=Correct, Red=Wrong)',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(str(OUTPUT_DIR / 'sample_predictions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("样本预测图已保存")


# 生成所有图表
print("\n========== 生成可视化图表 ==========")
plot_loss_curve()
plot_accuracy_curve()
plot_confusion_matrix()
plot_sample_predictions()

# 生成分类报告文本
report = classification_report(y_true, y_pred, target_names=CLASS_NAMES_CN, digits=4)
with open(str(OUTPUT_DIR / 'classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)

print(f"\n所有结果已保存至: {OUTPUT_DIR}")
print("""
========================================
  训练完成!
  结果文件:
    - best_model.pth        (最佳模型权重)
    - loss_curve.png        (损失曲线)
    - accuracy_curve.png    (准确率曲线)
    - confusion_matrix.png  (混淆矩阵)
    - sample_predictions.png (预测样本展示)
    - metrics.json          (评估指标)
    - classification_report.txt (分类报告)
========================================
""")
