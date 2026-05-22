import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from model import SignBLSTM

DATASET_DIR = "data/processed/final_blstm_dataset"

def load_json(path):
    # with ... as ...: 是“安全打开文件”的写法，用完自动关闭文件，不容易出资源问题
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    # 1) 拼接出各个文件的路径（用 join 避免手写路径出错）
    train_x_path = os.path.join(DATASET_DIR, "train", "train_data.npy")
    train_y_path = os.path.join(DATASET_DIR, "train", "train_labels.npy")
    val_x_path = os.path.join(DATASET_DIR, "val", "val_data.npy")
    val_y_path = os.path.join(DATASET_DIR, "val", "val_labels.npy")
    # ===== 测试集相关（只在训练结束后做最终评估，不参与调参） =====
    test_x_path = os.path.join(DATASET_DIR, "test", "test_data.npy")
    test_y_path = os.path.join(DATASET_DIR, "test", "test_labels.npy")
    label2class_path = os.path.join(DATASET_DIR, "meta", "label2class.json")

    # 2) 读取 npy（numpy 的二进制数组文件）
    x_train = np.load(train_x_path)
    y_train = np.load(train_y_path)
    x_val = np.load(val_x_path)
    y_val = np.load(val_y_path)
    # ===== 测试集读取 =====
    x_test = np.load(test_x_path)
    y_test = np.load(test_y_path)

    # 3) 读取类别数（模型最后一层输出必须等于类别数）
    label2class = load_json(label2class_path)
    num_classes = len(label2class)

    # 4) 打印形状：这是在“确认数据没读错、维度对”
    print("x_train shape:", x_train.shape)
    print("y_train shape:", y_train.shape)
    print("x_val   shape:", x_val.shape)
    print("y_val   shape:", y_val.shape)
    # ===== 测试集形状检查 =====
    print("x_test  shape:", x_test.shape)
    print("y_test  shape:", y_test.shape)
    print("num_classes:", num_classes)

    # 5) 再做一个非常关键的检查：标签里到底有哪些类别编号
    print("train labels unique:", np.unique(y_train))
    print("val labels unique:", np.unique(y_val))
    # ===== 测试集标签范围检查 =====
    print("test labels unique:", np.unique(y_test))

    # 6) 检查模型能不能前向（不训练，只是跑一下，看维度是否匹配）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignBLSTM(input_dim=x_train.shape[-1], hidden_dim=192, num_classes=num_classes).to(device)

    xb = torch.from_numpy(x_train[:4]).float().to(device)  # 取4条样本做测试
    with torch.no_grad():  # no_grad: 不算梯度，省显存/省时间
        logits = model(xb)

    print("model forward logits shape:", logits.shape)
    print("device:", device)

    # 7) 把 numpy 数据转成 Tensor，并创建 DataLoader（自动分 batch，打乱顺序）
    batch_size = 64  # 一次喂给模型多少个样本（优化）
    x_train_t = torch.from_numpy(x_train).float().to(device)
    y_train_t = torch.from_numpy(y_train).long().to(device)
    x_val_t = torch.from_numpy(x_val).float().to(device)
    y_val_t = torch.from_numpy(y_val).long().to(device)
    # ===== 测试集张量化 =====
    x_test_t = torch.from_numpy(x_test).float().to(device)
    y_test_t = torch.from_numpy(y_test).long().to(device)

    train_dataset = TensorDataset(x_train_t, y_train_t)
    val_dataset = TensorDataset(x_val_t, y_val_t)
    # ===== 测试集 DataLoader（只用于最终评估） =====
    test_dataset = TensorDataset(x_test_t, y_test_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 8) 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True, min_lr=1e-6)

    # 8.1) 准备“模型权重”保存位置（部署时就用这里导出的 .pth）
    # - best：验证集指标最好的那一版（推荐用于部署）
    # - last：最后一个 epoch 的那一版（便于对照/复现实验）
    ckpt_dir = "models"
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, "signblstm_best.pth")
    last_ckpt_path = os.path.join(ckpt_dir, "signblstm_last.pth")
    best_val_acc = -1.0

    # 9) 训练和验证循环
    num_epochs = 50
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * yb.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == yb).sum().item()
            train_total += yb.size(0)

        avg_train_loss = train_loss / train_total
        train_acc = train_correct / train_total

        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * yb.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == yb).sum().item()
                val_total += yb.size(0)
        avg_val_loss = val_loss / val_total
        val_acc = val_correct / val_total

        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f} train_acc={train_acc:.4f} | val_loss={avg_val_loss:.4f} val_acc={val_acc:.4f}")
        # 调整学习率
        scheduler.step(val_acc)

        # 9.1) 保存 best 权重：只要验证集准确率更高就覆盖保存
        # 说明：这里保存的是一个 checkpoint（包含模型参数 + 关键配置），部署时无需再猜输入维度/类别数
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": int(x_train.shape[-1]),
                    "hidden_dim": 192,
                    "num_layers": 2,
                    "num_classes": int(num_classes),
                    "best_val_acc": float(best_val_acc),
                },
                best_ckpt_path,
            )
            print(f"✅ 已保存 best 权重 -> {best_ckpt_path} (best_val_acc={best_val_acc:.4f})")
# 以下是为了可视化处理所写，无需学习------------------------------------------------------------------------------------------------

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

    # 训练循环结束后，保存 loss/acc 曲线数据到 json 文件，便于后续可视化

# 以上是为了可视化处理所写，无需学习------------------------------------------------------------------------------------------------

    # 10) 测试集评估（只在训练结束后评一次，不参与调参）
    # 10.1) 为了部署更稳，测试集评估默认加载 best 权重再评估
    if os.path.exists(best_ckpt_path):
        best_ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])
        print(f"📦 已加载 best 权重用于测试评估: {best_ckpt_path}")

    # 10.2) 同时保存 last 权重（训练最后一轮）
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": int(x_train.shape[-1]),
            "hidden_dim": 192,
            "num_layers": 2,
            "num_classes": int(num_classes),
        },
        last_ckpt_path,
    )
    print(f"💾 已保存 last 权重 -> {last_ckpt_path}")

    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb)
            loss = criterion(logits, yb)
            test_loss += loss.item() * yb.size(0)
            preds = torch.argmax(logits, dim=1)
            test_correct += (preds == yb).sum().item()
            test_total += yb.size(0)
    avg_test_loss = test_loss / test_total
    test_acc = test_correct / test_total
    print(f"TEST: loss={avg_test_loss:.4f} acc={test_acc:.4f}")

    log_dir = os.path.join("logs", "train.log")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "train_log.json")
    log_dict = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        # ===== 测试集指标（只用于最终汇报） =====
        "test_loss": avg_test_loss,
        "test_acc": test_acc
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_dict, f, ensure_ascii=False, indent=2)
    print(f"训练日志已保存到 {log_path}，可用 plot_train_log.py 画图！")

if __name__ == "__main__":
    main()
    