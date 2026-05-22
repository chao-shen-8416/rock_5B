
import matplotlib.pyplot as plt
import json
import os

# 日志和图片输出目录
LOG_DIR = os.path.join("logs", "train.log")
os.makedirs(LOG_DIR, exist_ok=True)

# 日志文件路径
LOG_PATH = os.path.join(LOG_DIR, "train_log.json")

if not os.path.exists(LOG_PATH):
    print(f"找不到 {LOG_PATH}，请先在训练脚本里保存训练日志！")
    exit(1)

with open(LOG_PATH, "r", encoding="utf-8") as f:
    log = json.load(f)

train_losses = log["train_losses"]
val_losses = log["val_losses"]
train_accs = log["train_accs"]
val_accs = log["val_accs"]
test_loss = log.get("test_loss")
test_acc = log.get("test_acc")

# 画 loss 曲线并保存
plt.figure()
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss Curve')
if test_loss is not None:
    plt.text(0.02, 0.02, f"Test Loss: {test_loss:.4f}", transform=plt.gca().transAxes)
    plt.axhline(test_loss, color='red', linestyle='--', linewidth=1.2, label='Test Loss')
    plt.legend()
loss_fig_path = os.path.join(LOG_DIR, "loss_curve.png")
plt.savefig(loss_fig_path)
print(f"Loss 曲线已保存到 {loss_fig_path}")
plt.show()

# 画 acc 曲线并保存
plt.figure()
plt.plot(train_accs, label='Train Acc')
plt.plot(val_accs, label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Accuracy Curve')
if test_acc is not None:
    plt.text(0.02, 0.02, f"Test Acc: {test_acc:.4f}", transform=plt.gca().transAxes)
    plt.axhline(test_acc, color='red', linestyle='--', linewidth=1.2, label='Test Acc')
    plt.legend()
acc_fig_path = os.path.join(LOG_DIR, "acc_curve.png")
plt.savefig(acc_fig_path)
print(f"Accuracy 曲线已保存到 {acc_fig_path}")
if test_loss is not None and test_acc is not None:
    print(f"Test: loss={test_loss:.4f}, acc={test_acc:.4f}")
plt.show()
