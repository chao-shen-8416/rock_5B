import argparse
import numpy as np
import torch
from model import SignBLSTM

def main():
    parser = argparse.ArgumentParser(description="PyTorch 单样本推理")
    parser.add_argument("--model", default="models/signblstm_best.pth")
    parser.add_argument("--input_npy", required=True, help="输入 .npy 文件 (40,138)")
    args = parser.parse_args()

    # 加载模型
    checkpoint = torch.load(args.model, map_location="cpu")
    input_dim = checkpoint["input_dim"]
    num_classes = checkpoint["num_classes"]
    hidden_dim = checkpoint["hidden_dim"]
    model = SignBLSTM(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 加载输入
    x = np.load(args.input_npy)
    if x.ndim == 3:
        x = x[0]
    if x.shape[-1] != input_dim:
        raise ValueError(f"输入维度不匹配，期望 {input_dim}，实际 {x.shape[-1]}")
    # 若输入未归一化，需加载 mean/std 做归一化；这里假设已归一化
    x = torch.from_numpy(x).float().unsqueeze(0)  # (1,40,138)

    with torch.no_grad():
        out = model(x)
        prob = torch.softmax(out, dim=1).squeeze()

    pred_id = torch.argmax(prob).item()
    pred_prob = prob[pred_id].item()
    print(f"Predict: class={pred_id}, prob={pred_prob:.4f}")

if __name__ == "__main__":
    main()