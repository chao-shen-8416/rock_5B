import argparse
import json
import os
import sys

import numpy as np
import torch
from typing import Tuple

# 兼容两种运行方式：
# 1) 在项目根目录下：python -m src.src_rock.export_onnx
# 2) 直接运行脚本：python src\src_rock\export_onnx.py
try:
    from ..src_core.model import SignBLSTM
except ImportError:  # pragma: no cover
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from src.src_core.model import SignBLSTM


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_checkpoint_state_dict(ckpt_path: str, device: torch.device) -> Tuple[dict, dict]:
    """返回 (state_dict, meta)。兼容 state_dict 或 checkpoint dict 两种格式。"""
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
        return ckpt["model_state_dict"], meta
    return ckpt, {}


def main():
    parser = argparse.ArgumentParser(description="导出 SignBLSTM 到 ONNX（用于后续 RKNN 转换）")
    parser.add_argument(
        "--ckpt",
        default=os.path.join("models", "signblstm_best.pth"),
        help="PyTorch 权重路径（默认 models/signblstm_best.pth）",
    )
    parser.add_argument(
        "--dataset_dir",
        default=os.path.join("data", "processed", "final_blstm_dataset"),
        help="包含 meta/ 的目录（用于读取 num_classes），默认 data/processed/final_blstm_dataset",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("models", "signblstm.onnx"),
        help="ONNX 输出路径（默认 models/signblstm.onnx）",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=40,
        help="固定序列长度（默认 40，与训练一致）",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=13,
        help="ONNX opset 版本（默认 13）",
    )
    args = parser.parse_args()

    device = torch.device("cpu")

    label2class_path = os.path.join(args.dataset_dir, "meta", "label2class.json")
    label2class = load_json(label2class_path)
    num_classes = len(label2class)

    state_dict, meta = load_checkpoint_state_dict(args.ckpt, device)

    input_dim = int(meta.get("input_dim", 69))
    hidden_dim = int(meta.get("hidden_dim", 128))
    num_layers = int(meta.get("num_layers", 2))

    model = SignBLSTM(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        num_layers=num_layers,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    dummy = np.zeros((1, args.seq_len, input_dim), dtype=np.float32)
    dummy_t = torch.from_numpy(dummy).to(device)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 说明：这里导出固定输入形状 (1, SEQ_LEN, F)。
    # 如果你后续要做“流式可变长度”，RKNN 一般也更偏向固定 shape，所以建议固定。
    torch.onnx.export(
        model,
        dummy_t,
        args.output,
        input_names=["input"],
        output_names=["logits"],
        opset_version=args.opset,
        do_constant_folding=True,
    )

    print(f"✅ ONNX 已导出: {args.output}")
    print(f"   input shape = (1, {args.seq_len}, {input_dim})")
    print(f"   num_classes = {num_classes}")


if __name__ == "__main__":
    main()