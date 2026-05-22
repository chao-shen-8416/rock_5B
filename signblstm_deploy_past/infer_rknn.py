import argparse
import json
import os
import platform

import numpy as np
from preprocess_runtime import align_and_preprocess, preprocess_frames  # 保留旧函数备用

DEVICE_COMPATIBLE_NODE = "/proc/device-tree/compatible"


def get_host() -> str:
    system = platform.system()
    machine = platform.machine()
    os_machine = system + "-" + machine
    if os_machine == "Linux-aarch64":
        try:
            with open(DEVICE_COMPATIBLE_NODE, "r", encoding="utf-8") as f:
                device_compatible_str = f.read()
            if "rk3588" in device_compatible_str:
                return "RK3588"
            if "rk3562" in device_compatible_str:
                return "RK3562"
            return "RK3566_RK3568"
        except OSError:
            return os_machine
    return os_machine


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# def main():
#     parser = argparse.ArgumentParser(description="RKNNLite 推理脚本（运行在 Rock 5B 等 aarch64 板端）")
#     parser.add_argument(
#         "--rknn",
#         default=os.path.join("models", "signblstm_rk3588.rknn"),
#         help="RKNN 模型路径（默认 models/signblstm_rk3588.rknn）",
#     )
#     parser.add_argument(
#         "--dataset_dir",
#         default=os.path.join("data", "processed", "final_blstm_dataset"),
#         help="包含 normalize/ meta/ 的目录（默认 data/processed/final_blstm_dataset）",
#     )
#     parser.add_argument(
#         "--input_npy",
#         required=True,
#         help="输入数据 .npy。若为已对齐的 (40,138) 或 (1,40,138) 样本，直接归一化推理；"
#              "若为原始的 (T,138) 或需要完整预处理，请结合 --raw 标志。",
#     )
#     parser.add_argument(
#         "--raw",
#         action="store_true",
#         help="如果指定，则 input_npy 应为原始左右手数据（需包含左/右手时间戳和特征），"
#              "将调用 align_and_preprocess 进行完整对齐。目前需要自行修改代码适配数据格式。",
#     )

#     args = parser.parse_args()

#     # 板端需要安装 rknn_toolkit_lite2
#     from rknnlite.api import RKNNLite

#     mean_path = os.path.join(args.dataset_dir, "normalize", "normalize_mean.npy")
#     std_path = os.path.join(args.dataset_dir, "normalize", "normalize_std.npy")
#     label2class_path = os.path.join(args.dataset_dir, "meta", "label2class.json")

#     mean = np.load(mean_path).astype(np.float32, copy=False)
#     std = np.load(std_path).astype(np.float32, copy=False)
#     std[std == 0] = 1e-8
#     # 检查维度
#     if len(mean) != 138 or len(std) != 138:
#         raise ValueError(f"归一化参数维度应为 138，但得到 mean:{len(mean)}, std:{len(std)}")

#     label2class = load_json(label2class_path)

#     x = np.load(args.input_npy)
#     if x.ndim == 3:
#         x = x[0]          # 去掉 batch 维
#     if x.ndim != 2:
#         raise ValueError(f"input_npy 需要二维或三维数组，但收到 shape={x.shape}")

#     # ---------- 预处理 ----------
#     if args.raw:
#         # 原始数据模式：假设 input_npy 是 dict，包含左右手时间戳和特征
#         data = np.load(args.input_npy, allow_pickle=True)
#         if isinstance(data, np.lib.npyio.NpzFile):
#             # 支持 np.savez 格式
#             data = dict(data)
#         elif isinstance(data, np.ndarray) and data.dtype == object:
#             # 支持 np.save(dict) 格式
#             data = data.item()
#         if not all(k in data for k in ["left_ts", "left_feat", "right_ts", "right_feat", "active_hand"]):
#             raise ValueError("原始数据模式要求输入包含 left_ts, left_feat, right_ts, right_feat, active_hand 字段")
#         left_ts = data["left_ts"]
#         left_feat = data["left_feat"]
#         right_ts = data["right_ts"]
#         right_feat = data["right_feat"]
#         active_hand = data["active_hand"]
#         x_proc = align_and_preprocess(
#             left_ts, left_feat, right_ts, right_feat, active_hand,
#             mean=mean, std=std
#         )
#     else:
#         # 已对齐的特征模式：输入形状应为 (T, 138)，且已经过对齐和插值。
#         # 只需归一化，并确保长度为40帧（如果非40，可简单使用调整函数）
#         if x.shape[-1] != 138:
#             raise ValueError(f"输入特征维度需为 138，但收到 {x.shape[-1]}")
#         # 如果长度不是40，用最简单的截断/填充（与训练时 adjust_seq_length 一致）
#         if x.shape[0] != 40:
#             print(f"⚠️ 输入长度 {x.shape[0]} 不是 40，将使用截断或最后一帧填充调整。")
#             # 复用 preprocess_frames 中的调整逻辑（但该函数是针对69维，我们可直接内联）
#             if x.shape[0] > 40:
#                 x = x[:40]
#             else:
#                 pad_len = 40 - x.shape[0]
#                 x = np.concatenate([x, np.repeat(x[-1:], pad_len, axis=0)], axis=0)
#         x_proc = x.astype(np.float32, copy=False)

#     # 归一化（与训练一致）
#     # x_norm = (x_proc - mean) / std
#     x_norm = x_proc

#     # ---------- RKNNLite 推理 ----------
#     host = get_host()
#     rknn_lite = RKNNLite()

#     print("--> Load RKNN model")
#     ret = rknn_lite.load_rknn(args.rknn)
#     if ret != 0:
#         raise RuntimeError(f"Load RKNN model failed: ret={ret}")

#     print("--> Init runtime")
#     if host == "RK3588":
#         ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
#         if ret != 0:
#             ret = rknn_lite.init_runtime()
#     else:
#         ret = rknn_lite.init_runtime()

#     if ret != 0:
#         raise RuntimeError(f"Init runtime failed: ret={ret}")

#     # 输入形状 (1, 40, 138)
#     xb = np.expand_dims(x_norm, axis=0).astype(np.float32)

#     print("--> Inference")
#     outputs = rknn_lite.inference(inputs=[xb])
#     logits = outputs[0].reshape(-1)

#     # softmax
#     exp = np.exp(logits - np.max(logits))
#     probs = exp / np.sum(exp)

#     pred_id = int(np.argmax(probs))
#     pred_prob = float(probs[pred_id])
#     pred_name = label2class.get(str(pred_id), label2class.get(pred_id, str(pred_id)))

#     print(f"host: {host}")
#     print(f"input shape: {x.shape} -> preprocessed: {x_proc.shape} -> rknn input: {xb.shape}")
#     print(f"predict: id={pred_id} name={pred_name} prob={pred_prob:.4f}")

#     # 可选：输出所有类别概率
#     # print("All probs:", {label2class[str(i)]: f"{p:.4f}" for i, p in enumerate(probs)})

#     rknn_lite.release()
def main():
    parser = argparse.ArgumentParser(description="RKNNLite 推理脚本")
    parser.add_argument("--rknn", default=os.path.join("models", "signblstm_rk3588.rknn"))
    parser.add_argument("--dataset_dir", default=os.path.join("data", "processed", "final_blstm_dataset"))
    parser.add_argument("--input_npy", required=False, help="单个样本 .npy；若指定 --eval 则忽略此参数")
    parser.add_argument("--eval", action="store_true", help="对整个测试集进行批量评估，输出准确率")
    parser.add_argument("--raw", action="store_true", help="使用原始数据模式（需提供双手时间戳和特征）")
    args = parser.parse_args()

    from rknnlite.api import RKNNLite

    mean_path = os.path.join(args.dataset_dir, "normalize", "normalize_mean.npy")
    std_path = os.path.join(args.dataset_dir, "normalize", "normalize_std.npy")
    label2class_path = os.path.join(args.dataset_dir, "meta", "label2class.json")

    mean = np.load(mean_path).astype(np.float32, copy=False)
    std = np.load(std_path).astype(np.float32, copy=False)
    std[std == 0] = 1e-8
    if len(mean) != 138 or len(std) != 138:
        raise ValueError(f"归一化参数维度应为 138，但得到 mean:{len(mean)}, std:{len(std)}")

    label2class = load_json(label2class_path)

    # ---------- 加载模型 ----------
    host = get_host()
    rknn_lite = RKNNLite()
    print("--> Load RKNN model")
    ret = rknn_lite.load_rknn(args.rknn)
    if ret != 0:
        raise RuntimeError(f"Load RKNN model failed: ret={ret}")
    print("--> Init runtime")
    if host == "RK3588":
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
        if ret != 0:
            ret = rknn_lite.init_runtime()
    else:
        ret = rknn_lite.init_runtime()
    if ret != 0:
        raise RuntimeError(f"Init runtime failed: ret={ret}")

    # ---------- 批量评估模式 ----------
    if args.eval:
        test_data_path = os.path.join(args.dataset_dir, "test", "test_data.npy")
        test_labels_path = os.path.join(args.dataset_dir, "test", "test_labels.npy")
        if not os.path.exists(test_data_path) or not os.path.exists(test_labels_path):
            raise FileNotFoundError(f"测试集文件缺失：{test_data_path} 或 {test_labels_path}")

        x_test = np.load(test_data_path)      # (N, 40, 138)
        y_test = np.load(test_labels_path)    # (N,)

        # 注意：test_data.npy 已经是归一化后的数据，因此我们直接使用，不再做归一化
        # 如果脚本中后续有 x_norm = (x_proc - mean)/std 这一步，需跳过。
        # 这里我们将直接对 x_test 逐样本推理。
        print(f"批量评估测试集，样本数：{len(x_test)}")
        correct = 0
        predictions = []
        for i, sample in enumerate(x_test):
            # sample shape (40, 138)，已是归一化数据
            inp = np.expand_dims(sample.astype(np.float32), axis=0)  # (1, 40, 138)
            outputs = rknn_lite.inference(inputs=[inp])
            logits = outputs[0].reshape(-1)
            pred_id = int(np.argmax(logits))
            predictions.append(pred_id)
            if pred_id == y_test[i]:
                correct += 1

        acc = correct / len(x_test)
        print(f"Test Accuracy: {acc:.4f} ({correct}/{len(x_test)})")

        # 可选：保存详细结果
        # np.save('test_predictions.npy', predictions)
        rknn_lite.release()
        return

    # ---------- 单样本推理模式 ----------
    if not args.input_npy:
        raise ValueError("请提供 --input_npy 或使用 --eval 模式")
    
    x = np.load(args.input_npy)
    if x.ndim == 3:
        x = x[0]  # 取第一个样本
    if x.ndim != 2:
        raise ValueError(f"input_npy 需要二维或三维数组，但收到 shape={x.shape}")

    # 预处理分支（单样本支持 --raw 或直接输入对齐数据）
    if args.raw:
        # ... 原始数据模式（略）
        raise NotImplementedError
    else:
        if x.shape[-1] != 138:
            raise ValueError(f"输入特征维度需为 138，但收到 {x.shape[-1]}")
        # 长度调整（如有需要）
        if x.shape[0] != 40:
            if x.shape[0] > 40:
                x = x[:40]
            else:
                pad_len = 40 - x.shape[0]
                x = np.concatenate([x, np.repeat(x[-1:], pad_len, axis=0)], axis=0)
        x_proc = x.astype(np.float32, copy=False)

    # 归一化（若输入已归一化，这里应跳过；为保持兼容，如果你的单样本也是未归一化的，则保留）
    # 因为 test_data.npy 是归一化后的，单样本如果也是从 test_data 取，应跳过归一化。
    # 这里简单处理：如果是从 test 目录加载的单样本，通常已归一化；用户须自行保证。
    x_norm = x_proc  # 默认跳过归一化（单样本推理时请确保输入已是归一化数据或自行处理）
    # 如果你想保留原始归一化功能，可以加一个标志控制，这里为简单起见，直接使用 x_proc。

    # 推理
    xb = np.expand_dims(x_norm, axis=0).astype(np.float32)
    print("--> Inference")
    outputs = rknn_lite.inference(inputs=[xb])
    logits = outputs[0].reshape(-1)

    # softmax
    exp = np.exp(logits - np.max(logits))
    probs = exp / np.sum(exp)
    pred_id = int(np.argmax(probs))
    pred_prob = float(probs[pred_id])
    pred_name = label2class.get(str(pred_id), label2class.get(pred_id, str(pred_id)))

    print(f"host: {host}")
    print(f"input shape: {x.shape} -> preprocessed: {x_proc.shape} -> rknn input: {xb.shape}")
    print(f"predict: id={pred_id} name={pred_name} prob={pred_prob:.4f}")

    rknn_lite.release()

if __name__ == "__main__":
    main()