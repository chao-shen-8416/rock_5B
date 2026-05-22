import argparse, json, os, platform, numpy as np
from preprocess_runtime import align_and_preprocess

DEVICE_COMPATIBLE_NODE = "/proc/device-tree/compatible"

def get_host():
    system = platform.system(); machine = platform.machine()
    if system=="Linux" and machine=="aarch64":
        try:
            with open(DEVICE_COMPATIBLE_NODE) as f:
                if "rk3588" in f.read(): return "RK3588"
        except: pass
    return system+"-"+machine

def load_json(path):
    with open(path,"r") as f: return json.load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rknn", default="models/sign_blstm_best_rk3588.rknn")
    parser.add_argument("--dataset_dir", default="data/processed/final_blstm_dataset")
    parser.add_argument("--input_npy", help="单样本 .npy")
    parser.add_argument("--eval", action="store_true", help="批量评估测试集")
    parser.add_argument("--raw", action="store_true", help="原始双手数据模式")
    args = parser.parse_args()

    from rknnlite.api import RKNNLite

    mean = np.load(os.path.join(args.dataset_dir, "normalize", "normalize_mean.npy")).astype(np.float32)
    std = np.load(os.path.join(args.dataset_dir, "normalize", "normalize_std.npy")).astype(np.float32)
    std[std==0] = 1e-8
    if len(mean)!=138 or len(std)!=138: raise ValueError("归一化参数应为138维")

    label2class = load_json(os.path.join(args.dataset_dir, "meta", "label2class.json"))

    rknn = RKNNLite()
    print("--> Load RKNN model")
    if rknn.load_rknn(args.rknn)!=0: raise RuntimeError("加载失败")
    host = get_host()
    if host=="RK3588":
        if rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0: rknn.init_runtime()
    else:
        rknn.init_runtime()

    if args.eval:
        test_x = np.load(os.path.join(args.dataset_dir, "test", "test_data.npy"))
        test_y = np.load(os.path.join(args.dataset_dir, "test", "test_labels.npy"))
        correct = 0
        for i, sample in enumerate(test_x):
            inp = np.expand_dims(sample.astype(np.float32), axis=0)  # 已是归一化数据
            out = rknn.inference(inputs=[inp])
            pred = np.argmax(out[0].reshape(-1))
            if pred == test_y[i]: correct+=1
        print(f"Test Accuracy: {correct/len(test_x):.4f} ({correct}/{len(test_x)})")
        rknn.release()
        return

    if not args.input_npy: raise ValueError("需要 --input_npy 或 --eval")
    x = np.load(args.input_npy)
    if x.ndim==3: x = x[0]
    if x.ndim!=2: raise ValueError("输入需为2D")
    if args.raw:
        data = np.load(args.input_npy, allow_pickle=True).item()
        x_proc = align_and_preprocess(data["left_ts"], data["left_feat"],
                                      data["right_ts"], data["right_feat"],
                                      data["active_hand"], mean=mean, std=std)
    else:
        if x.shape[-1]!=138: raise ValueError("特征维度需为138")
        if x.shape[0]!=40:
            if x.shape[0]>40: x = x[:40]
            else: x = np.concatenate([x, np.repeat(x[-1:], 40-x.shape[0], axis=0)])
        x_proc = x.astype(np.float32)
        # 注意：如果输入已归一化，跳过归一化；否则需要 (x-mean)/std
        # 这里假设单样本输入是已归一化的，如有需要可自行加上
    x_norm = x_proc  # 或 (x_proc-mean)/std
    xb = np.expand_dims(x_norm, axis=0)
    out = rknn.inference(inputs=[xb])
    logits = out[0].reshape(-1)
    prob = np.exp(logits - logits.max()); prob /= prob.sum()
    pred_id = np.argmax(prob)
    print(f"host: {host}")
    print(f"predict: id={pred_id} name={label2class[str(pred_id)]} prob={prob[pred_id]:.4f}")
    rknn.release()

if __name__ == "__main__":
    main()

# import argparse
# import json
# import os
# import platform

# import numpy as np
# from preprocess_runtime import align_and_preprocess, preprocess_frames  # 保留旧函数备用

# DEVICE_COMPATIBLE_NODE = "/proc/device-tree/compatible"


# def get_host() -> str:
#     system = platform.system()
#     machine = platform.machine()
#     os_machine = system + "-" + machine
#     if os_machine == "Linux-aarch64":
#         try:
#             with open(DEVICE_COMPATIBLE_NODE, "r", encoding="utf-8") as f:
#                 device_compatible_str = f.read()
#             if "rk3588" in device_compatible_str:
#                 return "RK3588"
#             if "rk3562" in device_compatible_str:
#                 return "RK3562"
#             return "RK3566_RK3568"
#         except OSError:
#             return os_machine
#     return os_machine


# def load_json(path: str):
#     with open(path, "r", encoding="utf-8") as f:
#         return json.load(f)


# def main():
#     parser = argparse.ArgumentParser(description="RKNNLite 推理脚本（运行在 Rock 5B 等 aarch64 板端）")
#     parser.add_argument(
#         "--rknn",
#         default=os.path.join("models", "sign_blstm_best_rk3588.rknn"),
#         help="RKNN 模型路径（默认 models/sign_blstm_best_rk3588.rknn）",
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
#         # 原始数据模式：需要从 input_npy 中读取左右手的时间戳和特征，然后调用 align_and_preprocess
#         # 这里假设 input_npy 是一个字典或特殊格式，你需要根据实际数据结构自行实现。
#         # 示例（伪代码）：
#         # data = np.load(args.input_npy, allow_pickle=True).item()
#         # left_ts = data['left_ts']; left_feat = data['left_feat']
#         # right_ts = data['right_ts']; right_feat = data['right_feat']
#         # active_hand = data['active_hand']
#         # x_proc = align_and_preprocess(left_ts, left_feat, right_ts, right_feat, active_hand,
#         #                               mean=mean, std=std)
#         raise NotImplementedError("原始数据模式尚未实现，请先使用已对齐的 (40,138) 样本测试模型。")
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
#     x_norm = (x_proc - mean) / std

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


# if __name__ == "__main__":
#     main()