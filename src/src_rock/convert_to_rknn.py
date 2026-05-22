import argparse
import os


def main():
    """ONNX -> RKNN 转换脚本。

    重要：
    - 这个脚本需要在 x86_64 Linux（Ubuntu）环境运行，并安装 rknn-toolkit2。
    - 你现在放进项目里的 rknn_toolkit_lite2 只能在板端“加载 .rknn 并推理”，不能做转换。

    建议环境：
    - WSL2 Ubuntu / Docker Ubuntu
    - Python 3.8/3.9（以你安装的 rknn-toolkit2 版本要求为准）
    """

    parser = argparse.ArgumentParser(description="将 ONNX 模型转换为 RKNN（需在 x86_64 Linux + rknn-toolkit2 运行）")
    parser.add_argument(
        "--onnx",
        default=os.path.join("models", "signblstm.onnx"),
        help="ONNX 输入路径（默认 models/signblstm.onnx）",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("models", "signblstm_rk3588.rknn"),
        help="RKNN 输出路径（默认 models/signblstm_rk3588.rknn）",
    )
    parser.add_argument(
        "--target",
        default="rk3588",
        help="目标芯片平台（Rock 5B 通常是 rk3588）",
    )
    parser.add_argument(
        "--quant",
        action="store_true",
        help="启用 int8 量化（需要提供校准数据集；对 LSTM 类模型不一定适配）",
    )
    parser.add_argument(
        "--dataset",
        default="",
        help="量化校准数据集 txt（每行一个样本路径）；仅在 --quant 时需要",
    )

    args = parser.parse_args()

    # 懒导入：避免在未安装 rknn-toolkit2 的环境（比如 Windows）直接 import 报错
    from rknn.api import RKNN  # type: ignore

    rknn = RKNN(verbose=True)

    # config：按你的输入是 float32 (1,40,138)。
    # 注意：是否能转换成功取决于模型算子支持情况（BLSTM/ONNX::LSTM 可能不被支持）。
    print("--> config")
    rknn.config(
        target_platform=args.target,
        # 如果你想让 RKNN 直接做归一化/量化，可以在这里配置 mean/std。
        # 但你的项目里已经在 CPU 侧做了 (x-mean)/std，所以这里保持默认更清晰。
    )

    print("--> load onnx")
    ret = rknn.load_onnx(model=args.onnx)
    if ret != 0:
        raise RuntimeError(f"load_onnx failed: ret={ret}")

    print("--> build")
    if args.quant:
        if not args.dataset:
            raise ValueError("启用 --quant 时必须提供 --dataset 校准数据集 txt")
        ret = rknn.build(do_quantization=True, dataset=args.dataset)
    else:
        ret = rknn.build(do_quantization=False)

    if ret != 0:
        raise RuntimeError(f"build failed: ret={ret}\n通常是算子不支持或 shape 不符合 RKNN 要求。")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    print("--> export rknn")
    ret = rknn.export_rknn(args.output)
    if ret != 0:
        raise RuntimeError(f"export_rknn failed: ret={ret}")

    rknn.release()
    print(f"✅ RKNN 已导出: {args.output}")


if __name__ == "__main__":
    main()