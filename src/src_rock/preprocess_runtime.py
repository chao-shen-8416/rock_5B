import numpy as np
from typing import Tuple, Optional

# ==================== 辅助函数（与训练脚本一致） ====================

def causal_moving_average(frames: np.ndarray, window_size: int = 5) -> np.ndarray:
    """因果滑动平均：只用当前帧及之前窗口内帧，适合实时流。"""
    if frames.ndim != 2:
        raise ValueError(f"frames 需为二维数组 (T, F)，但收到 shape={frames.shape}")

    frame_num = frames.shape[0]
    if frame_num == 0 or window_size <= 1:
        return frames
    if window_size > frame_num:
        window_size = frame_num

    cumsum = np.cumsum(frames, axis=0, dtype=np.float64)
    smoothed = np.empty_like(frames, dtype=np.float64)

    for t in range(frame_num):
        start = t - window_size + 1
        if start <= 0:
            window_sum = cumsum[t]
            current_window = t + 1
        else:
            window_sum = cumsum[t] - cumsum[start - 1]
            current_window = window_size
        smoothed[t] = window_sum / current_window

    return smoothed.astype(frames.dtype, copy=False)


def calc_frame_modlength(frames: np.ndarray, mode: str = "frame_diff") -> np.ndarray:
    """用于端点检测的帧间变化强度。"""
    if frames.ndim != 2:
        raise ValueError(f"frames 需为二维数组 (T, F)，但收到 shape={frames.shape}")

    frame_num = frames.shape[0]
    if frame_num == 0:
        return np.zeros((0,), dtype=np.float32)

    flatten = frames.astype(np.float32, copy=False)

    if mode == "frame_diff":
        if frame_num < 2:
            return np.zeros((frame_num,), dtype=np.float32)
        diff = np.diff(flatten, axis=0)
        diff_mod = np.linalg.norm(diff, axis=1)
        # 与训练脚本一致：补首尾并裁剪到 frame_num
        frame_mod = np.concatenate([[diff_mod[0]], diff_mod, [diff_mod[-1]]])[:frame_num]
        return frame_mod.astype(np.float32, copy=False)

    if mode == "norm":
        return np.linalg.norm(flatten, axis=1).astype(np.float32, copy=False)

    raise ValueError(f"不支持的 mode={mode}，仅支持 frame_diff / norm")


def action_endpoint_detection(
    frames: np.ndarray,
    *,
    min_valid_frames: int = 40,
    modlength_calc_mode: str = "frame_diff",
    high_threshold_coef: float = 0.2,
    low_threshold_coef: float = 0.05,
    threshold_stat_type: str = "median",
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """动作端点检测：从整段录制中截取有效动作片段。

    返回：(valid_segment, (start_idx, end_idx))，索引基于原 frames。
    """
    if frames.ndim != 2:
        raise ValueError(f"frames 需为二维数组 (T, F)，但收到 shape={frames.shape}")

    frame_num = frames.shape[0]
    if frame_num == 0:
        return frames, (0, -1)

    if frame_num <= min_valid_frames:
        return frames, (0, frame_num - 1)

    mod = calc_frame_modlength(frames, mode=modlength_calc_mode)

    if threshold_stat_type == "median":
        stat_value = float(np.median(mod))
    else:
        stat_value = float(np.mean(mod))

    high_thresh = stat_value * high_threshold_coef
    low_thresh = stat_value * low_threshold_coef

    high_mask = mod >= high_thresh
    if not np.any(high_mask):
        return frames, (0, frame_num - 1)

    start_core = int(np.argmax(high_mask))
    start_idx = 0
    for i in range(start_core, -1, -1):
        if mod[i] < low_thresh:
            start_idx = i + 1
            break

    end_core = int(len(high_mask) - 1 - np.argmax(high_mask[::-1]))
    end_idx = frame_num - 1
    for i in range(end_core, frame_num):
        if mod[i] < low_thresh:
            end_idx = i - 1
            break

    start_idx = max(0, start_idx)
    end_idx = min(frame_num - 1, end_idx)

    if (end_idx - start_idx + 1) < min_valid_frames:
        return frames, (0, frame_num - 1)

    return frames[start_idx : end_idx + 1], (start_idx, end_idx)


def adjust_seq_length(frames: np.ndarray, target_seq_len: int, mode: str = "interp") -> np.ndarray:
    """统一序列长度到 target_seq_len。

    - interp：线性插值（不依赖 scipy，使用 np.interp）
    - trunc_pad：截断或用最后一帧重复填充
    """
    if frames.ndim != 2:
        raise ValueError(f"frames 需为二维数组 (T, F)，但收到 shape={frames.shape}")

    current_len = frames.shape[0]
    if current_len == 0:
        raise ValueError("frames 不能为空")
    if current_len == target_seq_len:
        return frames

    if mode == "trunc_pad":
        if current_len > target_seq_len:
            return frames[:target_seq_len]
        pad_len = target_seq_len - current_len
        last = frames[-1:]
        pad = np.repeat(last, pad_len, axis=0)
        return np.concatenate([frames, pad], axis=0)

    if mode != "interp":
        raise ValueError(f"不支持的 mode={mode}，仅支持 interp / trunc_pad")

    # 线性插值：对每个特征维度做 np.interp
    x_original = np.linspace(0.0, 1.0, num=current_len, dtype=np.float64)
    x_target = np.linspace(0.0, 1.0, num=target_seq_len, dtype=np.float64)

    frames_f64 = frames.astype(np.float64, copy=False)
    feature_dim = frames_f64.shape[1]
    out = np.empty((target_seq_len, feature_dim), dtype=np.float64)

    for j in range(feature_dim):
        out[:, j] = np.interp(x_target, x_original, frames_f64[:, j])

    return out.astype(frames.dtype, copy=False)


# ==================== 原有单人预处理（保留，供需要时单独使用） ====================
def preprocess_frames(
    frames: np.ndarray,
    *,
    seq_len: int = 40,
    enable_smooth: bool = True,
    smooth_window: int = 5,
    enable_endpoint_detect: bool = False,
    modlength_calc_mode: str = "frame_diff",
    high_threshold_coef: float = 0.2,
    low_threshold_coef: float = 0.05,
    threshold_stat_type: str = "median",
    min_valid_frames: int = 40,
    adjust_mode: str = "interp",
) -> np.ndarray:
    """运行时预处理主入口（单手）。

    输入：frames shape=(T, F)
    输出：shape=(seq_len, F)
    """
    if not isinstance(frames, np.ndarray):
        frames = np.asarray(frames)

    if frames.ndim != 2:
        raise ValueError(f"frames 需为二维数组 (T, F)，但收到 shape={frames.shape}")

    frames = frames.astype(np.float32, copy=False)

    if enable_smooth:
        frames = causal_moving_average(frames, window_size=smooth_window)

    if enable_endpoint_detect:
        frames, _ = action_endpoint_detection(
            frames,
            min_valid_frames=min_valid_frames,
            modlength_calc_mode=modlength_calc_mode,
            high_threshold_coef=high_threshold_coef,
            low_threshold_coef=low_threshold_coef,
            threshold_stat_type=threshold_stat_type,
        )

    frames = adjust_seq_length(frames, target_seq_len=seq_len, mode=adjust_mode)
    return frames


# ==================== 双手对齐+预处理+归一化（训练管线完整复现） ====================
def align_and_preprocess(
    left_ts: Optional[np.ndarray],      # 左手时间戳 (ms)
    left_feat: Optional[np.ndarray],    # 左手特征 (T_left, 69)
    right_ts: Optional[np.ndarray],     # 右手时间戳 (ms)
    right_feat: Optional[np.ndarray],   # 右手特征 (T_right, 69)
    active_hand: str,                   # 'left', 'right' 或 'both'
    *,
    mean: np.ndarray,                   # 归一化均值，长度138
    std: np.ndarray,                    # 归一化标准差，长度138
    seq_len: int = 40,
    sampling_period_ms: float = 90.0,
    enable_smooth: bool = True,
    smooth_window: int = 5,
    enable_endpoint_detect: bool = False,
    modlength_calc_mode: str = "frame_diff",
    high_threshold_coef: float = 0.2,
    low_threshold_coef: float = 0.05,
    threshold_stat_type: str = "median",
    min_valid_frames: int = 40,
    adjust_mode: str = "interp",
) -> np.ndarray:
    """
    双手数据对齐、预处理与归一化，返回模型输入 (seq_len, 138)。

    参数：
        left_ts/feat: 左手原始时间戳与特征，可为 None 表示缺失。
        right_ts/feat: 右手原始时间戳与特征。
        active_hand: 主动手指示。
        mean/std: 归一化参数（从 normalize_mean.npy / std.npy 加载）。
    返回：
        (seq_len, 138) float32 归一化数组。
    """
    # 确保 mean/std 维度正确
    if len(mean) != 138 or len(std) != 138:
        raise ValueError(f"mean/std 长度必须为 138，但收到 {len(mean)} / {len(std)}")

    # 内部插值函数：利用 np.interp 重采样到目标时间轴
    def _interp_hand(ts: Optional[np.ndarray],
                     feat: Optional[np.ndarray],
                     target_ts: np.ndarray) -> np.ndarray:
        if ts is None or feat is None or len(ts) == 0:
            return np.zeros((len(target_ts), 69), dtype=np.float32)
        # 确保时间戳单调递增
        order = np.argsort(ts)
        ts = ts[order]
        feat = feat[order]
        # 去重
        unique_ts, idx = np.unique(ts, return_index=True)
        unique_feat = feat[idx]
        if len(unique_ts) < 2:
            return np.tile(unique_feat, (len(target_ts), 1)).astype(np.float32)
        # 逐特征线性插值
        target_feat = np.zeros((len(target_ts), 69), dtype=np.float64)
        for j in range(69):
            target_feat[:, j] = np.interp(target_ts, unique_ts, unique_feat[:, j].astype(np.float64))
        return target_feat.astype(np.float32)

    # 1. 可选滤波（在原始时序上做因果滤波）
    if enable_smooth:
        if left_feat is not None and len(left_feat) > 0:
            left_feat = causal_moving_average(left_feat, window_size=smooth_window)
        if right_feat is not None and len(right_feat) > 0:
            right_feat = causal_moving_average(right_feat, window_size=smooth_window)

    # 2. 时间戳归零（相对时间）
    if left_ts is not None and len(left_ts) > 0:
        left_ts = left_ts - left_ts[0]
    if right_ts is not None and len(right_ts) > 0:
        right_ts = right_ts - right_ts[0]

    # 3. 选择基准手以生成统一时间轴
    if active_hand == 'left':
        base_ts = left_ts if left_ts is not None else right_ts
        other_ts = right_ts if left_ts is not None else left_ts
    elif active_hand == 'right':
        base_ts = right_ts if right_ts is not None else left_ts
        other_ts = left_ts if right_ts is not None else right_ts
    else:  # both：默认以右手为基准（与训练一致）
        base_ts = right_ts if right_ts is not None else left_ts
        other_ts = left_ts if right_ts is not None else right_ts

    # 极端情况：无时间戳数据
    if base_ts is None or len(base_ts) == 0:
        raise ValueError("无有效时间戳数据，无法生成时间轴")

    t_min = base_ts[0]
    t_max = base_ts[-1]
    dt = sampling_period_ms
    unified_ts = np.arange(t_min, t_max + dt, dt)

    # 4. 对齐插值
    left_aligned = _interp_hand(left_ts, left_feat, unified_ts)   # (T, 69)
    right_aligned = _interp_hand(right_ts, right_feat, unified_ts) # (T, 69)

    # 5. 动作端点检测
    if enable_endpoint_detect:
        if active_hand == 'left':
            main_data = left_aligned
        elif active_hand == 'right':
            main_data = right_aligned
        else:  # both：分别检测并取并集
            _, (l_start, l_end) = action_endpoint_detection(
                left_aligned,
                min_valid_frames=min_valid_frames,
                modlength_calc_mode=modlength_calc_mode,
                high_threshold_coef=high_threshold_coef,
                low_threshold_coef=low_threshold_coef,
                threshold_stat_type=threshold_stat_type,
            )
            _, (r_start, r_end) = action_endpoint_detection(
                right_aligned,
                min_valid_frames=min_valid_frames,
                modlength_calc_mode=modlength_calc_mode,
                high_threshold_coef=high_threshold_coef,
                low_threshold_coef=low_threshold_coef,
                threshold_stat_type=threshold_stat_type,
            )
            start_idx = min(l_start, r_start)
            end_idx = max(l_end, r_end)
            main_data = None
    else:
        start_idx, end_idx = 0, len(unified_ts) - 1

    if active_hand != 'both' and main_data is not None:
        _, (start_idx, end_idx) = action_endpoint_detection(
            main_data,
            min_valid_frames=min_valid_frames,
            modlength_calc_mode=modlength_calc_mode,
            high_threshold_coef=high_threshold_coef,
            low_threshold_coef=low_threshold_coef,
            threshold_stat_type=threshold_stat_type,
        )

    # 6. 裁剪
    left_seg = left_aligned[start_idx:end_idx+1]    # (T_cut, 69)
    right_seg = right_aligned[start_idx:end_idx+1]  # (T_cut, 69)

    # 7. 调整到固定长度
    left_final = adjust_seq_length(left_seg, seq_len, mode=adjust_mode)
    right_final = adjust_seq_length(right_seg, seq_len, mode=adjust_mode)

    # 8. 拼接为 138 维
    final_seq = np.concatenate([left_final, right_final], axis=1).astype(np.float32)  # (seq_len, 138)

    # 9. 归一化（z-score）
    final_norm = (final_seq - mean.astype(np.float32)) / np.maximum(std.astype(np.float32), 1e-8)

    return final_norm