import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from scipy.interpolate import interp1d
import json
import os
import argparse
import time
from typing import List, Optional

# ==================== 模型定义（和原来完全一样） ====================
class SignBLSTM(nn.Module):
    def __init__(self, input_dim=138, hidden_dim=192, num_classes=10, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim,
                            num_layers=num_layers, bidirectional=True,
                            batch_first=True, dropout=0.3 if num_layers > 1 else 0.0)
        self.attn_fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.attn_fc2 = nn.Linear(hidden_dim, 1)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_hidden = torch.tanh(self.attn_fc1(lstm_out))
        attn_score = self.attn_fc2(attn_hidden).squeeze(-1)
        attn_weights = torch.softmax(attn_score, dim=1).unsqueeze(-1)
        out = torch.sum(lstm_out * attn_weights, dim=1)
        out = self.fc(out)
        return out

# ==================== 预处理函数（和原来完全一样） ====================
FEATURE_COLS = [
    "f_0_s1_acc_x","f_0_s1_acc_y","f_0_s1_acc_z","f_0_s1_gyro_x","f_0_s1_gyro_y","f_0_s1_gyro_z",
    "f_0_s2_acc_x","f_0_s2_acc_y","f_0_s2_acc_z","f_0_s2_gyro_x","f_0_s2_gyro_y","f_0_s2_gyro_z",
    "f_1_s1_acc_x","f_1_s1_acc_y","f_1_s1_acc_z","f_1_s1_gyro_x","f_1_s1_gyro_y","f_1_s1_gyro_z",
    "f_1_s2_acc_x","f_1_s2_acc_y","f_1_s2_acc_z","f_1_s2_gyro_x","f_1_s2_gyro_y","f_1_s2_gyro_z",
    "f_2_s1_acc_x","f_2_s1_acc_y","f_2_s1_acc_z","f_2_s1_gyro_x","f_2_s1_gyro_y","f_2_s1_gyro_z",
    "f_2_s2_acc_x","f_2_s2_acc_y","f_2_s2_acc_z","f_2_s2_gyro_x","f_2_s2_gyro_y","f_2_s2_gyro_z",
    "f_3_s1_acc_x","f_3_s1_acc_y","f_3_s1_acc_z","f_3_s1_gyro_x","f_3_s1_gyro_y","f_3_s1_gyro_z",
    "f_3_s2_acc_x","f_3_s2_acc_y","f_3_s2_acc_z","f_3_s2_gyro_x","f_3_s2_gyro_y","f_3_s2_gyro_z",
    "f_4_s1_acc_x","f_4_s1_acc_y","f_4_s1_acc_z","f_4_s1_gyro_x","f_4_s1_gyro_y","f_4_s1_gyro_z",
    "f_4_s2_acc_x","f_4_s2_acc_y","f_4_s2_acc_z","f_4_s2_gyro_x","f_4_s2_gyro_y","f_4_s2_gyro_z",
    "dorsal_acc_x","dorsal_acc_y","dorsal_acc_z",
    "dorsal_gyro_x","dorsal_gyro_y","dorsal_gyro_z",
    "dorsal_mag_x","dorsal_mag_y","dorsal_mag_z"
]
SEQ_LEN = 40
DEFAULT_SAMPLING_PERIOD_MS = 90.0
ENABLE_SMOOTH = True
SMOOTH_WINDOW = 5
ENABLE_ENDPOINT_DETECT = False
ADJUST_MODE = "interp"

# 自动端点裁剪：用帧间运动能量找出“有效手语区间”，裁掉开头/结尾静止段，
# 以减少静止/杂动对分类造成的干扰（特别适合实时/连续录制）。
ENDPOINT_MODE_DEFAULT = "auto"  # auto|off
ENDPOINT_SMOOTH_WINDOW = 5
ENDPOINT_THRESHOLD_ALPHA = 0.30  # 阈值 = p10 + alpha*(p90-p10)

# 连续推理的时间轴策略：某些 csv 可能存在时间戳大断点（例如中途暂停/换电/导出问题），
# 若仍用 timestamp 做统一轴会补出成千上万帧，推理极慢。
TIMELINE_MODE_DEFAULT = "auto"  # auto|timestamp|frame_id
MAX_TIMESTAMP_GAP_MS = 1000.0   # 超过该阈值视为“断点”，auto 模式会切换到 frame_id

def causal_moving_average(data, window_size=5):
    frame_num = data.shape[0]
    if window_size <= 1 or frame_num == 0: return data
    if window_size > frame_num: window_size = frame_num
    cumsum = np.cumsum(data, axis=0, dtype=np.float64)
    smoothed = np.empty_like(data, dtype=np.float64)
    for t in range(frame_num):
        start = t - window_size + 1
        if start <= 0:
            smoothed[t] = cumsum[t] / (t+1)
        else:
            smoothed[t] = (cumsum[t] - cumsum[start-1]) / window_size
    return smoothed.astype(data.dtype)

def adjust_seq_length(gt_data, target_seq_len, mode="interp"):
    current_len = gt_data.shape[0]
    if current_len == target_seq_len: return gt_data
    flatten = gt_data.reshape(current_len, -1).astype(np.float64)
    if mode == "interp":
        x_orig = np.linspace(0, 1, current_len)
        x_target = np.linspace(0, 1, target_seq_len)
        interp = interp1d(x_orig, flatten, axis=0, kind='linear')
        out = interp(x_target)
    else:
        if current_len > target_seq_len: out = flatten[:target_seq_len]
        else:
            pad_len = target_seq_len - current_len
            out = np.concatenate([flatten, np.repeat(flatten[-1:], pad_len, axis=0)], axis=0)
    return out.reshape(target_seq_len, *gt_data.shape[1:])


def _frame_motion_energy(seq: np.ndarray, active_hand: str) -> np.ndarray:
    """基于原始特征的帧间运动能量（不做归一化），用于端点检测。"""
    if seq.shape[0] < 2:
        return np.zeros((0,), dtype=np.float64)
    if active_hand == 'left':
        active = seq[:, :69]
    else:
        active = seq[:, 69:138]
    diff = np.diff(active.astype(np.float64), axis=0)
    return np.linalg.norm(diff, axis=1)


def _endpoint_trim_sequence(
    seq: np.ndarray,
    *,
    active_hand: str,
    win_len: int,
    mode: str = ENDPOINT_MODE_DEFAULT,
    smooth_window: int = ENDPOINT_SMOOTH_WINDOW,
    alpha: float = ENDPOINT_THRESHOLD_ALPHA,
) -> np.ndarray:
    """自动端点裁剪：裁掉开头/结尾静止段，保留主要运动区间。

    - mode='off'：不裁剪
    - mode='auto'：根据能量分布自适应阈值
    """
    mode = str(mode).lower()
    if mode == 'off':
        return seq
    if mode != 'auto':
        raise ValueError("endpoint mode 必须为 auto/off")

    T = int(seq.shape[0])
    if T < max(2, int(win_len)):
        return seq

    energy = _frame_motion_energy(seq, active_hand)
    if energy.size == 0:
        return seq

    if smooth_window and smooth_window > 1:
        energy_sm = causal_moving_average(energy.reshape(-1, 1), window_size=int(smooth_window)).reshape(-1)
    else:
        energy_sm = energy

    p10 = float(np.percentile(energy_sm, 10))
    p90 = float(np.percentile(energy_sm, 90))
    thr = p10 + float(alpha) * max(0.0, (p90 - p10))

    active_mask = energy_sm >= thr
    if not np.any(active_mask):
        return seq

    idx = np.flatnonzero(active_mask)
    # energy 是 diff 后的长度 T-1，映射回帧索引时：diff[i] 对应 i->i+1
    start = int(max(0, idx[0] - 1))
    end = int(min(T - 1, idx[-1] + 1))

    # 给窗口留一点边界，避免把词边缘裁掉
    pad = max(0, int(win_len) // 2)
    start = max(0, start - pad)
    end = min(T - 1, end + pad)

    trimmed = seq[start:end + 1]
    if trimmed.shape[0] < int(win_len):
        return seq
    return trimmed


def _parse_int_list(s: str) -> list[int]:
    if not s:
        return []
    out: list[int] = []
    for part in str(s).split(','):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    # 去重并保持升序，避免重复跑
    out = sorted(set(out))
    return out


def _parse_str_list(s: str) -> list[str]:
    if not s:
        return []
    s = str(s).replace('，', ',')
    out: list[str] = []
    for part in s.split(','):
        part = (part or '').strip()
        if not part:
            continue
        out.append(part)
    # 去重并保持输入顺序
    seen: set[str] = set()
    uniq: list[str] = []
    for x in out:
        if x in seen:
            continue
        seen.add(x)
        uniq.append(x)
    return uniq


def _strip_banned_from_text(text: str, banned_words: list[str]) -> str:
    if not text:
        return ""
    out = str(text)
    for w in banned_words:
        if not w:
            continue
        out = out.replace(w, "")
    return out.strip()


PROTECTED_SUBJECT_WORDS = {
    '我', '你', '他', '她',
    '我们', '你们', '他们', '她们',
}


def _restore_missing_subject_prefix(sentence: str, recognized_words: list[str]) -> str:
    """避免 LLM 过度保守删掉主语（例如把“我在家”变成“在家”）。"""
    if not sentence or not recognized_words:
        return sentence
    first = (recognized_words[0] or '').strip()
    if first and first in PROTECTED_SUBJECT_WORDS and first not in sentence:
        return first + sentence
    return sentence


def _segments_to_words(segments: list[dict], label2class: dict[int, str]) -> list[str]:
    words: list[str] = []
    for seg in segments:
        words.append(label2class.get(seg['word'], str(seg['word'])))
    return words


def _filter_tail_pronoun_noise(segments: list[dict], label2class: dict[int, str]) -> list[dict]:
    if len(segments) < 2:
        return segments

    last = segments[-1]
    prev = segments[-2]
    last_word = label2class.get(last['word'], str(last['word']))
    prev_word = label2class.get(prev['word'], str(prev['word']))
    last_len = int(last.get('end_frame', 0)) - int(last.get('start_frame', 0))
    gap = int(last.get('start_frame', 0)) - int(prev.get('end_frame', 0))

    if prev_word == '谢谢' and last_word == '你' and last_len <= 6 and gap <= 2:
        return segments[:-1]
    return segments


def _score_segments_simple(segments: list[dict]) -> float:
    """无 LLM 时用于挑选候选结果的简单打分：总平均置信度为主，轻微惩罚过多词段。"""
    if not segments:
        return -1e9
    conf_sum = float(sum(seg.get('avg_conf', 0.0) for seg in segments))
    n = len(segments)
    return conf_sum - 0.05 * max(0, n - 1)


def assemble_sentence_llm_from_candidates(
    candidates: list[dict],
    *,
    api_key: str,
    base_url: str,
    model: str,
    timeout: float | None = None,
    banned_words: list[str] | None = None,
    system_prompt: str | None = None,
) -> str:
    """把多套候选词序列交给 LLM 选择并输出最终句子。"""
    lines = [
        '你将得到若干候选的“词序列”（来自不同窗口长度的手语识别结果）。',
        '每个候选可能包含错词/漏词/冗余词。请你综合判断，输出最终句子。',
        '要求：尽量保守（宁可少词），删掉明显不合理/重复/尾部误触发的词；必要时可少量补词让句子自然。',
        '只输出最终句子，不要解释，不要标点列表。',
        '',
    ]
    for c in candidates:
        wl = c.get('win_len')
        words = c.get('words', [])
        lines.append(f"候选(win_len={wl}): {' '.join(words)}")
    content = "\n".join(lines)
    # 复用 assemble_sentence_llm 的 SDK 兼容/降级逻辑
    if system_prompt is None:
        system_prompt = (
            '你需要完成的工作是从多个候选词序列中，推断出最自然、最可能的句子。\n'
            '候选词序列可能存在错词、重复或冗余；请你“宁可少词更保守”，删除明显不合理或尾部误触发的词。\n'
            '注意：若候选中包含“我/你/他/她/我们/你们/他们/她们”等主语且合理，请尽量保留，不要随意删除。\n'
            '必要时可少量补词让句子自然。回复时只输出最终句子，不要解释。'
        )
    if banned_words:
        bw = '、'.join([w for w in banned_words if w])
        if bw:
            system_prompt = system_prompt.rstrip() + f"\n禁止输出以下词：{bw}。如果候选中出现这些词，也请忽略。"
    return assemble_sentence_llm(
        [content],
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=system_prompt,
        timeout=timeout,
    )

def _get_hand_df(df: pd.DataFrame, hand: str) -> pd.DataFrame:
    return df[df['hand_type'] == hand].copy()


def _detect_timestamp_gap(ts: Optional[np.ndarray]) -> float:
    if ts is None or len(ts) < 2:
        return 0.0
    d = np.diff(ts.astype(np.float64))
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        return 0.0
    return float(np.max(d))


def _infer_sampling_period_ms(ts: Optional[np.ndarray], default: float) -> float:
    if ts is None or len(ts) < 2:
        return float(default)
    d = np.diff(ts.astype(np.float64))
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        return float(default)
    return float(np.median(d))


def process_continuous_csv(csv_path, active_hand='right', timeline_mode: str = TIMELINE_MODE_DEFAULT):
    """直接处理连续手语CSV，返回完整的 (T, 138) 序列。

    timeline_mode:
      - 'timestamp'：用 timestamp/ms 重采样对齐
      - 'frame_id'：用 frame_id 对齐（避免 timestamp 大断点导致补出超长序列）
      - 'auto'：默认。若检测到 timestamp 大断点则自动改为 frame_id
    """
    df = pd.read_csv(csv_path)
    
    # 按 hand_type 拆分左右手
    left_df = _get_hand_df(df, 'left')
    right_df = _get_hand_df(df, 'right')

    has_left = len(left_df) > 0
    has_right = len(right_df) > 0

    if not has_left and not has_right:
        raise ValueError("CSV 中无任何手数据")

    # 滤波
    if ENABLE_SMOOTH:
        for col in FEATURE_COLS:
            if has_left:
                left_df[col] = causal_moving_average(left_df[col].values, window_size=SMOOTH_WINDOW)
            if has_right:
                right_df[col] = causal_moving_average(right_df[col].values, window_size=SMOOTH_WINDOW)

    # 提取时间戳/帧号 + 特征
    def get_hand_data(hand_df):
        if hand_df is None or len(hand_df) == 0:
            return None, None
        # 保持和训练管线一致：先按 timestamp 排序
        hand_df = hand_df.sort_values('timestamp/ms')
        timestamps = hand_df['timestamp/ms'].values.astype(np.float64) if 'timestamp/ms' in hand_df.columns else None
        frame_ids = hand_df['frame_id'].values.astype(np.int64) if 'frame_id' in hand_df.columns else None
        features = hand_df[FEATURE_COLS].values.astype(np.float32)
        return (timestamps, frame_ids), features

    (left_ts, left_fid), left_feat = get_hand_data(left_df)
    (right_ts, right_fid), right_feat = get_hand_data(right_df)

    # 时间戳归零
    if left_ts is not None:
        left_ts = left_ts - left_ts[0]
    if right_ts is not None:
        right_ts = right_ts - right_ts[0]

    # 插值函数：支持 timestamp 或 frame_id
    def interp_hand_to_timeline(x, feat, target_x):
        if x is None or feat is None:
            return np.zeros((len(target_x), len(FEATURE_COLS)), dtype=np.float32)
        x = np.asarray(x, dtype=np.float64)
        sort_idx = np.argsort(x)
        x = x[sort_idx]
        feat = feat[sort_idx]
        unique_x, idx = np.unique(x, return_index=True)
        unique_feat = feat[idx]
        if len(unique_x) < 2:
            return np.tile(unique_feat, (len(target_x), 1)).astype(np.float32)
        f = interp1d(unique_x, unique_feat, axis=0, kind='linear',
                     bounds_error=False, fill_value='extrapolate')
        return f(target_x).astype(np.float32)

    # 决定统一时间轴：timestamp 或 frame_id
    timeline_mode = str(timeline_mode).lower()
    if timeline_mode not in ("auto", "timestamp", "frame_id"):
        raise ValueError("timeline_mode 必须为 auto/timestamp/frame_id")

    # 主动手基准序列（用于 dt/gap 判断）
    if active_hand == 'left':
        base_ts = left_ts if left_ts is not None else right_ts
        base_fid = left_fid if left_fid is not None else right_fid
    else:
        base_ts = right_ts if right_ts is not None else left_ts
        base_fid = right_fid if right_fid is not None else left_fid

    if timeline_mode == "auto":
        max_gap = max(_detect_timestamp_gap(left_ts), _detect_timestamp_gap(right_ts))
        if max_gap > MAX_TIMESTAMP_GAP_MS and base_fid is not None:
            timeline_mode = "frame_id"
        else:
            timeline_mode = "timestamp"

    if timeline_mode == "timestamp":
        if base_ts is None:
            raise ValueError("CSV 中无有效时间戳")
        dt = _infer_sampling_period_ms(base_ts, DEFAULT_SAMPLING_PERIOD_MS)
        t_min = float(base_ts[0])
        t_max = float(base_ts[-1])
        unified_axis = np.arange(t_min, t_max + dt, dt, dtype=np.float64)
        left_aligned = interp_hand_to_timeline(left_ts, left_feat, unified_axis)
        right_aligned = interp_hand_to_timeline(right_ts, right_feat, unified_axis)
    else:
        if base_fid is None:
            raise ValueError("CSV 中无有效 frame_id，无法使用 frame_id 时间轴")
        fid_min = int(np.min(base_fid))
        fid_max = int(np.max(base_fid))
        unified_axis = np.arange(fid_min, fid_max + 1, 1, dtype=np.float64)
        left_aligned = interp_hand_to_timeline(left_fid, left_feat, unified_axis)
        right_aligned = interp_hand_to_timeline(right_fid, right_feat, unified_axis)

    # 不做端点检测，直接用完整序列
    start_idx, end_idx = 0, len(unified_axis) - 1
    left_seg = left_aligned[start_idx:end_idx+1]
    right_seg = right_aligned[start_idx:end_idx+1]

    # 拼接：左手 + 右手 = 138 维
    final_seq = np.concatenate([left_seg, right_seg], axis=-1)
    return final_seq.astype(np.float32)


def infer_from_csv(
    csv_path: str,
    *,
    model_path: str = 'models/signblstm_best.pth',
    active_hand: str = 'right',
    mean_std_dir: str = 'data/processed/final_blstm_dataset/normalize',
    timeline_mode: str = TIMELINE_MODE_DEFAULT,
    win_len: int = SEQ_LEN,
    win_len_ensemble: str = 'auto',
    win_len_candidates: str = '16,20',
    step: int = 1,
    conf_low: float = 0.30,
    energy_threshold: float = 0.0,
    min_consecutive_windows: int = 2,
    gap_merge_max: int = 5,
    endpoint: str = ENDPOINT_MODE_DEFAULT,
    remove_words: str | list[str] = '',
    enable_llm_assemble: bool | None = None,
    assemble_api_key: str = '',
    assemble_base_url: str = 'https://api.deepseek.com',
    assemble_model: str = 'deepseek-chat',
    assemble_timeout: float | None = None,
    assemble_system_prompt: str | None = None,
    save_intermediate: bool = False,
) -> dict:
    """从连续 CSV 推理出词段与最终句子（供控制器/服务端复用）。

    返回 dict：
      - sentence: str
      - recognized_words: list[str]
      - segments: list[dict]
      - candidate_results: list[dict]  # 每个 win_len 的候选词序列（只保留轻量字段）
    """
    if step <= 0:
        raise ValueError("step 必须为正整数")
    if win_len_ensemble == 'off' and win_len <= 0:
        raise ValueError("win_len 必须为正整数")
    if not (0.0 <= conf_low <= 1.0):
        raise ValueError("conf_low 必须在 [0,1] 范围内")
    if min_consecutive_windows <= 0:
        raise ValueError("min_consecutive_windows 必须为正整数")

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    model = SignBLSTM(input_dim=checkpoint['input_dim'],
                      hidden_dim=checkpoint['hidden_dim'],
                      num_classes=checkpoint['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    label2class_path = os.path.join(mean_std_dir, '..', 'meta', 'label2class.json')
    with open(label2class_path, 'r', encoding='utf-8') as f:
        label2class = json.load(f)
    label2class = {int(k): v for k, v in label2class.items()}

    mean = np.load(os.path.join(mean_std_dir, 'normalize_mean.npy')).astype(np.float32)
    std = np.load(os.path.join(mean_std_dir, 'normalize_std.npy')).astype(np.float32)
    std[std == 0] = 1e-8

    if isinstance(remove_words, list):
        banned_words = [str(x) for x in remove_words]
    else:
        banned_words = _parse_str_list(str(remove_words))
    banned_set = set(banned_words)

    seq = process_continuous_csv(csv_path, active_hand, timeline_mode=timeline_mode)
    if win_len_ensemble == 'auto':
        win_len_list = [wl for wl in _parse_int_list(win_len_candidates) if wl > 0]
        if not win_len_list:
            win_len_list = [win_len]
    else:
        win_len_list = [win_len]

    seq = _endpoint_trim_sequence(seq, active_hand=active_hand, win_len=max(win_len_list), mode=endpoint)

    candidate_results: list[dict] = []
    for wl in win_len_list:
        predictions_i, segments_i = run_inference_on_sequence(
            seq,
            model,
            mean,
            std,
            label2class,
            active_hand,
            win_len=wl,
            step=step,
            conf_low=conf_low,
            energy_threshold=energy_threshold,
            min_consecutive_windows=min_consecutive_windows,
            gap_merge_max=gap_merge_max,
        )

        if banned_set:
            segments_filtered = [
                seg for seg in segments_i
                if label2class.get(seg['word'], str(seg['word'])) not in banned_set
            ]
        else:
            segments_filtered = segments_i
        segments_filtered = _filter_tail_pronoun_noise(segments_filtered, label2class)

        candidate_results.append({
            'win_len': wl,
            'predictions': predictions_i,
            'segments': segments_i,
            'segments_filtered': segments_filtered,
            'words': _segments_to_words(segments_filtered, label2class),
            'score': _score_segments_simple(segments_filtered),
        })

    best = max(candidate_results, key=lambda x: x['score']) if candidate_results else None
    predictions = best['predictions'] if best else []
    segments = best['segments_filtered'] if best else []

    recognized_words: list[str] = []
    for seg in segments:
        recognized_words.append(label2class.get(seg['word'], str(seg['word'])))

    sentence = "".join(recognized_words)
    if enable_llm_assemble is None:
        enable_llm_assemble = bool(assemble_api_key)

    if enable_llm_assemble and recognized_words:
        system_prompt = assemble_system_prompt
        if not system_prompt:
            system_prompt = (
                '你需要完成的工作是把若干“手语识别出来的词”组词成句。\n'
                '这些词可能存在少量错词、重复词或冗余词；请你宁可少词更保守，删除明显不合理/重复/尾部误触发的词。\n'
                '注意：若输入中包含“我/你/他/她/我们/你们/他们/她们”等主语且合理，请尽量保留，不要随意删除。\n'
                '必要时可少量补词让句子自然。回复时只输出最终句子，不要解释。'
            )

        if banned_words:
            bw = '、'.join([w for w in banned_words if w])
            if bw:
                system_prompt = system_prompt.rstrip() + f"\n禁止输出以下词：{bw}。如果输入中出现这些词，也请忽略。"

        try:
            if win_len_ensemble == 'auto' and len(candidate_results) > 1:
                sentence = assemble_sentence_llm_from_candidates(
                    candidate_results,
                    api_key=assemble_api_key,
                    base_url=assemble_base_url,
                    model=assemble_model,
                    timeout=assemble_timeout,
                    banned_words=banned_words,
                )
            else:
                sentence = assemble_sentence_llm(
                    recognized_words,
                    api_key=assemble_api_key,
                    base_url=assemble_base_url,
                    model=assemble_model,
                    system_prompt=system_prompt,
                    timeout=assemble_timeout,
                )
        except Exception:
            sentence = "".join(recognized_words)

    if banned_words:
        sentence = _strip_banned_from_text(sentence, banned_words)
    sentence = _restore_missing_subject_prefix(sentence, recognized_words)

    if save_intermediate:
        np.save('window_predictions.npy', predictions)
        np.save('word_segments.npy', segments)

    return {
        'sentence': sentence,
        'recognized_words': recognized_words,
        'segments': segments,
        'candidate_results': [
            {k: v for k, v in c.items() if k in ('win_len', 'words', 'score')}
            for c in candidate_results
        ],
    }


def assemble_sentence_llm(
    words: List[str],
    *,
    api_key: Optional[str],
    base_url: str,
    model: str,
    system_prompt: str,
    timeout: Optional[float] = None,
) -> str:
    """把词序列用 LLM 连成句子。失败时抛异常，外层可降级为简单拼接。"""
    try:
        from openai import OpenAI  # type: ignore
    except Exception as e:
        raise RuntimeError("未安装 openai SDK，请先执行: pip install openai") from e

    if not words:
        return ""
    if not api_key:
        raise RuntimeError("缺少 API Key：请使用 --assemble_api_key 或设置 DEEPSEEK_API_KEY")

    # DeepSeek 提供 OpenAI SDK 兼容接口：base_url=https://api.deepseek.com, model=deepseek-chat
    # 兼容不同版本 openai SDK：有的版本支持在 client 或 request 级别传 timeout，有的则不支持。
    client_kwargs = {"api_key": api_key, "base_url": base_url}
    if timeout is not None:
        client_kwargs["timeout"] = timeout
    try:
        client = OpenAI(**client_kwargs)
    except TypeError:
        client = OpenAI(api_key=api_key, base_url=base_url)

    char_string = " ".join(words)
    create_kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": char_string},
        ],
        stream=False,
    )
    try:
        # 部分 SDK 允许在 request 级别传 timeout
        if timeout is not None:
            create_kwargs["timeout"] = timeout
        response = client.chat.completions.create(**create_kwargs)
    except TypeError:
        # 不支持 timeout 参数时降级重试
        create_kwargs.pop("timeout", None)
        response = client.chat.completions.create(**create_kwargs)

    text = response.choices[0].message.content
    return (text or "").strip()


class RealtimeSentenceAssembler:
    """实时组句缓冲器：用于“实时词汇分割推理”场景。

    用法（伪代码）：
      assembler = RealtimeSentenceAssembler(
          enabled=True,
          api_key=..., base_url='https://api.deepseek.com', model='deepseek-chat',
          system_prompt='...', timeout=10,
          min_llm_interval_s=1.0,
      )
      for each finalized_word in stream:
          assembler.add_word(finalized_word)   # 只缓存，不必每次都调 LLM
      final_sentence = assembler.finalize()    # 最终调用一次 LLM 生成句子

    说明：
      - 默认只在 finalize() 时调用一次 LLM，避免实时场景高频请求。
      - 你也可以在 add_word(force_llm=True) 时强制即时组句（会更耗时/更费配额）。
    """

    def __init__(
        self,
        *,
        enabled: bool,
        api_key: Optional[str],
        base_url: str,
        model: str,
        system_prompt: str,
        timeout: Optional[float] = None,
        min_llm_interval_s: float = 1.0,
        banned_words: Optional[list[str]] = None,
    ):
        self.enabled = bool(enabled)
        self.api_key = api_key or ""
        self.base_url = base_url
        self.model = model
        self.system_prompt = system_prompt
        self.timeout = timeout
        self.min_llm_interval_s = float(min_llm_interval_s)

        self.banned_words = [w for w in (banned_words or []) if (w or '').strip()]
        self._banned_set = set(self.banned_words)

        self.words: List[str] = []
        self._last_llm_call_ts: float = 0.0
        self.last_sentence: str = ""

    def add_word(self, word: str, *, force_llm: bool = False) -> str:
        word = (word or "").strip()
        if not word:
            return self.last_sentence
        if self._banned_set and word in self._banned_set:
            return self.last_sentence
        self.words.append(word)
        if force_llm:
            return self._assemble(force=True)
        return self.last_sentence

    def finalize(self) -> str:
        return self._assemble(force=True)

    def _assemble(self, *, force: bool) -> str:
        if not self.words:
            self.last_sentence = ""
            return ""

        # 不启用/无 key 时：直接拼接（保证实时系统永远有输出）
        if not self.enabled or not self.api_key:
            self.last_sentence = "".join(self.words)
            return self.last_sentence

        now = time.time()
        if (not force) and (now - self._last_llm_call_ts) < self.min_llm_interval_s:
            return self.last_sentence

        try:
            self.last_sentence = assemble_sentence_llm(
                self.words,
                api_key=self.api_key,
                base_url=self.base_url,
                model=self.model,
                system_prompt=self.system_prompt,
                timeout=self.timeout,
            )
        except Exception:
            # 失败时降级为简单拼接
            self.last_sentence = "".join(self.words)

        if self.banned_words:
            self.last_sentence = _strip_banned_from_text(self.last_sentence, self.banned_words)
        self.last_sentence = _restore_missing_subject_prefix(self.last_sentence, self.words)

        self._last_llm_call_ts = now
        return self.last_sentence

# ==================== 连续识别核心（参数可通过命令行覆盖） ====================
STEP = 5
CONF_HIGH = 0.7
CONF_LOW = 0.4
ENERGY_THRESHOLD = 0.0
MIN_CONSECUTIVE_WINDOWS = 2
GAP_MERGE_MAX = 5

def compute_energy(window_feat, active_hand='right'):
    if active_hand == 'left':
        active = window_feat[:, :69]
    else:
        active = window_feat[:, 69:138]
    diff = np.diff(active, axis=0)
    mod = np.linalg.norm(diff, axis=1)
    return np.mean(mod)

def cluster_windows(
    predictions,
    *,
    step,
    min_consecutive_windows,
    gap_merge_max,
    possible_window_count=None,
):
    if not predictions:
        return []

    # 当总窗口数很少时，允许单窗口成段（否则短录制会永远无结果）
    if possible_window_count is not None and possible_window_count < min_consecutive_windows:
        effective_min = 1
    else:
        effective_min = min_consecutive_windows

    # 1. 按相邻且同词聚类（窗口起点相邻）
    clusters = []
    current_cluster = [predictions[0]]
    for i in range(1, len(predictions)):
        prev = predictions[i-1]
        curr = predictions[i]
        if curr['word'] == prev['word'] and (curr['start_frame'] - prev['start_frame']) <= step + 2:
            current_cluster.append(curr)
        else:
            clusters.append(current_cluster)
            current_cluster = [curr]
    clusters.append(current_cluster)

    # 2. 过滤短簇并计算区间（用窗口真实边界，避免短序列时 center±SEQ_LEN/2 失真）
    word_segments = []
    for cluster in clusters:
        if len(cluster) >= effective_min:
            start_frame = int(min(c['start_frame'] for c in cluster))
            end_frame = int(max(c['end_frame'] for c in cluster))
            avg_conf = np.mean([c['conf'] for c in cluster])
            word_segments.append({
                'word': cluster[0]['word'],
                'start_frame': max(0, start_frame),
                'end_frame': end_frame,
                'avg_conf': avg_conf
            })

    if not word_segments:
        return []

    # 3. 合并相邻同词区间
    merged = [word_segments[0]]
    for seg in word_segments[1:]:
        last = merged[-1]
        if seg['word'] == last['word'] and (seg['start_frame'] - last['end_frame']) <= gap_merge_max:
            last['end_frame'] = seg['end_frame']
            last['avg_conf'] = max(last['avg_conf'], seg['avg_conf'])
        else:
            merged.append(seg)

    # 4. 处理不同词之间的重叠
    merged.sort(key=lambda x: x['start_frame'])
    resolved = []
    for seg in merged:
        if not resolved:
            resolved.append(seg)
            continue
        prev = resolved[-1]
        if seg['start_frame'] < prev['end_frame']:
            if seg['avg_conf'] > prev['avg_conf']:
                prev['end_frame'] = seg['start_frame']
                if prev['end_frame'] <= prev['start_frame']:
                    resolved.pop()
                resolved.append(seg)
            else:
                seg['start_frame'] = prev['end_frame']
                if seg['start_frame'] < seg['end_frame']:
                    resolved.append(seg)
        else:
            resolved.append(seg)
    return resolved

def run_inference_on_sequence(
    seq,
    model,
    mean,
    std,
    label2class,
    active_hand,
    *,
    win_len,
    step,
    conf_low,
    energy_threshold,
    min_consecutive_windows,
    gap_merge_max,
):
    T = seq.shape[0]
    if win_len <= 0:
        raise ValueError("win_len 必须为正整数")
    if T < win_len:
        raise ValueError(f"序列长度 {T} 小于窗口长度 {win_len}")

    possible_window_count = (T - win_len) // step + 1

    predictions = []
    print(f"\n参数: T={T}, win_len={win_len}, model_seq_len={SEQ_LEN}, step={step}, possible_windows={possible_window_count}")
    print("\n===== 窗口详情 =====")
    for start in range(0, T - win_len + 1, step):
        window_raw = seq[start:start + win_len]
        # 模型输入固定 40 帧；检测窗口可以更短，通过插值/裁剪补到 40
        window = adjust_seq_length(window_raw, SEQ_LEN, mode=ADJUST_MODE)
        window_norm = (window - mean) / std

        energy = compute_energy(window_norm, active_hand)

        inp = torch.from_numpy(window_norm).float().unsqueeze(0)
        with torch.no_grad():
            logits = model(inp)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()
        pred_word = int(np.argmax(probs))
        conf = probs[pred_word]
        word_name = label2class.get(pred_word, str(pred_word))

        status = "保留"
        if energy < energy_threshold:
            status = "能量过低"
        elif conf < conf_low:
            status = "置信度过低"

        center_frame = start + win_len // 2
        window_start = int(start)
        window_end = int(start + win_len)
        print(f"中心帧={center_frame:3d}  预测={word_name:4s}  置信度={conf:.3f}  能量={energy:.3f}  → {status}")

        if energy < energy_threshold or conf < conf_low:
            continue

        predictions.append({
            'start_frame': window_start,
            'end_frame': window_end,
            'center_frame': center_frame,
            'word': pred_word,
            'conf': conf
        })

    segments = cluster_windows(
        predictions,
        step=step,
        min_consecutive_windows=min_consecutive_windows,
        gap_merge_max=gap_merge_max,
        possible_window_count=possible_window_count,
    )
    return predictions, segments

# ==================== 主程序 ====================
def main():
    parser = argparse.ArgumentParser(description="【真实连续手语版】直接处理连续手语CSV，无需拼接")
    parser.add_argument('--csv', required=True, help='真实连续手语 CSV 文件路径')
    parser.add_argument('--model', default='models/signblstm_best.pth')
    parser.add_argument('--active_hand', default='right', choices=['left', 'right'])
    parser.add_argument('--mean_std_dir', default='data/processed/final_blstm_dataset/normalize')
    parser.add_argument('--timeline', default=TIMELINE_MODE_DEFAULT, choices=['auto', 'timestamp', 'frame_id'],
                        help='连续序列统一时间轴：auto(默认)/timestamp/frame_id。timestamp 存在大断点时建议用 frame_id')
    parser.add_argument('--win_len', type=int, default=SEQ_LEN, help='检测窗口长度(帧)。可小于 40，送入模型前会插值到 40')
    parser.add_argument('--win_len_ensemble', choices=['auto', 'off'], default='auto',
                        help='是否自动使用多种 win_len 候选（避免不同样本手动切参数）：auto/off')
    parser.add_argument('--win_len_candidates', default='16,20',
                        help='win_len 候选列表(逗号分隔)，例如 16,20；仅在 win_len_ensemble=auto 时生效')
    parser.add_argument('--step', type=int, default=1, help='滑窗步长(帧)。短序列建议 1~2')
    parser.add_argument('--conf_low', type=float, default=0.30, help='低置信度阈值(低于则丢弃该窗口)')
    parser.add_argument('--energy_threshold', type=float, default=0.0, help='能量阈值(低于则丢弃该窗口)')
    parser.add_argument('--min_consecutive_windows', type=int, default=2, help='同词至少连续命中窗口数才成段')
    parser.add_argument('--gap_merge_max', type=int, default=5, help='同词段之间最大间隔(帧)，小于则合并')

    # 自动端点裁剪：减少开头/结尾静止段引入的误判（默认开启）
    parser.add_argument('--endpoint', choices=['auto', 'off'], default=ENDPOINT_MODE_DEFAULT,
                        help='端点裁剪模式：auto=自动裁剪静止段；off=关闭')

    # 可选：把识别词序列连成句子（DeepSeek/OpenAI SDK 兼容）
    # 用法示例（Windows PowerShell）：
    #   $env:DEEPSEEK_API_KEY='你的key'
    #   python src\src_core\continuous_infer.py --csv data/raw/wozaijia.csv --win_len 16
    # 或者直接传参（不依赖环境变量）：
    #   python src\src_core\continuous_infer.py --csv data/raw/wozaijia.csv --win_len 16 --assemble_api_key 你的key
    # 说明：只要检测到有 assemble_api_key（环境变量或参数），会自动启用大模型组句；否则降级为简单拼接。
    parser.add_argument('--assemble', action='store_true', help='强制启用大模型组句（一般不需要；有 key 会自动启用）')
    parser.add_argument('--no_assemble', action='store_true', help='显式关闭组句（即使提供了 key）')
    parser.add_argument('--assemble_api_key', default=os.environ.get('DEEPSEEK_API_KEY', ''),
                        help='DeepSeek API Key；也可通过环境变量 DEEPSEEK_API_KEY 提供')
    parser.add_argument('--assemble_base_url', default='https://api.deepseek.com', help='DeepSeek base_url')
    parser.add_argument('--assemble_model', default='deepseek-chat', help='DeepSeek 模型名')
    parser.add_argument('--assemble_timeout', type=float, default=None, help='LLM 请求超时(秒)')
    parser.add_argument('--remove_words', default='',
                        help='从识别/候选/组句输出中剔除指定词(逗号分隔)，例如：谢谢,高兴')
    parser.add_argument('--assemble_system_prompt',
                        default=(
                            '你需要完成的工作是把若干“手语识别出来的词”组词成句。\n'
                            '这些词可能存在少量错词、重复词或冗余词；请你宁可少词更保守，删除明显不合理/重复/尾部误触发的词。\n'
                            '注意：若输入中包含“我/你/他/她/我们/你们/他们/她们”等主语且合理，请尽量保留，不要随意删除。\n'
                            '必要时可少量补词让句子自然。回复时只输出最终句子，不要解释。'
                        ),
                        help='组句 system prompt')
    args = parser.parse_args()

    # 加载模型与标签映射
    checkpoint = torch.load(args.model, map_location='cpu', weights_only=True)
    model = SignBLSTM(input_dim=checkpoint['input_dim'],
                      hidden_dim=checkpoint['hidden_dim'],
                      num_classes=checkpoint['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    label2class_path = os.path.join(args.mean_std_dir, '..', 'meta', 'label2class.json')
    with open(label2class_path, 'r', encoding='utf-8') as f:
        label2class = json.load(f)
    label2class = {int(k): v for k, v in label2class.items()}

    # 归一化参数
    mean = np.load(os.path.join(args.mean_std_dir, 'normalize_mean.npy')).astype(np.float32)
    std = np.load(os.path.join(args.mean_std_dir, 'normalize_std.npy')).astype(np.float32)
    std[std == 0] = 1e-8

    banned_words = _parse_str_list(args.remove_words)
    banned_set = set(banned_words)
    if banned_words:
        print(f"将剔除词：{', '.join(banned_words)}")

    # 【核心修改】直接处理连续CSV，得到完整序列
    print(f"正在处理连续手语 CSV: {args.csv}")
    seq = process_continuous_csv(args.csv, args.active_hand, timeline_mode=args.timeline)
    print(f"连续序列生成完毕，形状: {seq.shape}")

    if args.step <= 0:
        raise ValueError("--step 必须为正整数")
    if args.win_len_ensemble == 'off' and args.win_len <= 0:
        raise ValueError("--win_len 必须为正整数")
    if not (0.0 <= args.conf_low <= 1.0):
        raise ValueError("--conf_low 必须在 [0,1] 范围内")
    if args.min_consecutive_windows <= 0:
        raise ValueError("--min_consecutive_windows 必须为正整数")

    # win_len 候选（用于“同一条命令适配不同样本”）
    if args.win_len_ensemble == 'auto':
        win_len_candidates = [wl for wl in _parse_int_list(args.win_len_candidates) if wl > 0]
        if not win_len_candidates:
            win_len_candidates = [args.win_len]
    else:
        win_len_candidates = [args.win_len]

    # 端点裁剪（在滑窗之前进行）
    seq_before = seq
    seq = _endpoint_trim_sequence(seq, active_hand=args.active_hand, win_len=max(win_len_candidates), mode=args.endpoint)
    if seq is not seq_before:
        print(f"端点裁剪: {seq_before.shape[0]} 帧 -> {seq.shape[0]} 帧 (mode={args.endpoint})")

    # 推理（可选：多 win_len 候选集成）
    candidate_results: list[dict] = []
    for wl in win_len_candidates:
        predictions_i, segments_i = run_inference_on_sequence(
            seq,
            model,
            mean,
            std,
            label2class,
            args.active_hand,
            win_len=wl,
            step=args.step,
            conf_low=args.conf_low,
            energy_threshold=args.energy_threshold,
            min_consecutive_windows=args.min_consecutive_windows,
            gap_merge_max=args.gap_merge_max,
        )

        if banned_set:
            segments_filtered = [
                seg for seg in segments_i
                if label2class.get(seg['word'], str(seg['word'])) not in banned_set
            ]
        else:
            segments_filtered = segments_i
        segments_filtered = _filter_tail_pronoun_noise(segments_filtered, label2class)
        candidate_results.append({
            'win_len': wl,
            'predictions': predictions_i,
            'segments': segments_i,
            'segments_filtered': segments_filtered,
            'words': _segments_to_words(segments_filtered, label2class),
            'score': _score_segments_simple(segments_filtered),
        })

    # 选择一个“最佳”候选用于打印 segments / 保存中间数据
    best = max(candidate_results, key=lambda x: x['score']) if candidate_results else None
    predictions = best['predictions'] if best else []
    segments = best['segments_filtered'] if best else []

    print("\n========== 识别结果 ==========")
    if not segments:
        print("未检测到有效词汇")
    else:
        recognized_words = []
        for seg in segments:
            word_name = label2class.get(seg['word'], str(seg['word']))
            recognized_words.append(word_name)
            print(f"词: {word_name} | 起始帧: {seg['start_frame']} | 结束帧: {seg['end_frame']} | 平均置信度: {seg['avg_conf']:.3f}")

        if args.win_len_ensemble == 'auto' and len(candidate_results) > 1:
            print("\n========== 候选词序列(不同win_len) ==========")
            for c in candidate_results:
                print(f"win_len={c['win_len']}: {' '.join(c['words'])}")

        # 默认行为：只要识别到了词，就输出“组句结果”。
        # 若提供了 key（环境变量或参数）且未显式关闭，则用大模型组句；否则降级为简单拼接。
        enable_llm_assemble = (not args.no_assemble) and (args.assemble or bool(args.assemble_api_key))
        if not enable_llm_assemble:
            if args.no_assemble:
                print("\n[组句] 已关闭（--no_assemble）")
            elif not args.assemble_api_key:
                print("\n[组句] 未检测到 DEEPSEEK_API_KEY/--assemble_api_key，当前使用简单拼接（如需大模型组句，请先设置 key）")
            else:
                print("\n[组句] 当前使用简单拼接")
        sentence = "".join(recognized_words)
        if enable_llm_assemble:
            try:
                print(f"\n[组句] LLM 已启用：model={args.assemble_model} base_url={args.assemble_base_url}")
                if args.win_len_ensemble == 'auto' and len(candidate_results) > 1:
                    sentence = assemble_sentence_llm_from_candidates(
                        candidate_results,
                        api_key=args.assemble_api_key,
                        base_url=args.assemble_base_url,
                        model=args.assemble_model,
                        timeout=args.assemble_timeout,
                        banned_words=banned_words,
                    )
                else:
                    system_prompt = args.assemble_system_prompt
                    if banned_words:
                        bw = '、'.join([w for w in banned_words if w])
                        if bw:
                            system_prompt = system_prompt.rstrip() + f"\n禁止输出以下词：{bw}。如果输入中出现这些词，也请忽略。"
                    sentence = assemble_sentence_llm(
                        recognized_words,
                        api_key=args.assemble_api_key,
                        base_url=args.assemble_base_url,
                        model=args.assemble_model,
                        system_prompt=system_prompt,
                        timeout=args.assemble_timeout,
                    )
            except Exception as e:
                print(f"\n[组句失败，已降级为简单拼接] {e}")
                sentence = "".join(recognized_words)

        if banned_words:
            sentence = _strip_banned_from_text(sentence, banned_words)

        # 防止 LLM 过度保守删主语
        sentence = _restore_missing_subject_prefix(sentence, recognized_words)

        print(f"\n========== 组句结果 ==========")
        print(sentence)

    np.save('window_predictions.npy', predictions)
    np.save('word_segments.npy', segments)
    print(f"\n中间数据已保存：window_predictions.npy ({len(predictions)} 个窗口), word_segments.npy")

if __name__ == '__main__':
    main()
