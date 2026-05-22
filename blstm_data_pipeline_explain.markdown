# BLSTM 数据预处理脚本说明书（极详细版）

> 面向 C 语言基础、对 Python/Pandas 不熟悉的读者。
> 对应代码文件：`src/blstm_data_pipeline.py`

## 0. 程序入口（相当于 C 的 main）在哪里

在 Python 里，常见入口写法是：

```python
if __name__ == "__main__":
    run_full_pipeline()
```

含义：
- 你“直接运行”这个 `.py` 文件时，才会执行 `run_full_pipeline()`。
- 如果别的文件只是 `import` 它，不会自动执行。

所以：**这份脚本真正执行的入口是 `run_full_pipeline()`。**

---

## 1. 全流程一眼看懂（文本流程图）

```
读取 CSV (data/raw/data_raw_common.csv)
   |
   v
按 sample_id 分组 -> 每个 sample_id = 1 次录制 = 1 个样本
   |
   v
第 1 步：因果滑动平均滤波（降噪）
   |
   v
第 2 步：动作端点检测（裁出有效动作片段）
   |
   v
第 3 步：统一序列长度（变成固定 40 帧）
   |
   v
第 4 步：归一化 + 切分训练/测试集
   |
   v
保存输出：train/test 的 .npy + 映射/信息的 .json
```

---

## 2. “你只需要改这里”的参数区（每个变量在干嘛）

### 2.1 路径
- `RAW_CSV_PATH`：原始数据 CSV 路径。
- `OUTPUT_ROOT_DIR`：输出目录根路径。

### 2.2 列名/特征
- `SAMPLE_ID_COL`：样本 ID 列名（一次录制对应一个 sample_id）。
- `LABEL_COL`：标签列名（手语类别）。
- `FEATURE_COLS`：特征列名列表（传感器的 69 维）。
  - 若你把它设成空列表 `[]`，代码会自动用“除了 sample_id/label/time/timestamp 之外的所有列”。

### 2.3 第 1 步：因果滑动平均滤波
- `ENABLE_SMOOTH`：是否开启滤波。
- `SMOOTH_WINDOW`：窗口大小（建议 3~7）。
  - 例如 5：当前帧用（当前 + 前 4 帧）的平均。

### 2.4 第 2 步：动作端点检测
- `ENABLE_ENDPOINT_DETECT`：是否开启端点检测。
- `MODLENGTH_CALC_MODE = "frame_diff"`：用帧间变化（差分）当作动作强度。
- `HIGH_THRESHOLD_COEF / LOW_THRESHOLD_COEF`：阈值系数。
- `THRESHOLD_STAT_TYPE`：`median` 用中位数更抗异常值。
- `MIN_VALID_FRAMES`：动作片段最少帧数。

### 2.5 第 3 步：统一长度
- `SEQ_LEN = 40`：BLSTM 固定输入帧数。
- `ADJUST_MODE`：
  - `interp`：线性插值（会“生成”中间帧，得到 40 帧）；
  - `trunc_pad`：超过就截断，不足就重复最后一帧填满。

### 2.6 第 4 步：归一化与划分
- `ENABLE_NORMALIZE`：是否做 z-score 归一化。
- `TRAIN_TEST_SPLIT_RATIO`：训练集比例。
- `RANDOM_SEED`：随机种子。

---

## 3. 第 1 步：因果滑动平均滤波（逐行解释）

对应函数：`causal_moving_average(data, window_size=5)`

把它理解成：对每一个时间点 t，把最近 `window_size` 帧取平均，减少噪声。

- `frame_num = data.shape[0]`
  - 取帧数（时间长度）。
- `if window_size <= 1 or frame_num == 0: return data`
  - 窗口太小或没数据，不处理。
- `if window_size > frame_num: window_size = frame_num`
  - 避免窗口比数据还长导致越界。
- `cumsum = np.cumsum(data, axis=0)`
  - “累加和”，用于快速求某段窗口的和。
- `smoothed = np.empty_like(data, dtype=np.float64)`
  - 创建输出数组，计算用 float64 更稳。
- `for t in range(frame_num):`
  - 逐帧做平滑。
  - `start = t - window_size + 1`
    - 窗口起点（只看过去，所以叫“因果”）。
  - `if start <= 0:`
    - 序列开头窗口还不满。
    - `window_sum = cumsum[t]`：0..t 的和。
    - `current_window = t + 1`：实际用了多少帧。
  - `else:`
    - 窗口满了。
    - `window_sum = cumsum[t] - cumsum[start - 1]`：start..t 的和。
    - `current_window = window_size`
  - `smoothed[t] = window_sum / current_window`
    - 求平均。
- `return smoothed.astype(data.dtype, copy=False)`
  - 返回结果（类型尽量保持不变）。

---

## 4. 第 2 步：动作端点检测（逐段解释）

目标：从一段完整录制里，找出“真正动作”开始/结束的区间，去掉前后静止。

### 4.1 动作强度计算 `calc_frame_modlength(gt_data, mode="frame_diff")`

- `flatten_data = gt_data.reshape(frame_num, -1)`
  - 把每帧 69 维特征拉成 1 行。
- `np.diff(..., axis=0)`
  - 相邻帧做差：如果动作大，差就大。
- `np.linalg.norm(..., axis=1)`
  - 对差分向量求“长度”（模长），得到每一帧的动作强度。

### 4.2 端点裁剪 `action_endpoint_detection(gt_data)`

- 算出每帧动作强度 `modlength_array`。
- 用中位数/均值做基准，乘以系数得到高/低阈值。
- `high_mask` 标出“动作明显”的帧。
- 从第一个明显帧往前找低阈值以下的位置作为起点。
- 从最后一个明显帧往后找低阈值以下的位置作为终点。
- 截取区间返回。

注意：你当前代码在 `frame_num <= MIN_VALID_FRAMES` 时返回的 `(0, frame_num)` 末尾索引有点不严格（更像是长度而不是索引），但只影响记录信息，不影响切片本身。

---

## 5. 第 3 步：统一长度到 40 帧（逐段解释）

函数：`adjust_seq_length(gt_data, target_seq_len, mode="interp")`

- `interp`：把时间轴归一化到 0~1，然后做线性插值，得到固定 40 帧。
- `trunc_pad`：
  - 长度 > 40：直接取前 40 帧（截断）；
  - 长度 < 40：重复最后一帧，补到 40 帧（填充）。

---

## 6. 第 4 步：归一化 + 划分训练/测试（逐段解释）

### 6.1 归一化 `normalize_data(train_data, test_data)`

- 在训练集上计算每个特征的 `mean` 和 `std`。
- 用训练集的 `mean/std` 去归一化训练集和测试集：
  - `x_norm = (x - mean) / std`

### 6.2 划分 `split_train_test(...)`

- 用 `train_test_split` 按比例划分。
- `stratify=all_labels`：尽量保持训练/测试里各类别比例相近。

---

## 7. 主流程 `run_full_pipeline()`（你可以当成“总控函数”）

按顺序做：
1. 创建输出目录。
2. 读取 CSV 到 `df`（DataFrame：可以理解成一张表）。
3. 用 `groupby(sample_id)` 把“同一次录制的多行帧”分成一组。
4. 为每个类别建立数字标签（字符串 -> int）。
5. 对每个样本（每个 sample_id）依次执行：
   - 第 1 步平滑
   - 第 2 步端点检测
   - 第 3 步统一长度
   - 收集到 `all_data/all_labels`
6. 把所有样本堆成 NumPy 数组（BLSTM 常用输入）：形状约为 `(样本数, 40, 69)`。
7. 第 4 步：划分训练/测试 + 归一化。
8. 保存输出：
   - `train_data.npy / train_labels.npy`
   - `test_data.npy / test_labels.npy`
   - `normalize_mean.npy / normalize_std.npy`
   - `class2label.json / label2class.json`
   - `sample_process_info.json`

---

## 8. 你该怎么运行（最关键）

在项目根目录（`d:\project`）运行：

```bash
python src/blstm_data_pipeline.py
```

第一次可能需要装依赖：

```bash
pip install numpy pandas tqdm scipy scikit-learn
```

---

## 9. 输出文件你该怎么看

输出目录：`data/processed/final_blstm_dataset/`

- `train_data.npy`：训练数据，形状 `(N_train, 40, 69)`
- `train_labels.npy`：训练标签，形状 `(N_train,)`
- `test_data.npy` / `test_labels.npy`：测试集同理
- `class2label.json`：类别字符串 -> 数字
- `label2class.json`：数字 -> 类别字符串
- `sample_process_info.json`：每个 sample 的处理信息（帧数、端点等）
