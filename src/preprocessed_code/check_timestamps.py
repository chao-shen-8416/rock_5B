import pandas as pd
import os

# ====================== 配置区（你只需要改这里的参数）======================
# 你的CSV文件路径（把引号里的内容换成你自己的文件路径）
CSV_FILE_PATH = r"D:\project\data\raw\data_raw.csv"

# 列名配置（和你的CSV列名严格对应，从截图里提取的，不用改）
SAMPLE_ID_COL = "sample_id"       # 动作标志列名（英文表头）
TIMESTAMP_COL = "timestamp/ms"    # 时间戳列名（英文表头）
# ==============================================================================

def check_timestamp_abnormal():
    print("="*60)
    print("开始检查数据集时间戳异常...")
    print("="*60)

    # 1. 读取CSV文件（适配你的多行表头：第10行为列名）
    # 自动探测编码，依次尝试多种常见编码
    encodings_to_try = ["utf-8", "gbk", "utf-8-sig", "latin1"]
    last_err = None
    for enc in encodings_to_try:
        try:
            df = pd.read_csv(CSV_FILE_PATH, header=0, encoding=enc, sep=',', on_bad_lines='skip', engine='python')
            # 去除所有列名的前后空白
            df.columns = [col.strip() for col in df.columns]
            print(f"✅ 成功读取数据集，使用编码: {enc}，分隔符: Tab，异常行已自动跳过")
            print(f"实际读取到的列名：{list(df.columns)}")
            break
        except Exception as e:
            last_err = e
    else:
        print(f"❌ 读取CSV失败，尝试的编码有: {encodings_to_try}")
        print(f"最后的错误信息: {last_err}")
        return
    print(f"✅ 成功读取数据集，总行数：{len(df)}，总动作数(sample_id)：{df[SAMPLE_ID_COL].nunique()}")

    # 2. 数据预处理：检查时间戳列
    print("\n--- 1. 时间戳列基础检查 ---")
    # 检查列是否存在
    if TIMESTAMP_COL not in df.columns or SAMPLE_ID_COL not in df.columns:
        print(f"❌ 错误：找不到列！请检查配置区的列名是否和CSV一致")
        print(f"当前CSV的列名：{list(df.columns)}")
        return
    
    # 转换时间戳为数值型，无法转换的设为NaN
    df[TIMESTAMP_COL] = pd.to_numeric(df[TIMESTAMP_COL], errors="coerce")
    
    # 检查空值
    null_timestamp = df[df[TIMESTAMP_COL].isna()]
    if len(null_timestamp) > 0:
        print(f"❌ 发现空时间戳/非数值时间戳，共 {len(null_timestamp)} 行")
        excel_rows = list(null_timestamp.index + 2)
        print(f"对应Excel行号：{excel_rows}")  # 转换为Excel行号
        # 输出每一行的全部内容，带行号
        for idx, row in null_timestamp.iterrows():
            print(f"Excel行号: {idx+3}")
            print(row.to_string())
            print("-"*40)
    else:
        print("✅ 时间戳列无空值/非数值异常")


    # 3. 检查每个sample_id下每个frame_id是否有且仅有两行且hand_type为l和r
    print("\n--- 2. 检查每帧是否有左右手 ---")
    frameid_hand_abnormal_list = []
    sample_group = df.groupby(SAMPLE_ID_COL)

    for sample_id, group in sample_group:
        # 检查每个frame_id
        frameid_group = group.groupby("frame_id")
        for frame_id, frame_df in frameid_group:
            hands = frame_df["hand_type"].tolist() if "hand_type" in frame_df.columns else []
            if len(frame_df) != 2 or set(hands) != {"left", "right"}:
                # 记录异常
                for idx, row in frame_df.iterrows():
                    frameid_hand_abnormal_list.append({
                        "sample_id": sample_id,
                        "frame_id": frame_id,
                        "Excel行号": idx+2,
                        "hand_type": row["hand_type"] if "hand_type" in row else None,
                        "采集者": row["worker"] if "worker" in row else None,
                        "中文含义": row["label"] if "label" in row else None
                    })

    if len(frameid_hand_abnormal_list) == 0:
        print("🎉 检查完成！所有帧都恰好有左右手")
    else:
        print(f"❌ 检查完成！共发现 {len(frameid_hand_abnormal_list)} 处帧左右手异常（缺失/多余/hand_type错误）")
        frameid_hand_abnormal_df = pd.DataFrame(frameid_hand_abnormal_list)
        print(frameid_hand_abnormal_df.to_string(index=False))

    # 4. 时间戳递增性检查：针对同一只手（hand_type+l/r）在同一sample_id下的不同帧
    print("\n--- 3. 检查同一只手的时间戳递增性 ---")
    abnormal_list = []
    for sample_id, group in sample_group:
        if "hand_type" not in group.columns:
            continue
        for hand, hand_df in group.groupby("hand_type"):
            if hand not in ("left", "right"):
                continue
            hand_df_sorted = hand_df.sort_values("frame_id")
            timestamp_diff = hand_df_sorted[TIMESTAMP_COL].diff()
            abnormal_rows = hand_df_sorted[timestamp_diff < 0]
            if len(abnormal_rows) > 0:
                for idx, row in abnormal_rows.iterrows():
                    prev_idx = hand_df_sorted.index.get_loc(idx) - 1
                    if prev_idx >= 0:
                        prev_timestamp = hand_df_sorted.iloc[prev_idx][TIMESTAMP_COL]
                    else:
                        prev_timestamp = None
                    current_timestamp = row[TIMESTAMP_COL]
                    excel_row = idx + 2
                    abnormal_list.append({
                        "sample_id": sample_id,
                        "hand_type": hand,
                        "Excel行号": excel_row,
                        "当前时间戳": current_timestamp,
                        "上一行时间戳": prev_timestamp,
                        "时间戳差值": current_timestamp - prev_timestamp if prev_timestamp is not None else None,
                        "采集者": row["worker"] if "worker" in row else None,
                        "中文含义": row["label"] if "label" in row else None
                    })


    print("="*60)
    if len(abnormal_list) == 0:
        print("🎉 检查完成！未发现同手时间戳回退的异常")
    else:
        print(f"❌ 检查完成！共发现 {len(abnormal_list)} 处同手时间戳回退异常")
        abnormal_df = pd.DataFrame(abnormal_list)
        print(abnormal_df.to_string(index=False))
    print("="*60)

if __name__ == "__main__":
    check_timestamp_abnormal()