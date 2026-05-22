import pandas as pd
import numpy as np

CSV_PATH = "data/raw/data_raw.csv"

def read_csv_with_fallback(csv_path):
    encodings_to_try = ["utf-8", "utf-8-sig", "gbk", "gb2312", "cp936", "latin1"]

    last_error = None
    for enc in encodings_to_try:
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            print(f"✅ CSV读取成功：{csv_path}，encoding={enc}")
            return df
        except UnicodeDecodeError as e:
            last_error = e
            continue

    # 最后兜底：用替换字符读入，保证脚本能跑起来（可能会导致少量字符变成�）
    try:
        df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace")
        print(f"⚠️ CSV读取使用兜底方案：{csv_path}，encoding=utf-8，encoding_errors=replace")
        return df
    except TypeError:
        # 部分旧版 pandas 不支持 encoding_errors
        raise last_error


df = read_csv_with_fallback(CSV_PATH)

FEATURE_COLS = [
    "f_0_s1_acc_x", "f_0_s1_acc_y", "f_0_s1_acc_z", "f_0_s1_gyro_x", "f_0_s1_gyro_y", "f_0_s1_gyro_z",
    "f_0_s2_acc_x", "f_0_s2_acc_y", "f_0_s2_acc_z", "f_0_s2_gyro_x", "f_0_s2_gyro_y", "f_0_s2_gyro_z",
    "f_1_s1_acc_x", "f_1_s1_acc_y", "f_1_s1_acc_z", "f_1_s1_gyro_x", "f_1_s1_gyro_y", "f_1_s1_gyro_z",
    "f_1_s2_acc_x", "f_1_s2_acc_y", "f_1_s2_acc_z", "f_1_s2_gyro_x", "f_1_s2_gyro_y", "f_1_s2_gyro_z",
    "f_2_s1_acc_x", "f_2_s1_acc_y", "f_2_s1_acc_z", "f_2_s1_gyro_x", "f_2_s1_gyro_y", "f_2_s1_gyro_z",
    "f_2_s2_acc_x", "f_2_s2_acc_y", "f_2_s2_acc_z", "f_2_s2_gyro_x", "f_2_s2_gyro_y", "f_2_s2_gyro_z",
    "f_3_s1_acc_x", "f_3_s1_acc_y", "f_3_s1_acc_z", "f_3_s1_gyro_x", "f_3_s1_gyro_y", "f_3_s1_gyro_z",
    "f_3_s2_acc_x", "f_3_s2_acc_y", "f_3_s2_acc_z", "f_3_s2_gyro_x", "f_3_s2_gyro_y", "f_3_s2_gyro_z",
    "f_4_s1_acc_x", "f_4_s1_acc_y", "f_4_s1_acc_z", "f_4_s1_gyro_x", "f_4_s1_gyro_y", "f_4_s1_gyro_z",
    "f_4_s2_acc_x", "f_4_s2_acc_y", "f_4_s2_acc_z", "f_4_s2_gyro_x", "f_4_s2_gyro_y", "f_4_s2_gyro_z",
    "dorsal_acc_x", "dorsal_acc_y", "dorsal_acc_z",
    "dorsal_gyro_x", "dorsal_gyro_y", "dorsal_gyro_z",
    "dorsal_mag_x", "dorsal_mag_y", "dorsal_mag_z"
]

print("=== 检查特征列数据类型 ===")
print(df[FEATURE_COLS].dtypes)

print("\n=== 检查每一列中的异常内容（空字符串、特殊字符、NaN、被引号包裹的文本等） ===")
for col in FEATURE_COLS:
    # 1. 检查空字符串
    mask_empty = df[col].astype(str).str.strip() == ''
    if mask_empty.any():
        idx_list = sorted(df.index[mask_empty].tolist())
        print(f"[空字符串] 行: {idx_list} 列: {col} 内容: {df.loc[mask_empty, col].unique()}")
    # 2. 检查被引号包裹的文本
    mask_quote = df[col].astype(str).str.match(r'^\".*\"$')
    if mask_quote.any():
        idx_list = sorted(df.index[mask_quote].tolist())
        print(f"[被引号包裹] 行: {idx_list} 列: {col} 内容: {df.loc[mask_quote, col].unique()}")
    # 3. 检查无法转为数值的内容（特殊字符、字母等）
    mask_nonnum = pd.to_numeric(df[col], errors='coerce').isna() & (~mask_empty)
    if mask_nonnum.any():
        idx_list = sorted(df.index[mask_nonnum].tolist())
        print(f"[非数值/特殊字符/NaN] 行: {idx_list} 列: {col} 内容: {df.loc[mask_nonnum, col].unique()}")

print("\n=== 检查完成 ===")