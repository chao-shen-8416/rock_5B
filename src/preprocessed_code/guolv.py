# import pandas as pd

# # 读取原始数据
# df = pd.read_csv("data/raw/李艺.csv", encoding="gbk")

# # 统计每个人录制的手语词汇集合
# person_words = df.groupby("worker")["label"].apply(set)
# # 找出所有人都录制过的手语词汇（取交集）
# common_words = set.intersection(*person_words)
# print("所有人都录制过的手语词汇：", common_words)

# # 只保留这些词汇的数据
# df_filtered = df[df["label"].isin(common_words)]
# print("筛选后剩余数据行数：", len(df_filtered))

# # 保存为新CSV
# df_filtered.to_csv("data/raw/data_raw_common.csv", index=False)
# print("已保存为 data/raw/data_raw_common.csv")


import pandas as pd
import chardet

# ===================== 配置 =====================
STANDARD_FILE = "data/raw/李艺.csv"       # 标准文件（只读）
TARGET_FILE = "data/raw/张倍宁.csv"      # 要清理的文件
OUTPUT_FILE = "data/raw/张倍宁_清理完成.csv"
# =================================================

# 自动检测文件编码
def get_encoding(file):
    with open(file, 'rb') as f:
        return chardet.detect(f.read())['encoding']

# 1. 读取标准词汇（李艺，只读取，绝不修改）
enc1 = get_encoding(STANDARD_FILE)
df_standard = pd.read_csv(STANDARD_FILE, encoding=enc1)
valid_words = set(df_standard["label"].unique())

# 2. 读取需要清理的数据（张倍宁）
enc2 = get_encoding(TARGET_FILE)
df_target = pd.read_csv(TARGET_FILE, encoding=enc2)

# 3. 过滤：只保留李艺有的词汇（删除失效词）
df_clean = df_target[df_target["label"].isin(valid_words)]

# 4. 只输出新文件，原始文件完全不动
df_clean.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

# ================= 输出结果 =================
print("✅ 任务完成！")
print(f"📊 李艺有效词汇数量：{len(valid_words)}")
print(f"📊 张倍宁原始行数：{len(df_target)}")
print(f"📊 清理后有效行数：{len(df_clean)}")
print(f"📂 新文件已保存：{OUTPUT_FILE}")
print("\n⚠️  重要提醒：")
print("   李艺.csv 和 张倍宁.csv 均未被修改！")
