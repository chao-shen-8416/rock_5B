"""
数据采集行数分析脚本（最终完美版）
功能：分析6位采集者每个独立样本的数据行数
适配采集者标识：zhouyuhang、liyi、lvwenjie、ranjingxu、yangfucheng、zbn
修复：merge列名顺序错误
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')

def setup_chinese_font():
	"""设置中文字体支持"""
	try:
		plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Zen Hei']
		plt.rcParams['axes.unicode_minus'] = False
	except Exception:
		print("警告：未找到中文字体，可能导致中文显示异常")

def load_single_file(file_path):
	"""加载单个CSV/Excel文件并清理列名"""
	print(f"正在读取: {os.path.basename(file_path)}")
	try:
		if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
			df = pd.read_excel(file_path, header=0)
		else:
			try:
				df = pd.read_csv(file_path, header=0, encoding='utf-8', sep=',')
			except Exception:
				df = pd.read_csv(file_path, header=0, encoding='gbk', sep=',')
		
		# 统一清理列名
		df.columns = [str(col).strip() if pd.notna(col) else f"col_{i}" for i, col in enumerate(df.columns)]
		cols = []
		col_count = {}
		for col in df.columns:
			if col in col_count:
				col_count[col] += 1
				cols.append(f"{col}_{col_count[col]}")
			else:
				col_count[col] = 1
				cols.append(col)
		df.columns = cols
		return df
	except Exception as e:
		print(f"❌ 读取失败 {os.path.basename(file_path)}: {str(e)}")
		return None

def batch_load_all_files(data_dir):
	"""批量加载指定目录下所有CSV/Excel文件，排除已合并的data_raw.csv"""
	print(f"\n📂 开始批量加载 {data_dir} 目录下的所有数据文件...")
	all_dfs = []
	supported_formats = ('.csv', '.xlsx', '.xls')
	
	for filename in os.listdir(data_dir):
		# 排除已合并的data_raw.csv，避免重复统计
		if filename.lower() == 'data_raw.csv':
			continue
		file_path = os.path.join(data_dir, filename)
		if os.path.isfile(file_path) and filename.lower().endswith(supported_formats):
			df = load_single_file(file_path)
			if df is not None and len(df) > 0:
				all_dfs.append(df)
	
	if not all_dfs:
		print(f"⚠️ 未找到其他原始文件，将使用现有的data_raw.csv")
		df = load_single_file(os.path.join(data_dir, 'data_raw.csv'))
		if df is not None:
			all_dfs.append(df)
	
	if not all_dfs:
		raise ValueError(f"在 {data_dir} 目录下未找到任何有效的CSV/Excel文件")
	
	# 合并所有数据
	merged_df = pd.concat(all_dfs, ignore_index=True)
	print(f"\n✅ 批量加载完成！共合并 {len(all_dfs)} 个文件，总行数: {len(merged_df)}")
	return merged_df

def identify_key_columns(df):
	print("\n正在识别关键列...")
	print(f"📋 数据文件所有列名：{list(df.columns)}")
	key_columns = {}
	
	# 采集者列（支持多种表头）
	for col in df.columns:
		col_lower = col.strip().lower()
		if col_lower in ['worker', '采集者', 'recorder', 'collector', 'user']:
			key_columns['采集者'] = col
			print(f"✓ 采集者列: {col}")
			break
	
	# 样本ID列（GT列）：优先匹配以gt开头的列，然后是sample_id
	gt_col = None
	for col in df.columns:
		col_lower = col.strip().lower()
		if col_lower.startswith('gt'):
			gt_col = col
			print(f"✓ 样本ID(GT)列: {col} (gt_开头)")
			break
	
	if gt_col is None:
		for col in df.columns:
			col_lower = col.strip().lower()
			if col_lower == 'sample_id':
				gt_col = col
				print(f"✓ 样本ID(GT)列: {col} (sample_id)")
				break
	
	if gt_col is not None:
		key_columns['样本ID(GT)'] = gt_col
	else:
		print(f"✗ 未找到样本ID(GT)列（需要gt_开头或sample_id）")
		raise ValueError("数据文件缺少样本ID列，请确保有gt_开头的列或sample_id列")
	
	# 类别标签列
	for col in df.columns:
		col_lower = col.strip().lower()
		if col_lower in ['label', 'class', '类别', '动作名称']:
			key_columns['类别标签'] = col
			print(f"✓ 类别标签列: {col}")
			break
	
	required_cols = ['采集者', '样本ID(GT)']
	missing_cols = [col for col in required_cols if col not in key_columns]
	if missing_cols:
		print(f"✗ 缺少关键列: {', '.join(missing_cols)}")
		raise ValueError(f"数据文件缺少必要的关键列: {', '.join(missing_cols)}")
	return key_columns

def analyze_collector_gt_data(df, key_columns):
	print("\n正在进行数据分析...")
	collector_col = key_columns['采集者']
	gt_col = key_columns['样本ID(GT)']
	label_col = key_columns.get('类别标签')
	
	# 6位采集者完整映射
	name_to_initial = {
		# 全拼格式
		'liyi': 'ly',
		'lvwenjie': 'lwj',
		'ranjingxu': 'rxj',
		'yangfucheng': 'yfc',
		'zbn': 'zbn',
		'zhouyuhang': 'zyh',
		# 首字母格式
		'ly': 'ly',
		'lwj': 'lwj',
		'rxj': 'rxj',
		'yfc': 'yfc',
		'zyh': 'zyh',
		# 中文姓名格式
		'李艺': 'ly',
		'吕文杰': 'lwj',
		'冉景旭': 'rxj',
		'杨富程': 'yfc',
		'张倍宁': 'zbn',
		'周宇航': 'zyh'
	}
	target_collectors = ['ly', 'lwj', 'rxj', 'yfc', 'zbn', 'zyh']
	
	# 自动转换采集者名称
	df['采集者_标准化'] = df[collector_col].astype(str).str.strip().map(name_to_initial)
	valid_data = df[(df['采集者_标准化'].isin(target_collectors)) & (df[gt_col].notna())].copy()
	
	if len(valid_data) == 0:
		raise ValueError("未找到目标采集者的有效数据，请检查采集者列是否为以下格式之一：\n"
		                 "全拼：liyi、lvwenjie、ranjingxu、yangfucheng、zbn、zhouyuhang\n"
		                 "首字母：ly、lwj、rxj、yfc、zbn、zyh\n"
		                 "中文：李艺、吕文杰、冉景旭、杨富程、张倍宁、周宇航")
	
	print(f"✅ 有效分析数据: {len(valid_data)} 行")
	print(f"✅ 自动过滤了 {len(df) - len(valid_data)} 行无效/未知采集者数据")
	
	# ====================== 修复：先merge，再重命名列 ======================
	# 按采集者+样本ID统计行数（先不重命名）
	gt_collector_stats = valid_data.groupby(['采集者_标准化', gt_col]).size().reset_index(name='行数')
	
	# 关联类别标签（使用原始列名merge）
	if label_col is not None:
		label_map = valid_data.groupby(gt_col)[label_col].first().reset_index()
		gt_collector_stats = gt_collector_stats.merge(label_map, on=gt_col, how='left')
	
	# 最后再统一重命名列
	gt_collector_stats.columns = ['采集者', '样本ID(GT)', '行数'] + ([label_col] if label_col is not None else [])
	# ======================================================================
	
	gt_collector_stats = gt_collector_stats.sort_values(['采集者', '行数'], ascending=[True, False])
	
	# 全局样本统计
	all_gt_counts = valid_data.groupby(gt_col).size()
	global_min_gt = all_gt_counts.idxmin()
	global_max_gt = all_gt_counts.idxmax()
	global_min_val = all_gt_counts.min()
	global_max_val = all_gt_counts.max()
	
	# 各采集者详细统计
	collector_summary = []
	for collector in target_collectors:
		collector_data = valid_data[valid_data['采集者_标准化'] == collector]
		if len(collector_data) > 0:
			collector_gt_counts = collector_data.groupby(gt_col).size()
			sorted_counts = collector_gt_counts.sort_values()
			
			min_val = sorted_counts.iloc[0]
			min_gt = sorted_counts.index[0]
			second_min_val = sorted_counts.iloc[1] if len(sorted_counts) > 1 else None
			second_min_gt = sorted_counts.index[1] if len(sorted_counts) > 1 else None
			
			max_val = sorted_counts.iloc[-1]
			max_gt = sorted_counts.index[-1]
			second_max_val = sorted_counts.iloc[-2] if len(sorted_counts) > 1 else None
			second_max_gt = sorted_counts.index[-2] if len(sorted_counts) > 1 else None
			
			summary = {
				'采集者': collector.upper(),
				'姓名': {
					'ly': '李艺', 'lwj': '吕文杰', 'rxj': '冉景旭',
					'yfc': '杨富程', 'zbn': '张倍宁', 'zyh': '周宇航'
				}[collector],
				'原始标识': {
					'ly': 'liyi', 'lwj': 'lvwenjie', 'rxj': 'ranjingxu',
					'yfc': 'yangfucheng', 'zbn': 'zbn', 'zyh': 'zhouyuhang'
				}[collector],
				'数据总行数': len(collector_data),
				'样本总数': len(collector_gt_counts),
				'最小行数': min_val,
				'最小行数样本': min_gt,
				'第二小行数': second_min_val,
				'第二小行数样本': second_min_gt,
				'最大行数': max_val,
				'最大行数样本': max_gt,
				'第二大行数': second_max_val,
				'第二大行数样本': second_max_gt,
				'平均行数': round(collector_gt_counts.mean(), 2),
				'中位数行数': round(collector_gt_counts.median(), 2),
			}
			collector_summary.append(summary)

	# 全局第二小/第二大统计
	sorted_all_counts = all_gt_counts.sort_values()
	global_second_min_val = sorted_all_counts.iloc[1] if len(sorted_all_counts) > 1 else None
	global_second_min_gt = sorted_all_counts.index[1] if len(sorted_all_counts) > 1 else None
	global_second_max_val = sorted_all_counts.iloc[-2] if len(sorted_all_counts) > 1 else None
	global_second_max_gt = sorted_all_counts.index[-2] if len(sorted_all_counts) > 1 else None

	# 类别统计
	category_stats = None
	if label_col is not None:
		category_stats = valid_data.groupby(label_col).agg(
			样本数=(gt_col, 'nunique'),
			总行数=(gt_col, 'count')
		).reset_index()
		category_stats.columns = ['类别标签', '样本数', '总行数']
		category_stats['平均每样本行数'] = round(category_stats['总行数'] / category_stats['样本数'], 2)
		category_stats = category_stats.sort_values('总行数', ascending=False)

	overall_stats = {
		'数据总行数': len(df),
		'有效分析行数': len(valid_data),
		'样本总数': len(all_gt_counts),
		'类别总数': len(category_stats) if category_stats is not None else 0,
		'所有样本最小行数': global_min_val,
		'所有样本最小行数ID': global_min_gt,
		'所有样本第二小行数': global_second_min_val,
		'所有样本第二小行数ID': global_second_min_gt,
		'所有样本最大行数': global_max_val,
		'所有样本最大行数ID': global_max_gt,
		'所有样本第二大行数': global_second_max_val,
		'所有样本第二大行数ID': global_second_max_gt,
		'所有样本平均行数': round(all_gt_counts.mean(), 2),
		'所有样本中位数行数': round(all_gt_counts.median(), 2)
	}
	print("✅ 数据分析完成")
	return {
		'gt_collector_stats': gt_collector_stats,
		'collector_summary': collector_summary,
		'all_gt_counts': all_gt_counts,
		'category_stats': category_stats,
		'overall_stats': overall_stats,
		'key_columns': key_columns
	}

def generate_visualizations(results, output_dir):
	print("\n正在生成可视化图表...")
	setup_chinese_font()
	collector_summary = results['collector_summary']
	all_gt_counts = results['all_gt_counts']
	gt_collector_stats = results['gt_collector_stats']
	category_stats = results['category_stats']
	
	# 6位采集者专属配色
	colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
	
	fig = plt.figure(figsize=(22, 16))
	fig.suptitle('手语数据采集行数分析报告（6位采集者）', fontsize=18, fontweight='bold')
	
	# 图1：各采集者数据总行数
	ax1 = fig.add_subplot(2, 2, 1)
	collectors = [f"{item['采集者']}\n({item['姓名']})" for item in collector_summary]
	totals = [item['数据总行数'] for item in collector_summary]
	bars1 = ax1.bar(collectors, totals, color=colors)
	ax1.set_title('各采集者数据总行数', fontsize=14, fontweight='bold')
	ax1.set_ylabel('数据行数')
	ax1.set_xlabel('采集者（首字母+姓名）')
	for bar, total in zip(bars1, totals):
		height = bar.get_height()
		ax1.text(bar.get_x() + bar.get_width()/2., height + 50, f'{total:,}', ha='center', va='bottom', fontweight='bold')
	
	# 图2：各采集者样本总数
	ax2 = fig.add_subplot(2, 2, 2)
	sample_counts = [item['样本总数'] for item in collector_summary]
	bars2 = ax2.bar(collectors, sample_counts, color=colors)
	ax2.set_title('各采集者样本总数', fontsize=14, fontweight='bold')
	ax2.set_ylabel('样本数量')
	ax2.set_xlabel('采集者（首字母+姓名）')
	for bar, count in zip(bars2, sample_counts):
		height = bar.get_height()
		ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5, f'{count}', ha='center', va='bottom', fontweight='bold')
	
	# 图3：所有样本行数分布直方图
	ax3 = fig.add_subplot(2, 2, 3)
	ax3.hist(all_gt_counts.values, bins=30, color='#9b59b6', alpha=0.7, edgecolor='black')
	ax3.set_title('所有样本行数分布', fontsize=14, fontweight='bold')
	ax3.set_xlabel('单样本数据行数')
	ax3.set_ylabel('样本数量')
	mean_val = all_gt_counts.mean()
	median_val = all_gt_counts.median()
	ax3.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'平均值: {mean_val:.1f}')
	ax3.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'中位数: {median_val:.1f}')
	ax3.legend()
	ax3.grid(True, alpha=0.3)
	
	# 图4：各采集者样本行数分布箱线图
	ax4 = fig.add_subplot(2, 2, 4)
	box_data = []
	box_labels = []
	for item in collector_summary:
		collector = item['采集者'].lower()
		collector_gt_data = gt_collector_stats[gt_collector_stats['采集者'] == collector]['行数']
		box_data.append(collector_gt_data.values)
		box_labels.append(f"{item['采集者']}\n({item['姓名']})")
	
	box_plot = ax4.boxplot(box_data, labels=box_labels, patch_artist=True)
	for patch, color in zip(box_plot['boxes'], colors):
		patch.set_facecolor(color)
		patch.set_alpha(0.7)
	ax4.set_title('各采集者样本行数分布箱线图', fontsize=14, fontweight='bold')
	ax4.set_ylabel('单样本数据行数')
	ax4.set_xlabel('采集者（首字母+姓名）')
	ax4.grid(True, alpha=0.3)
	
	plt.tight_layout(rect=[0, 0, 1, 0.96])
	chart_path = os.path.join(output_dir, 'gt_collector_analysis_charts.png')
	plt.savefig(chart_path, dpi=300, bbox_inches='tight')
	plt.close()
	print(f"✅ 图表已保存: {chart_path}")

def save_analysis_results(results, output_dir):
	print("\n正在保存分析结果...")
	os.makedirs(output_dir, exist_ok=True)
	excel_path = os.path.join(output_dir, 'gt_collector_analysis_results.xlsx')
	
	with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
		results['gt_collector_stats'].to_excel(writer, sheet_name='各采集者各样本统计', index=False)
		pd.DataFrame(results['collector_summary']).to_excel(writer, sheet_name='采集者汇总统计', index=False)
		
		all_gt_df = pd.DataFrame({
			'样本ID(GT)': results['all_gt_counts'].index,
			'行数': results['all_gt_counts'].values
		}).sort_values('行数', ascending=False)
		all_gt_df.to_excel(writer, sheet_name='所有样本行数统计', index=False)
		
		if results['category_stats'] is not None:
			results['category_stats'].to_excel(writer, sheet_name='类别统计', index=False)
		
		overall_stats_df = pd.DataFrame({
			'统计项目': list(results['overall_stats'].keys()),
			'数值': list(results['overall_stats'].values())
		})
		overall_stats_df.to_excel(writer, sheet_name='总体统计', index=False)
	
	print(f"✅ Excel详细报告已保存: {excel_path}")
	
	txt_path = os.path.join(output_dir, 'gt_analysis_summary.txt')
	with open(txt_path, 'w', encoding='utf-8') as f:
		f.write("="*70 + "\n")
		f.write(" 手语数据采集行数分析报告\n")
		f.write("="*70 + "\n\n")
		f.write(f"分析时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
		f.write(f"数据源: 自动合并data/raw目录下所有原始文件\n")
		f.write(f"适配采集者: liyi、lvwenjie、ranjingxu、yangfucheng、zbn、zhouyuhang\n\n")
		
		f.write("一、总体统计结果\n")
		f.write("-"*40 + "\n")
		for key, value in results['overall_stats'].items():
			f.write(f"{key}: {value}\n")
		
		f.write("\n二、各采集者详细统计\n")
		f.write("-"*40 + "\n")
		for item in results['collector_summary']:
			f.write(f"\n{item['采集者']} ({item['姓名']} - {item['原始标识']}):")
			f.write(f" • 数据总行数: {item['数据总行数']:,} 行\n")
			f.write(f" • 样本总数: {item['样本总数']} 个\n")
			f.write(f" • 最小行数: {item['最小行数']} 行 (样本: {item['最小行数样本']})\n")
			f.write(f" • 最大行数: {item['最大行数']} 行 (样本: {item['最大行数样本']})\n")
			f.write(f" • 单样本平均行数: {item['平均行数']} 行\n")
			f.write(f" • 中位数行数: {item['中位数行数']} 行\n")
		
		if results['category_stats'] is not None:
			f.write("\n三、类别统计\n")
			f.write("-"*40 + "\n")
			for _, row in results['category_stats'].iterrows():
				f.write(f"• {row['类别标签']}: {row['样本数']}个样本，共{row['总行数']}行，平均{row['平均每样本行数']}行/样本\n")
		
		f.write("\n" + "="*70)
	
	print(f"✅ 文本摘要已保存: {txt_path}")
	return {
		'excel_report': excel_path,
		'txt_summary': txt_path,
		'charts': 'gt_collector_analysis_charts.png'
	}

def print_analysis_summary(results):
	print("\n" + "="*90)
	print(" 数据分析结果摘要")
	print("="*90)
	overall = results['overall_stats']
	
	print("\n📊 总体统计:")
	print(f" • 分析数据总量: {overall['有效分析行数']:,} 行")
	print(f" • 样本总数: {overall['样本总数']} 个")
	print(f" • 类别总数: {overall['类别总数']} 个")
	print(f" • 最小行数: {overall['所有样本最小行数']} 行 → 样本ID = {overall['所有样本最小行数ID']}")
	print(f" • 最大行数: {overall['所有样本最大行数']} 行 → 样本ID = {overall['所有样本最大行数ID']}")
	print(f" • 所有样本平均行数: {overall['所有样本平均行数']:.2f} 行")
	print(f" • 所有样本中位数行数: {overall['所有样本中位数行数']:.2f} 行")
	
	print("\n👥 各采集者表现:")
	for item in results['collector_summary']:
		print(f"\n {item['采集者']} ({item['姓名']} - {item['原始标识']}):")
		print(f" • 数据量: {item['数据总行数']:,} 行")
		print(f" • 样本数: {item['样本总数']} 个")
		print(f" • 最小行数: {item['最小行数']} 行 → 样本ID = {item['最小行数样本']}")
		print(f" • 最大行数: {item['最大行数']} 行 → 样本ID = {item['最大行数样本']}")
		print(f" • 平均行数: {item['平均行数']:.2f} 行")
	
	if results['category_stats'] is not None:
		print("\n🏷️  类别统计:")
		for _, row in results['category_stats'].iterrows():
			print(f" • {row['类别标签']}: {row['样本数']}个样本，平均{row['平均每样本行数']}行/样本")
	
	print("\n" + "="*90)

def main():
	# 数据文件目录（所有原始CSV/Excel都放在这里）
	DATA_RAW_DIR = r"D:\project\data\raw"
	output_dir = r"D:\project\logs\csv_num"
	os.makedirs(output_dir, exist_ok=True)
	
	print("="*90)
	print(" 手语数据采集行数分析工具（最终完美版）")
	print("="*90)
	print("适配采集者标识：liyi、lvwenjie、ranjingxu、yangfucheng、zbn、zhouyuhang")
	print("修复：merge列名顺序错误")
	print("="*90)
	
	try:
		# 自动批量合并所有原始文件（排除data_raw.csv避免重复）
		df = batch_load_all_files(DATA_RAW_DIR)
		key_columns = identify_key_columns(df)
		results = analyze_collector_gt_data(df, key_columns)
		results['file_path'] = DATA_RAW_DIR
		generate_visualizations(results, output_dir)
		saved_files = save_analysis_results(results, output_dir)
		print_analysis_summary(results)
		
		print(f"\n🎉 分析完成！所有结果文件已保存至:")
		print(f" • Excel详细报告: {saved_files['excel_report']}")
		print(f" • 文本摘要: {saved_files['txt_summary']}")
		print(f" • 可视化图表: {os.path.join(output_dir, saved_files['charts'])}")
		
	except Exception as e:
		print(f"\n❌ 分析过程出错: {str(e)}")
		import traceback
		traceback.print_exc()

if __name__ == "__main__":
	main()