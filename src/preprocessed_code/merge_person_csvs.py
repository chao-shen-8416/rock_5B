import pandas as pd
import os

def renumber_samples_only(csv_path, output_path=None):
    """
    仅对样本ID进行重编号：gt_691→gt_690, gt_692→gt_691...
    参数:
        csv_path: 已删除gt_690后的CSV文件路径
        output_path: 输出文件路径（默认在原文件名后加 _renumbered）
    """
    print("="*80)
    print(" 样本ID重编号工具（仅重编号，不删除数据）")
    print("="*80)
    
    # 默认输出路径
    if output_path is None:
        file_dir, file_name = os.path.split(csv_path)
        name, ext = os.path.splitext(file_name)
        output_path = os.path.join(file_dir, f"{name}_renumbered{ext}")
    
    # 1. 读取数据
    print(f"\n📂 正在读取数据: {csv_path}")
    try:
        try:
            df = pd.read_csv(csv_path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding='gbk')
    except Exception as e:
        print(f"❌ 读取失败: {str(e)}")
        return
    
    print(f"✅ 数据总行数: {len(df)}")
    
    # 2. 识别样本ID列
    gt_col = None
    for col in df.columns:
        col_lower = str(col).strip().lower()
        if col_lower.startswith('gt') or col_lower == 'sample_id':
            gt_col = col
            print(f"✓ 识别到样本ID列: {gt_col}")
            break
    
    if gt_col is None:
        print("❌ 未找到样本ID列（需要gt_开头或sample_id）")
        return
    
    # 3. 检查当前最大样本ID
    max_gt = df[gt_col].max()
    print(f"✓ 当前最大样本ID: {max_gt}")
    
    # 4. 重编号函数
    def renumber_id(sample_id):
        if not isinstance(sample_id, str):
            return sample_id
        if not sample_id.startswith('gt_'):
            return sample_id
        
        try:
            num = int(sample_id.split('_')[1])
            if num > 690:
                return f"gt_{num - 1}"
            else:
                return sample_id
        except (IndexError, ValueError):
            return sample_id
    
    # 5. 执行重编号
    print(f"\n🔄 正在重编号样本ID（gt_691→gt_690, gt_692→gt_691...）")
    df[gt_col] = df[gt_col].apply(renumber_id)
    
    # 6. 统计结果
    # 计算修改了多少个样本
    original_gt_set = set(df[gt_col].unique())
    # 这里简单统计：只要是gt_690及以上的都算修改过
    modified_samples = df[df[gt_col].apply(lambda x: isinstance(x, str) and x.startswith('gt_') and int(x.split('_')[1]) >= 690)][gt_col].nunique()
    
    print(f"✅ 重编号完成！")
    print(f"   • 涉及修改的样本数: {modified_samples} 个")
    print(f"   • 新的最大样本ID: {df[gt_col].max()}")
    print(f"   • gt_690 是否存在: {'✅ 是' if 'gt_690' in df[gt_col].values else '❌ 否'}")
    
    # 7. 保存结果
    print(f"\n💾 正在保存重编号后的数据: {output_path}")
    try:
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"✅ 保存成功！")
    except Exception as e:
        print(f"❌ UTF-8保存失败: {str(e)}")
        try:
            df.to_csv(output_path, index=False, encoding='gbk')
            print(f"✅ 已用GBK编码保存")
        except Exception as e2:
            print(f"❌ 保存失败: {str(e2)}")
    
    print("\n" + "="*80)
    print("🎉 重编号完成！")
    print("="*80)
    print(f"输入文件: {csv_path}")
    print(f"输出文件: {output_path}")
    print("="*80)

if __name__ == "__main__":
    # 修改这里为你已删除gt_690后的CSV路径
    RAW_CSV_PATH = r"D:\project\data\raw\data_raw.csv"
    
    # 运行重编号
    renumber_samples_only(RAW_CSV_PATH)