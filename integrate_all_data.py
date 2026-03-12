

import pandas as pd
import numpy as np
import re
import os
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("ACP-Boost 服务器端数据整合系统")
print("=" * 80)

# ============================================================================
# 配置：文件路径
# ============================================================================
print("\n[配置] 设置文件路径...")

# CancerPPD数据路径
CANCERPPD_DIR = "/data/s01019/peptide1/peptide-cancerppd"


DCTPEP_DIR = "/data/s01019/peptide1/peptide-DCTpep"
DCTPEP_MERGED = os.path.join(DCTPEP_DIR, "merged_DCTPep.csv")
DCTPEP_ACTIVITY = os.path.join(DCTPEP_DIR, "peptideactivity.xlsx")

# 输出路径
OUTPUT_DIR = "/data/s01019/peptide1/integrated_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"✓ CancerPPD路径: {CANCERPPD_DIR}")
print(f"✓ DCTPep路径: {DCTPEP_DIR}")
print(f"✓ 输出路径: {OUTPUT_DIR}")

# ============================================================================
# 组织关键词映射
# ============================================================================
TISSUE_KEYWORDS = {
    'Blood': [
        'leukemia', 'lymphoma', 'myeloma', 'blood', 
        'jurkat', 'k-562', 'k562', 'hl-60', 'hl60', 'u-937', 'u937',
        'molt-4', 'molt4', 'ccrf-cem', 'raji', 'ramos', 'rpmi',
        'thp-1', 'nb4', 'kasumi', 'meg-01', 'sr'
    ],
    'Brain': [
        'glioma', 'glioblastoma', 'brain', 'neuroblastoma', 'astrocytoma',
        'u87', 'u251', 't98g', 'a172', 'sh-sy5y', 'shsy5y',
        'imr-32', 'imr32', 'u373', 'ln229', 'sf268', 'snb', 'tumor cell (nci)'
    ],
    'Breast': [
        'breast', 'mammary',
        'mcf-7', 'mcf7', 'mda-mb', 'mdamb', 't47d', 't-47d',
        'bt-474', 'bt474', 'sk-br-3', 'skbr3', 'hs578t', 'zr-75',
        'zr75', 'mda-231', 'mda231', 'bcap', 'mda-435'
    ],
    'Cervix': [
        'cervix', 'cervical', 'endocervical',
        'hela', 'siha', 'c33a', 'caski', 'me-180', 'papillomavirus'
    ],
    'Colon': [
        'colon', 'colorectal', 'rectum', 'rectal',
        'hct116', 'hct-116', 'ht-29', 'ht29', 'sw480', 'sw-480',
        'caco-2', 'caco2', 'lovo', 'sw620', 'sw-620', 'dld', 'ls174t'
    ],
    'Liver': [
        'liver', 'hepato', 'hepatic',
        'hepg2', 'hep g2', 'huh7', 'huh-7', 'hep3b', 'hep 3b',
        'sk-hep', 'skhep', 'plc', 'qgy', 'smmc'
    ],
    'Lung': [
        'lung', 'bronch', 'pulmonary',
        'a549', 'h1299', 'h-1299', 'h460', 'h-460', 'nci-h',
        'h23', 'h-23', 'h1975', 'h-1975', 'pc-9', 'pc9', 'h358', 'h146', 'h69'
    ],
    'Prostate': [
        'prostate',
        'pc-3', 'pc3', 'du145', 'du-145', 'lncap', 'ln-cap',
        '22rv1', '22-rv1', 'vcap', 'v-cap'
    ],
    'Skin': [
        'melanoma', 'skin', 'cutaneous',
        'a375', 'a-375', 'sk-mel', 'skmel', 'mewo', 'me-wo',
        'malme', 'm14', 'g361', 'wm', 'b16'
    ]
}

# ============================================================================
# 工具函数
# ============================================================================

def standardize_sequence(seq):
    """标准化序列：大写，去除空格和特殊字符"""
    if pd.isna(seq):
        return None
    seq = str(seq).upper().strip()
    # 只保留标准氨基酸
    seq = re.sub(r'[^ACDEFGHIKLMNPQRSTVWY]', '', seq)
    return seq if seq else None

def extract_tissue(cell_line, disease, cancer_type=''):
    """根据细胞系、疾病描述和癌症类型提取组织"""
    combined_text = f"{str(cell_line)} {str(disease)} {str(cancer_type)}".lower()
    
    for tissue, keywords in TISSUE_KEYWORDS.items():
        if any(keyword in combined_text for keyword in keywords):
            return tissue
    return None

def standardize_activity(activity_str):
    """从活性字符串中提取IC50值（µM）"""
    if pd.isna(activity_str):
        return None
    
    activity_str = str(activity_str).lower()
    
    # 提取IC50值
    patterns = [
        r'ic50[=\s]+([0-9.]+)\s*µm',
        r'ic50[=\s]+([0-9.]+)\s*μm',
        r'ic50[=\s]+([0-9.]+)\s*um',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, activity_str)
        if match:
            try:
                return float(match.group(1))
            except:
                continue
    
    return None

# ============================================================================
# 第1步：加载CancerPPD数据
# ============================================================================
print("\n" + "=" * 80)
print("[步骤 1/6] 加载CancerPPD2.0数据")
print("=" * 80)

tissues = ['Blood', 'Brain', 'Breast', 'Cervix', 'colon', 'Liver', 'Lung', 'Prostate', 'Skin']
cancerppd_dataframes = []

for tissue in tissues:
    # 实际文件名格式为: Blood-ppd.csv, Brain-ppd.csv 等
    # colon 的文件名是 colon-ppd.csv (小写)
    file_name = tissue + '-ppd.csv' if tissue != 'colon' else 'colon-ppd.csv'
    file_path = os.path.join(CANCERPPD_DIR, file_name)
    
    if not os.path.exists(file_path):
        print(f"  ⚠️  警告: {file_name} 不存在，跳过")
        continue
    
    try:
        df = pd.read_csv(file_path)
        
        # 标准化组织名称（colon -> Colon）
        tissue_name = tissue.capitalize() if tissue != 'colon' else 'Colon'
        
        # 标准化列名（处理可能的列名差异）
        df = df.rename(columns={
            'Cell Line': 'Cell_Line',
            'Cancer Type': 'Cancer_Type',
            'PMID': 'PMID',
            'YEAR': 'Year',
            'Tissue Affected': 'Tissue_Original'
        })
        
        # 添加组织标签和来源
        df['Tissue'] = tissue_name
        df['Source'] = 'CancerPPD'
        
        cancerppd_dataframes.append(df)
        print(f"  ✓ {tissue_name:10s}: {len(df):5d} 条记录")
        
    except Exception as e:
        print(f"  ❌ 读取 {file_name} 失败: {str(e)}")

if not cancerppd_dataframes:
    print("\n❌ 错误：没有成功加载任何CancerPPD文件！")
    print("请检查文件路径和文件名")
    exit(1)

df_cancerppd = pd.concat(cancerppd_dataframes, ignore_index=True)
print(f"\n✓ CancerPPD总计: {len(df_cancerppd)} 条记录")

# ============================================================================
# 第2步：加载DCTpep数据
# ============================================================================
print("\n" + "=" * 80)
print("[步骤 2/6] 加载DCTpep数据")
print("=" * 80)

dctpep_dataframes = []

# 尝试加载merged_DCTPep
if os.path.exists(DCTPEP_MERGED):
    try:
        df_dct_merged = pd.read_csv(DCTPEP_MERGED)
        print(f"✓ merged_DCTPep.csv: {len(df_dct_merged)} 条记录")
        dctpep_dataframes.append(df_dct_merged)
    except Exception as e:
        print(f"⚠️  无法加载 merged_DCTPep.csv: {str(e)}")
else:
    print(f"⚠️  文件不存在: {DCTPEP_MERGED}")
    print("   提示: 如果DCTpep文件在其他位置，请修改脚本中的路径")

# 尝试加载peptideactivity
if os.path.exists(DCTPEP_ACTIVITY):
    try:
        df_dct_activity = pd.read_excel(DCTPEP_ACTIVITY)
        print(f"✓ peptideactivity.xlsx: {len(df_dct_activity)} 条记录")
        
        # 需要关联序列信息
        # 如果merged文件中有，从那里获取序列
        if dctpep_dataframes:
            df_dct_merged = dctpep_dataframes[0]
            # 根据DCTPep_ID关联
            df_dct_activity_with_seq = df_dct_activity.merge(
                df_dct_merged[['DCTPep_ID', 'Sequence']],
                on='DCTPep_ID',
                how='left'
            )
            dctpep_dataframes.append(df_dct_activity_with_seq)
        else:
            print("   ⚠️  无法关联序列信息，跳过peptideactivity")
            
    except Exception as e:
        print(f"⚠️  无法加载 peptideactivity.xlsx: {str(e)}")
else:
    print(f"⚠️  文件不存在: {DCTPEP_ACTIVITY}")

if not dctpep_dataframes:
    print("\n⚠️  警告：未加载任何DCTpep数据")
    print("   将仅使用CancerPPD数据继续")
    df_dctpep = pd.DataFrame()
else:
    df_dctpep = pd.concat(dctpep_dataframes, ignore_index=True)
    print(f"\n✓ DCTpep总计: {len(df_dctpep)} 条记录")

# ============================================================================
# 第3步：数据标准化和清洗
# ============================================================================
print("\n" + "=" * 80)
print("[步骤 3/6] 数据标准化和清洗")
print("=" * 80)

# 处理CancerPPD
print("\n处理CancerPPD数据...")
df_cancerppd['Sequence_Clean'] = df_cancerppd['Sequence'].apply(standardize_sequence)
df_cancerppd['IC50_uM'] = df_cancerppd['Activity'].apply(standardize_activity)

# 过滤有效序列
valid_cancerppd = df_cancerppd[
    (df_cancerppd['Sequence_Clean'].notna()) &
    (df_cancerppd['Sequence_Clean'].str.len() >= 10) &
    (df_cancerppd['Sequence_Clean'].str.len() <= 100)
].copy()

print(f"  原始记录: {len(df_cancerppd)}")
print(f"  有效序列: {len(valid_cancerppd)}")
print(f"  唯一序列: {valid_cancerppd['Sequence_Clean'].nunique()}")

# 处理DCTpep（如果有）
if len(df_dctpep) > 0:
    print("\n处理DCTpep数据...")
    
    # 提取组织标签
    if 'Cell_Line' in df_dctpep.columns and 'Disease' in df_dctpep.columns:
        df_dctpep['Tissue_Extracted'] = df_dctpep.apply(
            lambda row: extract_tissue(row.get('Cell_Line', ''), 
                                      row.get('Disease', ''),
                                      row.get('Cancer_Classified', '')),
            axis=1
        )
        df_dctpep['Tissue'] = df_dctpep['Tissue_Extracted']
    
    df_dctpep['Sequence_Clean'] = df_dctpep['Sequence'].apply(standardize_sequence)
    
    if 'Activity' in df_dctpep.columns:
        df_dctpep['IC50_uM'] = df_dctpep['Activity'].apply(standardize_activity)
    
    df_dctpep['Source'] = 'DCTpep'
    
    # 过滤有效且有组织标签的序列
    valid_dctpep = df_dctpep[
        (df_dctpep['Sequence_Clean'].notna()) &
        (df_dctpep['Sequence_Clean'].str.len() >= 10) &
        (df_dctpep['Sequence_Clean'].str.len() <= 100) &
        (df_dctpep['Tissue'].notna())
    ].copy()
    
    print(f"  原始记录: {len(df_dctpep)}")
    print(f"  有效且有组织标签: {len(valid_dctpep)}")
    print(f"  唯一序列: {valid_dctpep['Sequence_Clean'].nunique()}")
else:
    valid_dctpep = pd.DataFrame()

# ============================================================================
# 第4步：整合数据集
# ============================================================================
print("\n" + "=" * 80)
print("[步骤 4/6] 整合所有数据")
print("=" * 80)

# 统一列名
columns_to_keep = ['Sequence_Clean', 'Tissue', 'Source', 'IC50_uM']

# CancerPPD数据
cancerppd_final = valid_cancerppd[
    [col for col in columns_to_keep if col in valid_cancerppd.columns]
].copy()

if 'Cell_Line' in valid_cancerppd.columns:
    cancerppd_final['Cell_Line'] = valid_cancerppd['Cell_Line']
if 'Activity' in valid_cancerppd.columns:
    cancerppd_final['Activity'] = valid_cancerppd['Activity']

# DCTpep数据
if len(valid_dctpep) > 0:
    dctpep_final = valid_dctpep[
        [col for col in columns_to_keep if col in valid_dctpep.columns]
    ].copy()
    
    if 'Cell_Line' in valid_dctpep.columns:
        dctpep_final['Cell_Line'] = valid_dctpep['Cell_Line']
    if 'Activity' in valid_dctpep.columns:
        dctpep_final['Activity'] = valid_dctpep['Activity']
    
    # 合并
    df_integrated = pd.concat([cancerppd_final, dctpep_final], ignore_index=True)
else:
    df_integrated = cancerppd_final.copy()

# 重命名为标准列名
df_integrated = df_integrated.rename(columns={'Sequence_Clean': 'Sequence'})

# 添加序列长度
df_integrated['Length'] = df_integrated['Sequence'].str.len()

print(f"\n✓ 整合完成!")
print(f"  总记录数: {len(df_integrated)}")
print(f"  唯一序列数: {df_integrated['Sequence'].nunique()}")

# 组织分布
print("\n组织分布:")
tissue_counts = df_integrated['Tissue'].value_counts()
for tissue, count in tissue_counts.items():
    unique = df_integrated[df_integrated['Tissue'] == tissue]['Sequence'].nunique()
    print(f"  {tissue:10s}: {count:5d} 条, {unique:5d} 唯一序列")

# 数据来源分布
print("\n数据来源:")
source_counts = df_integrated['Source'].value_counts()
for source, count in source_counts.items():
    print(f"  {source:15s}: {count:5d} 条")

# ============================================================================
# 第5步：去除简单重复
# ============================================================================
print("\n" + "=" * 80)
print("[步骤 5/6] 去除完全相同的序列（保留第一次出现）")
print("=" * 80)

print(f"去重前: {len(df_integrated)} 条")

# 按Sequence和Tissue去重（同一序列在不同组织中可以保留）
df_integrated_dedup = df_integrated.drop_duplicates(
    subset=['Sequence', 'Tissue'], 
    keep='first'
).copy()

print(f"去重后: {len(df_integrated_dedup)} 条")
print(f"删除了: {len(df_integrated) - len(df_integrated_dedup)} 条重复")

# ============================================================================
# 第6步：导出文件
# ============================================================================
print("\n" + "=" * 80)
print("[步骤 6/6] 导出整合数据")
print("=" * 80)

# 导出CSV
output_csv = os.path.join(OUTPUT_DIR, 'integrated_final.csv')
df_integrated_dedup.to_csv(output_csv, index=False)
print(f"✓ CSV文件: {output_csv}")

# 导出FASTA（用于CD-HIT）
output_fasta = os.path.join(OUTPUT_DIR, 'sequences_for_cdhit.fasta')
with open(output_fasta, 'w') as f:
    for idx, row in df_integrated_dedup.iterrows():
        # Header: >ID|Tissue|Source|Length
        f.write(f">Seq_{idx}|{row['Tissue']}|{row['Source']}|{row['Length']}\n")
        f.write(f"{row['Sequence']}\n")

print(f"✓ FASTA文件: {output_fasta}")

# 为每个组织单独导出FASTA
print("\n为每个组织导出单独的FASTA文件...")
for tissue in df_integrated_dedup['Tissue'].unique():
    tissue_data = df_integrated_dedup[df_integrated_dedup['Tissue'] == tissue]
    tissue_fasta = os.path.join(OUTPUT_DIR, f'sequences_{tissue}.fasta')
    
    with open(tissue_fasta, 'w') as f:
        for idx, row in tissue_data.iterrows():
            f.write(f">Seq_{idx}|{tissue}\n")
            f.write(f"{row['Sequence']}\n")
    
    print(f"  ✓ {tissue}: {len(tissue_data)} 条 → {tissue_fasta}")

# ============================================================================
# 生成数据质量报告
# ============================================================================
print("\n" + "=" * 80)
print("数据质量报告")
print("=" * 80)

print(f"\n总体统计:")
print(f"  总记录数: {len(df_integrated_dedup)}")
print(f"  唯一序列数: {df_integrated_dedup['Sequence'].nunique()}")
print(f"  组织类型数: {df_integrated_dedup['Tissue'].nunique()}")

print(f"\n序列长度统计:")
print(f"  最小长度: {df_integrated_dedup['Length'].min()} aa")
print(f"  最大长度: {df_integrated_dedup['Length'].max()} aa")
print(f"  平均长度: {df_integrated_dedup['Length'].mean():.1f} aa")
print(f"  中位数: {df_integrated_dedup['Length'].median():.1f} aa")

if 'IC50_uM' in df_integrated_dedup.columns:
    has_ic50 = df_integrated_dedup['IC50_uM'].notna().sum()
    print(f"\n活性数据:")
    print(f"  有IC50值: {has_ic50} 条 ({has_ic50/len(df_integrated_dedup)*100:.1f}%)")

print(f"\n组织分布详情:")
for tissue in sorted(df_integrated_dedup['Tissue'].unique()):
    tissue_data = df_integrated_dedup[df_integrated_dedup['Tissue'] == tissue]
    unique_seqs = tissue_data['Sequence'].nunique()
    
    cancerppd_count = len(tissue_data[tissue_data['Source'] == 'CancerPPD'])
    dctpep_count = len(tissue_data[tissue_data['Source'] == 'DCTpep'])
    
    print(f"  {tissue:10s}:")
    print(f"    总数: {len(tissue_data):4d}, 唯一序列: {unique_seqs:4d}")
    print(f"    来源: CancerPPD={cancerppd_count:4d}, DCTpep={dctpep_count:4d}")

# ============================================================================
# 下一步指引
# ============================================================================
print("\n" + "=" * 80)
print("✅ 数据整合完成！")
print("=" * 80)

print(f"\n生成的文件位于: {OUTPUT_DIR}")
print("  - integrated_final.csv (整合数据)")
print("  - sequences_for_cdhit.fasta (用于CD-HIT)")
print("  - sequences_<Tissue>.fasta (每个组织单独的FASTA)")

print("\n下一步操作:")
print("""
1. CD-HIT去冗余:
   cd {output_dir}
   cd-hit -i sequences_for_cdhit.fasta -o sequences_90.fasta -c 0.90 -n 5 -M 16000 -T 8
   
2. 数据集划分:
   - 使用提供的划分脚本
   - 推荐方案A: CancerPPD训练 + DCTpep独立验证
   
3. 特征提取:
   - 使用Pfeature提取AAC和DPC特征
   - 进行特征选择（降至150-200个特征）
   
4. 模型训练:
   - XGBoost + 强正则化
   - Random Forest
   - SVM
   
5. 评估:
   - 在独立验证集上测试泛化能力
   - 确保训练-测试性能差距<10%
""".format(output_dir=OUTPUT_DIR))

print("\n=" * 80)
print("=" * 80)
