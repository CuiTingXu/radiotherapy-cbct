#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
治疗计划调整次数和幅度统计分析系统
用于分析基于CBCT的自适应放疗中的计划调整情况
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class AdaptiveRTAnalyzer:
    def __init__(self):
        self.cbct_data = None
        self.baseline_data = None
        self.outcome_data = None
        self.adjustment_summary = None
    
    def load_data(self, cbct_file, baseline_file, outcome_file):
        """加载数据文件"""
        try:
            self.cbct_data = pd.read_csv(cbct_file, encoding='utf-8')
            self.baseline_data = pd.read_csv(baseline_file, encoding='utf-8')
            self.outcome_data = pd.read_csv(outcome_file, encoding='utf-8')
            print("数据加载成功！")
            return True
        except Exception as e:
            print(f"数据加载失败: {e}")
            return False
    
    def calculate_adjustment_statistics(self):
        """计算调整统计指标"""
        if self.cbct_data is None:
            print("请先加载数据")
            return None
        
        # 按患者分组统计
        patient_stats = []
        
        for patient_id in self.cbct_data['患者ID'].unique():
            patient_data = self.cbct_data[self.cbct_data['患者ID'] == patient_id]
            
            # 基本统计
            total_fractions = len(patient_data)
            adjustments = patient_data[patient_data['是否需要调整'] == '是']
            adjustment_count = len(adjustments)
            adjustment_rate = adjustment_count / total_fractions * 100
            
            # 调整幅度统计
            if adjustment_count > 0:
                avg_adjustment = adjustments['调整幅度_mm'].mean()
                max_adjustment = adjustments['调整幅度_mm'].max()
                min_adjustment = adjustments['调整幅度_mm'].min()
                std_adjustment = adjustments['调整幅度_mm'].std()
            else:
                avg_adjustment = max_adjustment = min_adjustment = std_adjustment = 0
            
            # 调整原因分析
            adjustment_reasons = adjustments['调整原因'].value_counts().to_dict() if adjustment_count > 0 else {}
            
            # 调整类型分析
            adjustment_types = adjustments['调整类型'].value_counts().to_dict() if adjustment_count > 0 else {}
            
            # 体积变化统计
            volume_changes = patient_data['靶区体积变化_%'].abs()
            avg_volume_change = volume_changes.mean()
            max_volume_change = volume_changes.max()
            
            # 重新计划时间统计
            replan_times = adjustments['重新计划时间_min']
            avg_replan_time = replan_times.mean() if adjustment_count > 0 else 0
            total_replan_time = replan_times.sum() if adjustment_count > 0 else 0
            
            patient_stats.append({
                '患者ID': patient_id,
                '总分次数': total_fractions,
                '调整次数': adjustment_count,
                '调整率_%': round(adjustment_rate, 2),
                '平均调整幅度_mm': round(avg_adjustment, 2),
                '最大调整幅度_mm': round(max_adjustment, 2),
                '最小调整幅度_mm': round(min_adjustment, 2),
                '调整幅度标准差_mm': round(std_adjustment, 2),
                '平均体积变化_%': round(avg_volume_change, 2),
                '最大体积变化_%': round(max_volume_change, 2),
                '平均重新计划时间_min': round(avg_replan_time, 2),
                '总重新计划时间_min': round(total_replan_time, 2),
                '主要调整原因': max(adjustment_reasons, key=adjustment_reasons.get) if adjustment_reasons else '无',
                '主要调整类型': max(adjustment_types, key=adjustment_types.get) if adjustment_types else '无'
            })
        
        self.adjustment_summary = pd.DataFrame(patient_stats)
        return self.adjustment_summary
    
    def analyze_adjustment_patterns(self):
        """分析调整模式"""
        if self.cbct_data is None:
            return None
        
        # 按治疗分次分析调整趋势
        fraction_analysis = self.cbct_data.groupby('治疗分次').agg({
            '是否需要调整': lambda x: (x == '是').sum(),
            '调整幅度_mm': 'mean',
            '靶区体积变化_%': lambda x: x.abs().mean(),
            '重新计划时间_min': 'mean'
        }).reset_index()
        
        fraction_analysis.columns = ['治疗分次', '调整次数', '平均调整幅度_mm', '平均体积变化_%', '平均重新计划时间_min']
        
        # 调整原因分布
        adjustment_reasons = self.cbct_data[self.cbct_data['是否需要调整'] == '是']['调整原因'].value_counts()
        
        # 调整类型分布
        adjustment_types = self.cbct_data[self.cbct_data['是否需要调整'] == '是']['调整类型'].value_counts()
        
        return {
            'fraction_analysis': fraction_analysis,
            'adjustment_reasons': adjustment_reasons,
            'adjustment_types': adjustment_types
        }
    
    def correlate_with_outcomes(self):
        """分析调整与疗效的相关性"""
        if self.adjustment_summary is None or self.outcome_data is None:
            print("请先计算调整统计或加载疗效数据")
            return None
        
        # 合并数据
        merged_data = pd.merge(self.adjustment_summary, self.outcome_data, on='患者ID', how='inner')
        
        # 相关性分析
        correlation_vars = ['调整率_%', '平均调整幅度_mm', '平均体积变化_%', '总重新计划时间_min']
        outcome_vars = ['局部控制_月', '无进展生存_月', '总生存_月', '急性皮肤反应_CTCAE', '急性胃肠反应_CTCAE']
        
        correlations = {}
        for adj_var in correlation_vars:
            for out_var in outcome_vars:
                if adj_var in merged_data.columns and out_var in merged_data.columns:
                    # 去除缺失值
                    valid_data = merged_data[[adj_var, out_var]].dropna()
                    if len(valid_data) > 3:
                        corr_coef, p_value = stats.pearsonr(valid_data[adj_var], valid_data[out_var])
                        correlations[f'{adj_var}_vs_{out_var}'] = {
                            'correlation': round(corr_coef, 3),
                            'p_value': round(p_value, 3),
                            'significant': p_value < 0.05
                        }
        
        return correlations, merged_data
    
    def generate_visualizations(self, save_path='./plots/'):
        """生成可视化图表"""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        if self.adjustment_summary is None:
            print("请先计算调整统计")
            return
        
        # 1. 调整率分布
        plt.figure(figsize=(10, 6))
        plt.subplot(2, 2, 1)
        plt.hist(self.adjustment_summary['调整率_%'], bins=10, alpha=0.7, color='skyblue')
        plt.xlabel('调整率 (%)')
        plt.ylabel('患者数量')
        plt.title('调整率分布')
        
        # 2. 调整幅度分布
        plt.subplot(2, 2, 2)
        plt.hist(self.adjustment_summary['平均调整幅度_mm'], bins=10, alpha=0.7, color='lightgreen')
        plt.xlabel('平均调整幅度 (mm)')
        plt.ylabel('患者数量')
        plt.title('调整幅度分布')
        
        # 3. 调整次数vs体积变化
        plt.subplot(2, 2, 3)
        plt.scatter(self.adjustment_summary['调整次数'], self.adjustment_summary['平均体积变化_%'])
        plt.xlabel('调整次数')
        plt.ylabel('平均体积变化 (%)')
        plt.title('调整次数与体积变化关系')
        
        # 4. 重新计划时间分布
        plt.subplot(2, 2, 4)
        plt.hist(self.adjustment_summary['总重新计划时间_min'], bins=10, alpha=0.7, color='orange')
        plt.xlabel('总重新计划时间 (分钟)')
        plt.ylabel('患者数量')
        plt.title('重新计划时间分布')
        
        plt.tight_layout()
        plt.savefig(f'{save_path}/adjustment_statistics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 调整原因和类型分析
        patterns = self.analyze_adjustment_patterns()
        if patterns:
            plt.figure(figsize=(12, 8))
            
            # 调整原因饼图
            plt.subplot(2, 2, 1)
            patterns['adjustment_reasons'].plot(kind='pie', autopct='%1.1f%%')
            plt.title('调整原因分布')
            plt.ylabel('')
            
            # 调整类型饼图
            plt.subplot(2, 2, 2)
            patterns['adjustment_types'].plot(kind='pie', autopct='%1.1f%%')
            plt.title('调整类型分布')
            plt.ylabel('')
            
            # 分次调整趋势
            plt.subplot(2, 1, 2)
            plt.plot(patterns['fraction_analysis']['治疗分次'], 
                    patterns['fraction_analysis']['调整次数'], 
                    marker='o', label='调整次数')
            plt.xlabel('治疗分次')
            plt.ylabel('调整次数')
            plt.title('治疗过程中调整趋势')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'{save_path}/adjustment_patterns.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def generate_report(self, output_file='adjustment_analysis_report.txt'):
        """生成分析报告"""
        if self.adjustment_summary is None:
            print("请先计算调整统计")
            return
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("CBCT自适应放疗调整统计分析报告\n")
            f.write("=" * 60 + "\n\n")
            
            # 总体统计
            f.write("1. 总体统计\n")
            f.write("-" * 30 + "\n")
            f.write(f"总患者数: {len(self.adjustment_summary)}\n")
            f.write(f"平均调整率: {self.adjustment_summary['调整率_%'].mean():.2f}%\n")
            f.write(f"调整率范围: {self.adjustment_summary['调整率_%'].min():.2f}% - {self.adjustment_summary['调整率_%'].max():.2f}%\n")
            f.write(f"平均调整幅度: {self.adjustment_summary['平均调整幅度_mm'].mean():.2f}mm\n")
            f.write(f"平均体积变化: {self.adjustment_summary['平均体积变化_%'].mean():.2f}%\n\n")
            
            # 调整模式分析
            patterns = self.analyze_adjustment_patterns()
            if patterns:
                f.write("2. 调整模式分析\n")
                f.write("-" * 30 + "\n")
                f.write("主要调整原因:\n")
                for reason, count in patterns['adjustment_reasons'].head().items():
                    f.write(f"  {reason}: {count}次\n")
                
                f.write("\n主要调整类型:\n")
                for adj_type, count in patterns['adjustment_types'].head().items():
                    f.write(f"  {adj_type}: {count}次\n")
            
            # 相关性分析
            correlations, _ = self.correlate_with_outcomes()
            if correlations:
                f.write("\n3. 调整与疗效相关性\n")
                f.write("-" * 30 + "\n")
                significant_corr = {k: v for k, v in correlations.items() if v['significant']}
                if significant_corr:
                    f.write("显著相关性 (p<0.05):\n")
                    for corr_name, corr_data in significant_corr.items():
                        f.write(f"  {corr_name}: r={corr_data['correlation']}, p={corr_data['p_value']}\n")
                else:
                    f.write("未发现显著相关性\n")
            
            f.write("\n" + "=" * 60 + "\n")
            f.write("报告生成完成\n")
        
        print(f"分析报告已保存至: {output_file}")

# 使用示例
if __name__ == "__main__":
    # 创建分析器实例
    analyzer = AdaptiveRTAnalyzer()
    
    # 加载数据
    cbct_file = "CBCT图像分析和靶区变化记录表.csv"
    baseline_file = "患者基线特征数据收集表.csv"
    outcome_file = "疗效评估指标收集表.csv"
    
    if analyzer.load_data(cbct_file, baseline_file, outcome_file):
        # 计算调整统计
        adjustment_stats = analyzer.calculate_adjustment_statistics()
        print("\n调整统计结果:")
        print(adjustment_stats)
        
        # 分析调整模式
        patterns = analyzer.analyze_adjustment_patterns()
        print("\n调整模式分析完成")
        
        # 相关性分析
        correlations, merged_data = analyzer.correlate_with_outcomes()
        print("\n相关性分析完成")
        
        # 生成可视化
        analyzer.generate_visualizations()
        
        # 生成报告
        analyzer.generate_report()
        
        print("\n分析完成！请查看生成的图表和报告。")
    else:
        print("数据加载失败，请检查文件路径和格式。")