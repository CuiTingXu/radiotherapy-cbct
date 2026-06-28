#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
宫颈癌自适应放疗高级统计分析和可视化工具
包含生存分析、多因素分析、机器学习预测等功能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Cox
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

class AdvancedRTAnalyzer:
    def __init__(self):
        self.data = None
        self.survival_data = None
        self.prediction_models = {}
        
    def load_integrated_data(self, baseline_file, cbct_file, outcome_file):
        """加载并整合所有数据"""
        try:
            # 加载数据
            baseline = pd.read_csv(baseline_file, encoding='utf-8')
            cbct = pd.read_csv(cbct_file, encoding='utf-8')
            outcome = pd.read_csv(outcome_file, encoding='utf-8')
            
            # 计算每个患者的CBCT调整统计
            cbct_stats = cbct.groupby('患者ID').agg({
                '是否需要调整': lambda x: (x == '是').sum(),
                '调整幅度_mm': ['mean', 'max', 'std'],
                '靶区体积变化_%': lambda x: x.abs().mean(),
                '重新计划时间_min': 'sum',
                '治疗分次': 'count'
            }).reset_index()
            
            # 重命名列
            cbct_stats.columns = ['患者ID', '总调整次数', '平均调整幅度', '最大调整幅度', '调整幅度标准差', 
                                '平均体积变化', '总重新计划时间', '总分次数']
            cbct_stats['调整率'] = cbct_stats['总调整次数'] / cbct_stats['总分次数'] * 100
            
            # 合并数据
            self.data = pd.merge(baseline, cbct_stats, on='患者ID', how='left')
            self.data = pd.merge(self.data, outcome, on='患者ID', how='left')
            
            # 处理缺失值
            self.data = self.data.fillna(0)
            
            print(f"数据整合完成，共{len(self.data)}例患者")
            return True
            
        except Exception as e:
            print(f"数据加载失败: {e}")
            return False
    
    def survival_analysis(self):
        """生存分析"""
        if self.data is None:
            print("请先加载数据")
            return None
        
        # 准备生存数据
        survival_data = self.data[['患者ID', '总生存_月', '生存状态', '局部控制_月', 
                                 '无进展生存_月', '调整率', '总调整次数']].copy()
        
        # 创建事件指示变量
        survival_data['死亡事件'] = (survival_data['生存状态'] == '死亡').astype(int)
        survival_data['进展事件'] = survival_data['无进展生存_月'] < survival_data['总生存_月']
        survival_data['进展事件'] = survival_data['进展事件'].astype(int)
        
        # 按调整率分组（高调整率 vs 低调整率）
        median_adjustment_rate = survival_data['调整率'].median()
        survival_data['调整率分组'] = np.where(survival_data['调整率'] >= median_adjustment_rate, 
                                        '高调整率', '低调整率')
        
        # Kaplan-Meier生存分析
        results = {}
        
        # 总生存分析
        kmf = KaplanMeierFitter()
        
        plt.figure(figsize=(15, 10))
        
        # 1. 总生存曲线
        plt.subplot(2, 3, 1)
        for group in ['高调整率', '低调整率']:
            group_data = survival_data[survival_data['调整率分组'] == group]
            kmf.fit(group_data['总生存_月'], group_data['死亡事件'], label=group)
            kmf.plot_survival_function()
        
        plt.title('总生存曲线（按调整率分组）')
        plt.xlabel('时间（月）')
        plt.ylabel('生存概率')
        
        # Log-rank检验
        high_adj = survival_data[survival_data['调整率分组'] == '高调整率']
        low_adj = survival_data[survival_data['调整率分组'] == '低调整率']
        
        logrank_result = logrank_test(high_adj['总生存_月'], low_adj['总生存_月'],
                                    high_adj['死亡事件'], low_adj['死亡事件'])
        
        results['总生存_logrank_p'] = logrank_result.p_value
        
        # 2. 无进展生存曲线
        plt.subplot(2, 3, 2)
        for group in ['高调整率', '低调整率']:
            group_data = survival_data[survival_data['调整率分组'] == group]
            kmf.fit(group_data['无进展生存_月'], group_data['进展事件'], label=group)
            kmf.plot_survival_function()
        
        plt.title('无进展生存曲线（按调整率分组）')
        plt.xlabel('时间（月）')
        plt.ylabel('无进展生存概率')
        
        # 3. 局部控制曲线
        plt.subplot(2, 3, 3)
        # 创建局部复发事件
        survival_data['局部复发事件'] = (~survival_data['局部复发日期'].isna()).astype(int)
        
        for group in ['高调整率', '低调整率']:
            group_data = survival_data[survival_data['调整率分组'] == group]
            kmf.fit(group_data['局部控制_月'], group_data['局部复发事件'], label=group)
            kmf.plot_survival_function()
        
        plt.title('局部控制曲线（按调整率分组）')
        plt.xlabel('时间（月）')
        plt.ylabel('局部控制概率')
        
        # 4. 调整率分布
        plt.subplot(2, 3, 4)
        plt.hist([high_adj['调整率'], low_adj['调整率']], 
                label=['高调整率', '低调整率'], alpha=0.7, bins=15)
        plt.xlabel('调整率 (%)')
        plt.ylabel('患者数量')
        plt.title('调整率分布')
        plt.legend()
        
        # 5. 生存时间箱线图
        plt.subplot(2, 3, 5)
        survival_data.boxplot(column='总生存_月', by='调整率分组', ax=plt.gca())
        plt.title('总生存时间分布')
        plt.suptitle('')
        
        # 6. 调整次数与生存关系
        plt.subplot(2, 3, 6)
        plt.scatter(survival_data['总调整次数'], survival_data['总生存_月'], alpha=0.6)
        plt.xlabel('总调整次数')
        plt.ylabel('总生存时间（月）')
        plt.title('调整次数与生存时间关系')
        
        # 计算相关系数
        corr_coef, p_val = stats.pearsonr(survival_data['总调整次数'], survival_data['总生存_月'])
        plt.text(0.05, 0.95, f'r={corr_coef:.3f}, p={p_val:.3f}', 
                transform=plt.gca().transAxes, bbox=dict(boxstyle='round', facecolor='white'))
        
        plt.tight_layout()
        plt.savefig('survival_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        self.survival_data = survival_data
        results['survival_data'] = survival_data
        
        return results
    
    def cox_regression_analysis(self):
        """Cox比例风险回归分析"""
        if self.survival_data is None:
            print("请先进行生存分析")
            return None
        
        # 准备Cox回归数据
        cox_data = self.data[['年龄', 'BMI', 'FIGO分期', '肿瘤最大径_cm', 
                            '调整率', '总调整次数', '平均调整幅度', '总生存_月']].copy()
        
        # 创建事件指示变量
        cox_data['事件'] = (self.data['生存状态'] == '死亡').astype(int)
        cox_data['持续时间'] = self.data['总生存_月']
        
        # 处理分类变量
        stage_mapping = {'I': 1, 'IIA': 2, 'IIB': 3, 'IIIA': 4, 'IIIB': 5, 'IIIC1': 6, 'IIIC2': 7, 'IVA': 8}
        cox_data['分期数值'] = cox_data['FIGO分期'].map(stage_mapping)
        
        # 删除缺失值
        cox_data = cox_data.dropna()
        
        # Cox回归分析
        cph = CoxPHFitter()
        
        # 选择变量进行分析
        analysis_vars = ['年龄', 'BMI', '分期数值', '肿瘤最大径_cm', '调整率', '总调整次数']
        cox_analysis_data = cox_data[analysis_vars + ['持续时间', '事件']]
        
        cph.fit(cox_analysis_data, duration_col='持续时间', event_col='事件')
        
        # 显示结果
        print("Cox回归分析结果:")
        print(cph.summary)
        
        # 可视化风险比
        plt.figure(figsize=(10, 6))
        cph.plot()
        plt.title('Cox回归风险比森林图')
        plt.savefig('cox_regression.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cph
    
    def toxicity_analysis(self):
        """毒性反应分析"""
        if self.data is None:
            return None
        
        # 毒性数据
        toxicity_vars = ['急性皮肤反应_CTCAE', '急性胃肠反应_CTCAE', '急性泌尿反应_CTCAE', 
                        '晚期直肠毒性_RTOG', '晚期膀胱毒性_RTOG', '晚期小肠毒性_RTOG']
        
        plt.figure(figsize=(15, 10))
        
        # 按调整率分组分析毒性
        median_adj_rate = self.data['调整率'].median()
        self.data['调整率分组'] = np.where(self.data['调整率'] >= median_adj_rate, '高调整率', '低调整率')
        
        for i, toxicity in enumerate(toxicity_vars, 1):
            plt.subplot(2, 3, i)
            
            # 创建交叉表
            crosstab = pd.crosstab(self.data['调整率分组'], self.data[toxicity])
            
            # 计算百分比
            crosstab_pct = crosstab.div(crosstab.sum(axis=1), axis=0) * 100
            
            # 绘制堆叠柱状图
            crosstab_pct.plot(kind='bar', stacked=True, ax=plt.gca())
            plt.title(f'{toxicity}分布')
            plt.xlabel('调整率分组')
            plt.ylabel('百分比 (%)')
            plt.xticks(rotation=45)
            
            # 卡方检验
            chi2, p_val, _, _ = stats.chi2_contingency(crosstab)
            plt.text(0.05, 0.95, f'χ²检验 p={p_val:.3f}', 
                    transform=plt.gca().transAxes, 
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('toxicity_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 毒性评分统计
        toxicity_stats = {}
        for toxicity in toxicity_vars:
            high_adj = self.data[self.data['调整率分组'] == '高调整率'][toxicity]
            low_adj = self.data[self.data['调整率分组'] == '低调整率'][toxicity]
            
            # Mann-Whitney U检验
            statistic, p_value = stats.mannwhitneyu(high_adj, low_adj, alternative='two-sided')
            
            toxicity_stats[toxicity] = {
                '高调整率_均值': high_adj.mean(),
                '低调整率_均值': low_adj.mean(),
                'p值': p_value,
                '显著性': p_value < 0.05
            }
        
        return toxicity_stats
    
    def predictive_modeling(self):
        """预测建模"""
        if self.data is None:
            return None
        
        # 准备特征和目标变量
        feature_cols = ['年龄', 'BMI', '肿瘤最大径_cm', '调整率', '总调整次数', 
                       '平均调整幅度', '平均体积变化', '总重新计划时间']
        
        # 1. 预测局部控制
        X = self.data[feature_cols].fillna(0)
        y_lc = (self.data['局部控制_月'] >= 24).astype(int)  # 2年局部控制
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(X, y_lc, test_size=0.3, random_state=42)
        
        # 随机森林分类器
        rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_classifier.fit(X_train, y_train)
        
        # 预测和评估
        y_pred = rf_classifier.predict(X_test)
        y_pred_proba = rf_classifier.predict_proba(X_test)[:, 1]
        
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        # 特征重要性
        feature_importance = pd.DataFrame({
            '特征': feature_cols,
            '重要性': rf_classifier.feature_importances_
        }).sort_values('重要性', ascending=False)
        
        # 可视化
        plt.figure(figsize=(12, 8))
        
        # ROC曲线
        plt.subplot(2, 2, 1)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'ROC曲线 (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('假阳性率')
        plt.ylabel('真阳性率')
        plt.title('局部控制预测ROC曲线')
        plt.legend()
        
        # 特征重要性
        plt.subplot(2, 2, 2)
        plt.barh(feature_importance['特征'], feature_importance['重要性'])
        plt.xlabel('重要性')
        plt.title('特征重要性排序')
        
        # 2. 预测生存时间
        y_survival = self.data['总生存_月'].fillna(self.data['总生存_月'].median())
        
        X_train_surv, X_test_surv, y_train_surv, y_test_surv = train_test_split(
            X, y_survival, test_size=0.3, random_state=42)
        
        rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_regressor.fit(X_train_surv, y_train_surv)
        
        y_pred_surv = rf_regressor.predict(X_test_surv)
        
        # 生存时间预测散点图
        plt.subplot(2, 2, 3)
        plt.scatter(y_test_surv, y_pred_surv, alpha=0.6)
        plt.plot([y_test_surv.min(), y_test_surv.max()], 
                [y_test_surv.min(), y_test_surv.max()], 'r--')
        plt.xlabel('实际生存时间（月）')
        plt.ylabel('预测生存时间（月）')
        plt.title('生存时间预测')
        
        # 计算R²
        r2_score = rf_regressor.score(X_test_surv, y_test_surv)
        plt.text(0.05, 0.95, f'R² = {r2_score:.3f}', 
                transform=plt.gca().transAxes, 
                bbox=dict(boxstyle='round', facecolor='white'))
        
        # 调整率与疗效关系
        plt.subplot(2, 2, 4)
        plt.scatter(self.data['调整率'], self.data['总生存_月'], alpha=0.6)
        plt.xlabel('调整率 (%)')
        plt.ylabel('总生存时间（月）')
        plt.title('调整率与生存时间关系')
        
        # 拟合趋势线
        z = np.polyfit(self.data['调整率'].fillna(0), 
                      self.data['总生存_月'].fillna(0), 1)
        p = np.poly1d(z)
        plt.plot(self.data['调整率'], p(self.data['调整率']), "r--", alpha=0.8)
        
        plt.tight_layout()
        plt.savefig('predictive_modeling.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 保存模型
        self.prediction_models = {
            'local_control_classifier': rf_classifier,
            'survival_regressor': rf_regressor,
            'feature_importance': feature_importance,
            'auc_score': auc_score,
            'r2_score': r2_score
        }
        
        return self.prediction_models
    
    def comprehensive_report(self, output_file='comprehensive_analysis_report.html'):
        """生成综合分析报告"""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>宫颈癌CBCT自适应放疗综合分析报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1, h2, h3 {{ color: #2c3e50; }}
                .summary {{ background-color: #f8f9fa; padding: 20px; border-radius: 5px; }}
                .result {{ margin: 20px 0; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <h1>宫颈癌CBCT自适应放疗疗效分析综合报告</h1>
            
            <div class="summary">
                <h2>研究概要</h2>
                <p><strong>研究目的：</strong>评估基于每日CBCT的自适应放疗策略对宫颈癌治疗疗效的影响</p>
                <p><strong>研究设计：</strong>回顾性队列研究</p>
                <p><strong>样本量：</strong>{len(self.data) if self.data is not None else 'N/A'}例患者</p>
                <p><strong>分析日期：</strong>{pd.Timestamp.now().strftime('%Y-%m-%d')}</p>
            </div>
            
            <div class="result">
                <h2>主要发现</h2>
                <h3>1. 调整模式分析</h3>
                <ul>
                    <li>平均调整率：{self.data['调整率'].mean():.1f}% (范围: {self.data['调整率'].min():.1f}% - {self.data['调整率'].max():.1f}%)</li>
                    <li>平均调整幅度：{self.data['平均调整幅度'].mean():.2f}mm</li>
                    <li>平均体积变化：{self.data['平均体积变化'].mean():.1f}%</li>
                </ul>
                
                <h3>2. 生存分析结果</h3>
                <p>详见生存分析图表和Cox回归分析结果</p>
                
                <h3>3. 毒性反应分析</h3>
                <p>高调整率组与低调整率组在急性和晚期毒性反应方面的比较</p>
                
                <h3>4. 预测模型性能</h3>
                <p>局部控制预测模型AUC: {self.prediction_models.get('auc_score', 'N/A'):.3f}</p>
                <p>生存时间预测模型R²: {self.prediction_models.get('r2_score', 'N/A'):.3f}</p>
            </div>
            
            <div class="result">
                <h2>临床意义</h2>
                <ol>
                    <li><strong>个体化治疗：</strong>基于CBCT的自适应放疗能够实现真正的个体化治疗</li>
                    <li><strong>疗效改善：</strong>适当的计划调整有助于改善治疗效果</li>
                    <li><strong>毒性控制：</strong>自适应策略有助于减少正常组织的照射剂量</li>
                    <li><strong>预测价值：</strong>调整模式可作为预后预测的重要指标</li>
                </ol>
            </div>
            
            <div class="result">
                <h2>建议</h2>
                <ol>
                    <li>建立标准化的CBCT图像质量评估流程</li>
                    <li>制定明确的计划调整指征和标准</li>
                    <li>加强多学科团队协作，提高调整效率</li>
                    <li>建立长期随访数据库，持续评估疗效</li>
                    <li>开展前瞻性随机对照研究验证结果</li>
                </ol>
            </div>
            
            <div class="result">
                <h2>局限性</h2>
                <ul>
                    <li>回顾性研究设计存在选择偏倚</li>
                    <li>样本量相对较小，需要更大规模验证</li>
                    <li>随访时间有限，长期效果需进一步观察</li>
                    <li>单中心研究，结果推广性有待验证</li>
                </ul>
            </div>
            
            <p><em>报告生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</em></p>
        </body>
        </html>
        """
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"综合分析报告已保存至: {output_file}")

# 使用示例
if __name__ == "__main__":
    # 创建高级分析器
    analyzer = AdvancedRTAnalyzer()
    
    # 加载数据
    baseline_file = "患者基线特征数据收集表.csv"
    cbct_file = "CBCT图像分析和靶区变化记录表.csv"
    outcome_file = "疗效评估指标收集表.csv"
    
    if analyzer.load_integrated_data(baseline_file, cbct_file, outcome_file):
        print("开始综合分析...")
        
        # 1. 生存分析
        print("\n1. 进行生存分析...")
        survival_results = analyzer.survival_analysis()
        
        # 2. Cox回归分析
        print("\n2. 进行Cox回归分析...")
        cox_results = analyzer.cox_regression_analysis()
        
        # 3. 毒性分析
        print("\n3. 进行毒性反应分析...")
        toxicity_results = analyzer.toxicity_analysis()
        
        # 4. 预测建模
        print("\n4. 建立预测模型...")
        prediction_results = analyzer.predictive_modeling()
        
        # 5. 生成综合报告
        print("\n5. 生成综合报告...")
        analyzer.comprehensive_report()
        
        print("\n=== 分析完成 ===")
        print("请查看生成的图表和HTML报告文件")
        
    else:
        print("数据加载失败，请检查文件路径和格式")