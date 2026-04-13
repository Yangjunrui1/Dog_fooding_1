# -*- coding: utf-8 -*-
"""
医院门诊效率分析脚本
功能：分析医院门诊数据，提高就诊效率与患者满意度
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime
import warnings
import os

warnings.filterwarnings('ignore')
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False


class HospitalOutpatientAnalyzer:
    """医院门诊效率分析器"""
    
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.df = None
        self.cleaned_df = None
        self.analysis_results = {}
        self.output_dir = 'output_hospital'
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
    
    def load_data(self, data_path=None):
        """加载数据"""
        if data_path:
            self.data_path = data_path
        
        if self.data_path.endswith('.csv'):
            self.df = pd.read_csv(self.data_path)
        elif self.data_path.endswith('.xlsx') or self.data_path.endswith('.xls'):
            self.df = pd.read_excel(self.data_path)
        else:
            raise ValueError("不支持的文件格式，请使用CSV或Excel文件")
        
        print(f"数据加载成功，共 {len(self.df)} 条记录")
        return self.df
    
    def create_sample_data(self, n_samples=1000):
        """创建示例数据用于演示"""
        np.random.seed(42)
        
        departments = ['内科', '外科', '儿科', '妇科', '骨科', '眼科', '耳鼻喉科', '皮肤科']
        doctor_ids = [f'D{str(i).zfill(4)}' for i in range(1, 31)]
        
        data = {
            '就诊编号': [f'V{str(i).zfill(6)}' for i in range(1, n_samples + 1)],
            '患者ID': [f'P{str(np.random.randint(1, 500)).zfill(5)}' for _ in range(n_samples)],
            '科室': np.random.choice(departments, n_samples),
            '医生ID': np.random.choice(doctor_ids, n_samples),
            '挂号时间': pd.date_range('2024-01-01 08:00', periods=n_samples, freq='5min'),
            '就诊时间': None,
            '结束时间': None,
            '等待时长': None,
            '费用': None,
            '是否复诊': np.random.choice([0, 1, '是', '否', 'Y', 'N'], n_samples, p=[0.7, 0.1, 0.08, 0.06, 0.03, 0.03]),
            '满意度评分': np.random.choice([1, 2, 3, 4, 5, np.nan], n_samples, p=[0.02, 0.03, 0.1, 0.3, 0.5, 0.05])
        }
        
        base_times = data['挂号时间']
        wait_times = np.random.exponential(20, n_samples)
        consult_times = np.random.uniform(5, 30, n_samples)
        
        data['就诊时间'] = base_times + pd.to_timedelta(wait_times, unit='m')
        data['结束时间'] = data['就诊时间'] + pd.to_timedelta(consult_times, unit='m')
        data['等待时长'] = wait_times.round(1)
        data['费用'] = (np.random.uniform(50, 300, n_samples) + np.random.uniform(0, 100, n_samples)).round(1)
        
        data['等待时长'] = np.where(np.random.random(n_samples) < 0.03, -5, data['等待时长'])
        data['等待时长'] = np.where(np.random.random(n_samples) < 0.02, 200, data['等待时长'])
        
        self.df = pd.DataFrame(data)
        print(f"示例数据创建成功，共 {len(self.df)} 条记录")
        return self.df
    
    def clean_data(self):
        """数据清洗"""
        print("\n========== 开始数据清洗 ==========")
        self.cleaned_df = self.df.copy()
        
        print(f"原始数据量: {len(self.cleaned_df)} 条")
        
        self.cleaned_df = self.cleaned_df.drop_duplicates(subset=['就诊编号'], keep='first')
        print(f"去重后数据量: {len(self.cleaned_df)} 条")
        
        time_columns = ['挂号时间', '就诊时间', '结束时间']
        for col in time_columns:
            if col in self.cleaned_df.columns:
                self.cleaned_df[col] = pd.to_datetime(self.cleaned_df[col], errors='coerce')
        print("时间格式统一完成")
        
        if '等待时长' in self.cleaned_df.columns:
            invalid_wait = (self.cleaned_df['等待时长'] < 0).sum()
            self.cleaned_df.loc[self.cleaned_df['等待时长'] < 0, '等待时长'] = 0
            print(f"修正等待时长<0的记录: {invalid_wait} 条")
            
            q99 = self.cleaned_df['等待时长'].quantile(0.99)
            outlier_wait = (self.cleaned_df['等待时长'] > q99 * 1.5).sum()
            self.cleaned_df.loc[self.cleaned_df['等待时长'] > q99 * 1.5, '等待时长'] = q99
            print(f"修正等待时长异常值: {outlier_wait} 条")
        
        if '是否复诊' in self.cleaned_df.columns:
            revisit_mapping = {'是': 1, 'Y': 1, 'y': 1, '否': 0, 'N': 0, 'n': 0, True: 1, False: 0}
            self.cleaned_df['是否复诊'] = self.cleaned_df['是否复诊'].map(lambda x: revisit_mapping.get(x, x))
            self.cleaned_df['是否复诊'] = pd.to_numeric(self.cleaned_df['是否复诊'], errors='coerce').fillna(0).astype(int)
            print("是否复诊字段统一为0/1完成")
        
        if '满意度评分' in self.cleaned_df.columns:
            missing_scores = self.cleaned_df['满意度评分'].isna().sum()
            mean_score = self.cleaned_df['满意度评分'].mean()
            self.cleaned_df['满意度评分'] = self.cleaned_df['满意度评分'].fillna(round(mean_score, 1))
            print(f"缺失满意度填充均值: {missing_scores} 条, 均值: {mean_score:.2f}")
        
        output_path = os.path.join(self.output_dir, 'cleaned_data.xlsx')
        self.cleaned_df.to_excel(output_path, index=False)
        print(f"清洗后数据已保存: {output_path}")
        
        return self.cleaned_df
    
    def analyze_data(self):
        """数据分析"""
        print("\n========== 开始数据分析 ==========")
        
        if self.cleaned_df is None:
            raise ValueError("请先执行数据清洗")
        
        self.analysis_results['科室等待时间分析'] = self._analyze_department_wait_time()
        self.analysis_results['医生效率分析'] = self._analyze_doctor_efficiency()
        self.analysis_results['费用分布分析'] = self._analyze_fee_distribution()
        self.analysis_results['满意度等待关系'] = self._analyze_satisfaction_wait_relation()
        
        return self.analysis_results
    
    def _analyze_department_wait_time(self):
        """各科室平均等待时间分析"""
        dept_stats = self.cleaned_df.groupby('科室').agg({
            '就诊编号': 'count',
            '等待时长': ['mean', 'median', 'std'],
            '费用': 'mean',
            '满意度评分': 'mean'
        }).reset_index()
        
        dept_stats.columns = ['科室', '就诊量', '平均等待时间', '中位等待时间', '等待时间标准差', '平均费用', '平均满意度']
        
        print(f"\n【各科室等待时间分析】")
        print(dept_stats.to_string(index=False))
        
        return dept_stats
    
    def _analyze_doctor_efficiency(self):
        """医生接诊效率分析"""
        doctor_stats = self.cleaned_df.groupby(['医生ID', '科室']).agg({
            '就诊编号': 'count',
            '等待时长': 'mean',
            '费用': ['sum', 'mean'],
            '满意度评分': 'mean',
            '是否复诊': 'mean'
        }).reset_index()
        
        doctor_stats.columns = ['医生ID', '科室', '接诊量', '平均等待时间', '总费用', '平均费用', '平均满意度', '复诊率']
        doctor_stats['复诊率'] = doctor_stats['复诊率'] * 100
        
        avg_patients = doctor_stats['接诊量'].mean()
        print(f"\n【医生效率分析】")
        print(f"  医生人均接诊量: {avg_patients:.2f} 人")
        print(f"  最高接诊医生: {doctor_stats.loc[doctor_stats['接诊量'].idxmax(), '医生ID']} ({doctor_stats['接诊量'].max()} 人)")
        
        return doctor_stats
    
    def _analyze_fee_distribution(self):
        """费用分布分析"""
        stats = {
            '平均费用': self.cleaned_df['费用'].mean(),
            '中位数费用': self.cleaned_df['费用'].median(),
            '费用标准差': self.cleaned_df['费用'].std(),
            '最低费用': self.cleaned_df['费用'].min(),
            '最高费用': self.cleaned_df['费用'].max()
        }
        
        dept_fee = self.cleaned_df.groupby('科室')['费用'].agg(['mean', 'sum']).reset_index()
        dept_fee.columns = ['科室', '平均费用', '总费用']
        
        print(f"\n【费用分布分析】")
        for key, value in stats.items():
            print(f"  {key}: {value:.2f} 元")
        
        return {'stats': stats, 'dept_fee': dept_fee, 'data': self.cleaned_df['费用']}
    
    def _analyze_satisfaction_wait_relation(self):
        """满意度与等待时间关系分析"""
        df = self.cleaned_df.copy()
        
        df['等待时间区间'] = pd.cut(df['等待时长'], 
                                bins=[0, 10, 20, 30, 60, float('inf')],
                                labels=['0-10分钟', '10-20分钟', '20-30分钟', '30-60分钟', '60分钟以上'])
        
        relation_stats = df.groupby('等待时间区间').agg({
            '满意度评分': ['mean', 'count'],
            '是否复诊': 'mean'
        }).reset_index()
        
        relation_stats.columns = ['等待时间区间', '平均满意度', '就诊量', '复诊率']
        relation_stats['复诊率'] = relation_stats['复诊率'] * 100
        
        correlation = df['等待时长'].corr(df['满意度评分'])
        
        print(f"\n【满意度与等待时间关系分析】")
        print(f"  等待时间与满意度相关系数: {correlation:.4f}")
        print(relation_stats.to_string(index=False))
        
        return {'stats': relation_stats, 'correlation': correlation, 'data': df}
    
    def visualize(self):
        """可视化分析"""
        print("\n========== 开始可视化分析 ==========")
        
        self._plot_department_wait_time()
        self._plot_wait_time_distribution()
        self._plot_doctor_radar()
        self._plot_satisfaction_scatter()
        
        print(f"所有图表已保存至 {self.output_dir} 目录")
    
    def _plot_department_wait_time(self):
        """科室等待时间柱状图"""
        dept_data = self.analysis_results['科室等待时间分析']
        
        fig, ax1 = plt.subplots(figsize=(12, 6))
        
        x = range(len(dept_data))
        bars = ax1.bar(x, dept_data['平均等待时间'], color='steelblue', alpha=0.7, label='平均等待时间')
        ax1.set_xlabel('科室', fontsize=12)
        ax1.set_ylabel('平均等待时间 (分钟)', color='steelblue', fontsize=12)
        ax1.tick_params(axis='y', labelcolor='steelblue')
        ax1.set_xticks(x)
        ax1.set_xticklabels(dept_data['科室'], rotation=45, ha='right')
        
        for bar, val in zip(bars, dept_data['平均等待时间']):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
                    f'{val:.1f}', ha='center', va='bottom', fontsize=9)
        
        ax2 = ax1.twinx()
        ax2.plot(x, dept_data['平均满意度'], color='red', marker='o', linewidth=2, markersize=8, label='平均满意度')
        ax2.set_ylabel('平均满意度', color='red', fontsize=12)
        ax2.tick_params(axis='y', labelcolor='red')
        ax2.set_ylim(0, 5)
        
        plt.title('各科室平均等待时间与满意度分析', fontsize=14, fontweight='bold')
        fig.legend(loc='upper right', bbox_to_anchor=(0.9, 0.95))
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, 'department_wait_time.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  科室等待时间柱状图已保存: {output_path}")
    
    def _plot_wait_time_distribution(self):
        """等待时间分布图"""
        wait_data = self.cleaned_df['等待时长']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(wait_data.dropna(), bins=40, color='steelblue', alpha=0.7, edgecolor='white')
        axes[0].axvline(wait_data.mean(), color='red', linestyle='--', linewidth=2, label=f'均值: {wait_data.mean():.1f}分钟')
        axes[0].axvline(wait_data.median(), color='green', linestyle='--', linewidth=2, label=f'中位数: {wait_data.median():.1f}分钟')
        axes[0].set_xlabel('等待时间 (分钟)', fontsize=12)
        axes[0].set_ylabel('就诊人数', fontsize=12)
        axes[0].set_title('等待时间分布直方图', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        axes[1].boxplot(wait_data.dropna(), vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', color='steelblue'),
                       medianprops=dict(color='red', linewidth=2))
        axes[1].set_ylabel('等待时间 (分钟)', fontsize=12)
        axes[1].set_title('等待时间箱线图', fontsize=14, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, 'wait_time_distribution.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  等待时间分布图已保存: {output_path}")
    
    def _plot_doctor_radar(self):
        """医生效率雷达图"""
        doctor_stats = self.analysis_results['医生效率分析'].copy()
        top_doctors = doctor_stats.nlargest(10, '接诊量')
        
        metrics = ['接诊量', '平均满意度', '效率评分']
        
        fig = plt.figure(figsize=(14, 8))
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        max_patients = doctor_stats['接诊量'].max()
        min_wait = doctor_stats['平均等待时间'].min()
        max_wait = doctor_stats['平均等待时间'].max()
        
        for idx, (_, doctor) in enumerate(top_doctors.head(6).iterrows()):
            ax = fig.add_subplot(2, 3, idx + 1, polar=True)
            
            efficiency_score = 1 - (doctor['平均等待时间'] - min_wait) / (max_wait - min_wait + 0.001)
            
            values = [
                doctor['接诊量'] / max_patients,
                doctor['平均满意度'] / 5,
                efficiency_score
            ]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=doctor['医生ID'])
            ax.fill(angles, values, alpha=0.25)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(metrics, fontsize=10)
            ax.set_ylim(0, 1)
            ax.set_title(f"医生 {doctor['医生ID']}\n接诊{int(doctor['接诊量'])}人", fontsize=11, fontweight='bold')
        
        plt.suptitle('医生效率雷达图 (Top 6)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, 'doctor_radar.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  医生效率雷达图已保存: {output_path}")
    
    def _plot_satisfaction_scatter(self):
        """满意度散点图"""
        df = self.cleaned_df.copy()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        scatter1 = axes[0].scatter(df['等待时长'], df['满意度评分'], 
                                  c=df['费用'], cmap='RdYlGn', 
                                  alpha=0.6, s=50, edgecolors='white', linewidth=0.5)
        axes[0].set_xlabel('等待时间 (分钟)', fontsize=12)
        axes[0].set_ylabel('满意度评分', fontsize=12)
        axes[0].set_title('满意度 vs 等待时间', fontsize=14, fontweight='bold')
        cbar1 = plt.colorbar(scatter1, ax=axes[0])
        cbar1.set_label('费用 (元)', fontsize=11)
        
        z = np.polyfit(df['等待时长'], df['满意度评分'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df['等待时长'].min(), df['等待时长'].max(), 100)
        axes[0].plot(x_line, p(x_line), 'r--', linewidth=2, label=f'趋势线')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        relation_data = self.analysis_results['满意度等待关系']['stats']
        x_pos = range(len(relation_data))
        width = 0.35
        
        bars1 = axes[1].bar([i - width/2 for i in x_pos], relation_data['平均满意度'], 
                           width, label='平均满意度', color='steelblue', alpha=0.7)
        
        ax2 = axes[1].twinx()
        bars2 = ax2.bar([i + width/2 for i in x_pos], relation_data['就诊量'], 
                       width, label='就诊量', color='coral', alpha=0.7)
        
        axes[1].set_xlabel('等待时间区间', fontsize=12)
        axes[1].set_ylabel('平均满意度', color='steelblue', fontsize=12)
        ax2.set_ylabel('就诊量', color='coral', fontsize=12)
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels(relation_data['等待时间区间'], rotation=45, ha='right')
        axes[1].set_title('各等待时间区间的满意度与就诊量', fontsize=14, fontweight='bold')
        
        axes[1].legend(loc='upper left')
        ax2.legend(loc='upper right')
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, 'satisfaction_scatter.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  满意度散点图已保存: {output_path}")
    
    def generate_report(self):
        """生成分析报告"""
        print("\n========== 生成分析报告 ==========")
        
        report = []
        report.append("=" * 60)
        report.append("医院门诊效率分析报告")
        report.append("=" * 60)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        report.append("一、数据概览")
        report.append("-" * 40)
        report.append(f"  总就诊量: {len(self.cleaned_df)}")
        report.append(f"  科室数量: {self.cleaned_df['科室'].nunique()}")
        report.append(f"  医生数量: {self.cleaned_df['医生ID'].nunique()}")
        report.append(f"  复诊率: {self.cleaned_df['是否复诊'].mean()*100:.1f}%")
        report.append("")
        
        report.append("二、等待时间分析")
        report.append("-" * 40)
        report.append(f"  平均等待时间: {self.cleaned_df['等待时长'].mean():.2f} 分钟")
        report.append(f"  中位数等待时间: {self.cleaned_df['等待时长'].median():.2f} 分钟")
        
        dept_data = self.analysis_results['科室等待时间分析']
        max_wait_dept = dept_data.loc[dept_data['平均等待时间'].idxmax()]
        min_wait_dept = dept_data.loc[dept_data['平均等待时间'].idxmin()]
        report.append(f"  等待时间最长科室: {max_wait_dept['科室']} ({max_wait_dept['平均等待时间']:.1f}分钟)")
        report.append(f"  等待时间最短科室: {min_wait_dept['科室']} ({min_wait_dept['平均等待时间']:.1f}分钟)")
        report.append("")
        
        report.append("三、医生效率分析")
        report.append("-" * 40)
        doctor_stats = self.analysis_results['医生效率分析']
        report.append(f"  人均接诊量: {doctor_stats['接诊量'].mean():.2f} 人")
        report.append(f"  最高接诊量: {doctor_stats['接诊量'].max()} 人")
        report.append(f"  平均满意度: {doctor_stats['平均满意度'].mean():.2f}")
        report.append("")
        
        report.append("四、费用分析")
        report.append("-" * 40)
        fee_stats = self.analysis_results['费用分布分析']['stats']
        report.append(f"  平均费用: {fee_stats['平均费用']:.2f} 元")
        report.append(f"  中位数费用: {fee_stats['中位数费用']:.2f} 元")
        report.append(f"  费用范围: {fee_stats['最低费用']:.2f} - {fee_stats['最高费用']:.2f} 元")
        report.append("")
        
        report.append("五、满意度与等待时间关系")
        report.append("-" * 40)
        correlation = self.analysis_results['满意度等待关系']['correlation']
        report.append(f"  相关系数: {correlation:.4f}")
        if correlation < -0.3:
            report.append("  结论: 等待时间与满意度呈明显负相关，建议优化就诊流程")
        elif correlation < 0:
            report.append("  结论: 等待时间与满意度呈弱负相关")
        else:
            report.append("  结论: 等待时间与满意度无明显相关")
        report.append("")
        
        report.append("六、优化建议")
        report.append("-" * 40)
        report.append("  1. 建议增加高峰时段医生配置，缩短患者等待时间")
        report.append("  2. 优化挂号系统，实现分时段预约，减少集中排队")
        report.append("  3. 对等待时间较长的科室进行流程优化")
        report.append("  4. 建立患者满意度反馈机制，持续改进服务质量")
        report.append("  5. 推广线上问诊，分流轻症患者")
        report.append("")
        
        report.append("=" * 60)
        report.append("报告结束")
        report.append("=" * 60)
        
        report_text = "\n".join(report)
        
        output_path = os.path.join(self.output_dir, 'analysis_report.txt')
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\n分析报告已保存: {output_path}")
        
        return report_text
    
    def run_analysis(self, data_path=None, use_sample=True):
        """运行完整分析流程"""
        print("\n" + "=" * 60)
        print("医院门诊效率分析系统")
        print("=" * 60)
        
        if use_sample:
            self.create_sample_data()
        else:
            self.load_data(data_path)
        
        self.clean_data()
        self.analyze_data()
        self.visualize()
        self.generate_report()
        
        print("\n" + "=" * 60)
        print("分析完成！")
        print("=" * 60)


def main():
    """主函数"""
    analyzer = HospitalOutpatientAnalyzer()
    analyzer.run_analysis(use_sample=True)


if __name__ == '__main__':
    main()
