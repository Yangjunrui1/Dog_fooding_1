import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime
import os

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False


class HospitalOutpatientAnalyzer:
    def __init__(self):
        self.df = None
        self.cleaned_df = None
        self.output_dir = 'hospital_output'
        os.makedirs(self.output_dir, exist_ok=True)

    def load_data(self, data):
        if isinstance(data, str) and data.endswith('.xlsx'):
            self.df = pd.read_excel(data)
        elif isinstance(data, str) and data.endswith('.csv'):
            self.df = pd.read_csv(data)
        else:
            self.df = pd.DataFrame(data)
        print(f"原始数据加载完成，共 {len(self.df)} 条记录")

    def clean_data(self):
        print("开始数据清洗...")
        df = self.df.copy()

        df = df.drop_duplicates(subset=['就诊编号'], keep='first')
        print(f"去重后剩余 {len(df)} 条记录")

        time_columns = ['挂号时间', '就诊时间', '结束时间']
        for col in time_columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

        df['等待时长'] = df['等待时长'].apply(
            lambda x: np.nan if x < 0 or x > 180 else x
        )
        wait_mean = df['等待时长'].mean()
        df['等待时长'] = df['等待时长'].fillna(wait_mean)

        rating_mean = df['满意度评分'].mean()
        df['满意度评分'] = df['满意度评分'].fillna(rating_mean)

        df['是否复诊'] = df['是否复诊'].apply(
            lambda x: 1 if str(x).lower() in ['是', 'true', '1', 'yes', '复诊'] else 0
        )

        self.cleaned_df = df
        cleaned_path = os.path.join(self.output_dir, '清洗后数据.xlsx')
        self.cleaned_df.to_excel(cleaned_path, index=False)
        print(f"数据清洗完成，已保存至 {cleaned_path}")

    def analyze_data(self):
        print("开始数据分析...")
        df = self.cleaned_df

        df['实际就诊时长'] = (df['结束时间'] - df['就诊时间']).dt.total_seconds() / 60
        df['实际就诊时长'] = df['实际就诊时长'].clip(lower=0)

        department_stats = df.groupby('科室').agg({
            '就诊编号': 'count',
            '等待时长': 'mean',
            '满意度评分': 'mean',
            '费用': 'mean'
        }).rename(columns={
            '就诊编号': '就诊人数',
            '等待时长': '平均等待时间',
            '满意度评分': '平均满意度',
            '费用': '平均费用'
        }).round(2)

        doctor_stats = df.groupby('医生ID').agg({
            '就诊编号': 'count',
            '等待时长': 'mean',
            '满意度评分': 'mean',
            '实际就诊时长': 'mean'
        }).rename(columns={
            '就诊编号': '接诊人数',
            '等待时长': '患者平均等待时间',
            '满意度评分': '平均满意度',
            '实际就诊时长': '平均接诊时长'
        }).round(2)

        satisfaction_corr = df['等待时长'].corr(df['满意度评分'])

        cost_stats = df['费用'].describe().round(2)

        self.analysis_results = {
            'department_stats': department_stats,
            'doctor_stats': doctor_stats,
            'satisfaction_corr': satisfaction_corr,
            'cost_stats': cost_stats,
            'avg_wait_time': df['等待时长'].mean().round(2),
            'avg_satisfaction': df['满意度评分'].mean().round(2),
            'return_visit_rate': (df['是否复诊'].mean() * 100).round(2)
        }

        print(f"整体平均等待时间: {self.analysis_results['avg_wait_time']} 分钟")
        print(f"整体平均满意度: {self.analysis_results['avg_satisfaction']} 分")
        print(f"复诊率: {self.analysis_results['return_visit_rate']}%")
        print(f"等待时间与满意度相关系数: {satisfaction_corr:.2f}")

    def visualize(self):
        print("开始生成可视化图表...")
        df = self.cleaned_df
        dept_stats = self.analysis_results['department_stats'].sort_values('平均等待时间', ascending=False)
        doctor_stats = self.analysis_results['doctor_stats']

        plt.figure(figsize=(12, 6))
        dept_stats['平均等待时间'].plot(kind='bar', color='#E91E63')
        plt.title('各科室平均等待时间对比', fontsize=14, pad=20)
        plt.xlabel('科室', fontsize=12)
        plt.ylabel('平均等待时间(分钟)', fontsize=12)
        plt.xticks(rotation=45)
        for i, v in enumerate(dept_stats['平均等待时间']):
            plt.text(i, v + 1, str(v), ha='center')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '科室等待时间柱状图.png'), dpi=300, bbox_inches='tight')
        plt.close()

        plt.figure(figsize=(10, 6))
        plt.hist(df['等待时长'], bins=30, color='#9C27B0', edgecolor='black', alpha=0.7)
        plt.axvline(df['等待时长'].mean(), color='red', linestyle='--', label=f'均值: {df["等待时长"].mean():.2f}分钟')
        plt.title('患者等待时间分布', fontsize=14, pad=20)
        plt.xlabel('等待时间(分钟)', fontsize=12)
        plt.ylabel('患者人数', fontsize=12)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '等待时间分布图.png'), dpi=300)
        plt.close()

        top_doctors = doctor_stats.sort_values('接诊人数', ascending=False).head(5)
        categories = ['接诊人数', '等待效率', '满意度', '接诊时长']
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))

        fig, axes = plt.subplots(1, 3, subplot_kw=dict(projection='polar'), figsize=(15, 5))

        for i, (doctor_id, doctor_data) in enumerate(top_doctors.head(3).iterrows()):
            values = [
                doctor_data['接诊人数'] / top_doctors['接诊人数'].max() * 5,
                (120 - doctor_data['患者平均等待时间']) / 120 * 5,
                doctor_data['平均满意度'],
                (30 - doctor_data['平均接诊时长']) / 30 * 5
            ]
            values = [max(0, min(v, 5)) for v in values]
            values = np.concatenate((values, [values[0]]))
            axes[i].plot(angles, values, 'o-', linewidth=2)
            axes[i].fill(angles, values, alpha=0.25)
            axes[i].set_xticks(angles[:-1])
            axes[i].set_xticklabels(categories)
            axes[i].set_ylim(0, 5)
            axes[i].set_title(f'医生{doctor_id}效率雷达图')

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '医生效率雷达图.png'), dpi=300)
        plt.close()

        plt.figure(figsize=(10, 6))
        plt.scatter(df['等待时长'], df['满意度评分'], alpha=0.6, c='#00BCD4', s=50)
        z = np.polyfit(df['等待时长'], df['满意度评分'], 1)
        p = np.poly1d(z)
        plt.plot(df['等待时长'], p(df['等待时长']), "r--", label='趋势线')
        plt.title(f'满意度 vs 等待时间 (相关系数: {self.analysis_results["satisfaction_corr"]:.2f})', fontsize=14, pad=20)
        plt.xlabel('等待时间(分钟)', fontsize=12)
        plt.ylabel('满意度评分', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '满意度散点图.png'), dpi=300)
        plt.close()

        print("所有图表生成完成")

    def generate_report(self):
        report_path = os.path.join(self.output_dir, '分析报告.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("          医院门诊效率分析报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("一、总体门诊概览\n")
            f.write("-" * 40 + "\n")
            f.write(f"总就诊人次: {len(self.cleaned_df)} 人次\n")
            f.write(f"平均等待时间: {self.analysis_results['avg_wait_time']} 分钟\n")
            f.write(f"平均满意度: {self.analysis_results['avg_satisfaction']} 分\n")
            f.write(f"复诊率: {self.analysis_results['return_visit_rate']}%\n")
            f.write(f"等待时间与满意度相关系数: {self.analysis_results['satisfaction_corr']:.2f}\n\n")

            f.write("二、各科室统计详情\n")
            f.write("-" * 40 + "\n")
            f.write(self.analysis_results['department_stats'].to_string() + "\n\n")

            f.write("三、医生接诊效率TOP5\n")
            f.write("-" * 40 + "\n")
            f.write(self.analysis_results['doctor_stats'].sort_values('接诊人数', ascending=False).head(5).to_string() + "\n\n")

            f.write("四、费用分布统计\n")
            f.write("-" * 40 + "\n")
            f.write(self.analysis_results['cost_stats'].to_string() + "\n")

            f.write("\n" + "=" * 60 + "\n")
            f.write("                  报告结束\n")
            f.write("=" * 60 + "\n")

        print(f"分析报告已生成: {report_path}")

    def run(self, data):
        self.load_data(data)
        self.clean_data()
        self.analyze_data()
        self.visualize()
        self.generate_report()
        print("\n医院门诊效率分析完成！")


if __name__ == "__main__":
    sample_data = {
        '就诊编号': [f'PAT{i:04d}' for i in range(1, 201)],
        '患者ID': np.random.randint(1000, 5000, 200),
        '科室': np.random.choice(['内科', '外科', '儿科', '妇科', '骨科', '眼科', '口腔科', '皮肤科'], 200),
        '医生ID': np.random.randint(1, 31, 200),
        '挂号时间': pd.date_range('2024-01-01 08:00:00', periods=200, freq='5min'),
        '就诊时间': pd.date_range('2024-01-01 08:15:00', periods=200, freq='5min'),
        '结束时间': pd.date_range('2024-01-01 08:25:00', periods=200, freq='5min'),
        '等待时长': np.random.uniform(-10, 200, 200),
        '费用': np.random.uniform(50, 500, 200).round(2),
        '是否复诊': np.random.choice(['是', '否'], 200, p=[0.3, 0.7]),
        '满意度评分': np.random.choice([1, 2, 3, 4, 5, np.nan], 200, p=[0.05, 0.1, 0.15, 0.3, 0.3, 0.1])
    }

    analyzer = HospitalOutpatientAnalyzer()
    analyzer.run(sample_data)
