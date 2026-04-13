import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime
import os

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False


class RideHailingAnalyzer:
    def __init__(self):
        self.df = None
        self.cleaned_df = None
        self.output_dir = 'ride_hailing_output'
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

        df = df.drop_duplicates(subset=['订单ID'], keep='first')
        print(f"去重后剩余 {len(df)} 条记录")

        time_columns = ['下单时间', '接单时间', '上车时间', '完成时间']
        for col in time_columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

        df['行驶距离'] = df['行驶距离'].apply(lambda x: 1 if x <= 0 else x)

        df['是否取消'] = df['是否取消'].apply(
            lambda x: 1 if str(x).lower() in ['是', 'true', '1', 'yes', '取消'] else 0
        )

        rating_mean = df['用户评分'].mean()
        df['用户评分'] = df['用户评分'].fillna(rating_mean)

        self.cleaned_df = df
        cleaned_path = os.path.join(self.output_dir, '清洗后数据.xlsx')
        self.cleaned_df.to_excel(cleaned_path, index=False)
        print(f"数据清洗完成，已保存至 {cleaned_path}")

    def analyze_data(self):
        print("开始数据分析...")
        df = self.cleaned_df

        df['接单响应时间'] = (df['接单时间'] - df['下单时间']).dt.total_seconds() / 60
        df['接单响应时间'] = df['接单响应时间'].clip(lower=0)

        df['行程时长'] = (df['完成时间'] - df['上车时间']).dt.total_seconds() / 60
        df['行程时长'] = df['行程时长'].clip(lower=0)

        area_stats = df.groupby('上车地点').agg({
            '订单ID': 'count',
            '是否取消': 'mean'
        }).rename(columns={'订单ID': '订单量', '是否取消': '取消率'})
        area_stats['取消率'] = (area_stats['取消率'] * 100).round(2)

        driver_stats = df.groupby('司机ID').agg({
            '订单ID': 'count',
            '是否取消': 'mean',
            '用户评分': 'mean'
        }).rename(columns={'订单ID': '接单量', '是否取消': '取消率'})
        driver_stats['取消率'] = (driver_stats['取消率'] * 100).round(2)

        high_cancel_drivers = driver_stats[driver_stats['取消率'] > 20].sort_values('取消率', ascending=False)

        self.analysis_results = {
            'avg_response_time': df['接单响应时间'].mean().round(2),
            'avg_trip_duration': df['行程时长'].mean().round(2),
            'area_stats': area_stats,
            'driver_stats': driver_stats,
            'high_cancel_drivers': high_cancel_drivers
        }

        print(f"平均接单响应时间: {self.analysis_results['avg_response_time']} 分钟")
        print(f"平均行程时长: {self.analysis_results['avg_trip_duration']} 分钟")
        print(f"高取消率司机共 {len(high_cancel_drivers)} 人")

    def visualize(self):
        print("开始生成可视化图表...")
        df = self.cleaned_df
        area_stats = self.analysis_results['area_stats']
        driver_stats = self.analysis_results['driver_stats']

        plt.figure(figsize=(12, 6))
        area_stats['订单量'].plot(kind='bar', color='#4CAF50')
        plt.title('各区域订单量分布', fontsize=14, pad=20)
        plt.xlabel('区域', fontsize=12)
        plt.ylabel('订单量', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '区域订单量柱状图.png'), dpi=300, bbox_inches='tight')
        plt.close()

        plt.figure(figsize=(10, 6))
        response_times = df['接单响应时间'].dropna()
        plt.hist(response_times, bins=30, color='#2196F3', edgecolor='black', alpha=0.7)
        plt.axvline(response_times.mean(), color='red', linestyle='--', label=f'均值: {response_times.mean():.2f}分钟')
        plt.title('接单响应时间分布', fontsize=14, pad=20)
        plt.xlabel('响应时间(分钟)', fontsize=12)
        plt.ylabel('订单数', fontsize=12)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '响应时间分布图.png'), dpi=300)
        plt.close()

        top_drivers = driver_stats.sort_values('接单量', ascending=False).head(5)
        categories = ['接单量', '准时率', '评分']
        driver_names = [f'司机{idx}' for idx in top_drivers.index[:3]]

        fig, axes = plt.subplots(1, 3, subplot_kw=dict(projection='polar'), figsize=(15, 5))
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))

        for i, (driver_id, driver_data) in enumerate(top_drivers.head(3).iterrows()):
            values = [
                driver_data['接单量'] / top_drivers['接单量'].max() * 5,
                (100 - driver_data['取消率']) / 100 * 5,
                driver_data['用户评分']
            ]
            values = np.concatenate((values, [values[0]]))
            axes[i].plot(angles, values, 'o-', linewidth=2)
            axes[i].fill(angles, values, alpha=0.25)
            axes[i].set_xticks(angles[:-1])
            axes[i].set_xticklabels(categories)
            axes[i].set_ylim(0, 5)
            axes[i].set_title(f'司机{driver_id}效率雷达图')

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '司机效率雷达图.png'), dpi=300)
        plt.close()

        plt.figure(figsize=(10, 6))
        completed_df = df[df['是否取消'] == 0]
        plt.scatter(completed_df['行驶距离'], completed_df['订单金额'], alpha=0.6, c='#FF5722', s=50)
        z = np.polyfit(completed_df['行驶距离'], completed_df['订单金额'], 1)
        p = np.poly1d(z)
        plt.plot(completed_df['行驶距离'], p(completed_df['行驶距离']), "r--", label='趋势线')
        plt.title('订单金额 vs 行驶距离散点图', fontsize=14, pad=20)
        plt.xlabel('行驶距离(km)', fontsize=12)
        plt.ylabel('订单金额(元)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '金额距离散点图.png'), dpi=300)
        plt.close()

        print("所有图表生成完成")

    def generate_report(self):
        report_path = os.path.join(self.output_dir, '分析报告.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("          网约车运营效率分析报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("一、总体运营概览\n")
            f.write("-" * 40 + "\n")
            f.write(f"总订单数: {len(self.cleaned_df)} 单\n")
            f.write(f"平均接单响应时间: {self.analysis_results['avg_response_time']} 分钟\n")
            f.write(f"平均行程时长: {self.analysis_results['avg_trip_duration']} 分钟\n")
            f.write(f"总取消率: {(self.cleaned_df['是否取消'].mean() * 100):.2f}%\n\n")

            f.write("二、各区域订单统计\n")
            f.write("-" * 40 + "\n")
            f.write(self.analysis_results['area_stats'].to_string() + "\n\n")

            f.write("三、司机效率统计\n")
            f.write("-" * 40 + "\n")
            f.write(f"司机总数: {len(self.analysis_results['driver_stats'])} 人\n")
            f.write(f"人均接单量: {self.analysis_results['driver_stats']['接单量'].mean():.1f} 单\n")
            f.write(f"平均评分: {self.analysis_results['driver_stats']['用户评分'].mean():.2f} 分\n\n")

            f.write("四、高取消率司机名单(取消率>20%)\n")
            f.write("-" * 40 + "\n")
            if len(self.analysis_results['high_cancel_drivers']) > 0:
                f.write(self.analysis_results['high_cancel_drivers'].to_string() + "\n")
            else:
                f.write("无高取消率司机\n")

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
        print("\n网约车运营效率分析完成！")


if __name__ == "__main__":
    sample_data = {
        '订单ID': [f'ORD{i:04d}' for i in range(1, 101)],
        '司机ID': np.random.randint(1, 21, 100),
        '上车地点': np.random.choice(['朝阳区', '海淀区', '东城区', '西城区', '丰台区', '通州区'], 100),
        '下车地点': np.random.choice(['朝阳区', '海淀区', '东城区', '西城区', '丰台区', '通州区'], 100),
        '下单时间': pd.date_range('2024-01-01 08:00:00', periods=100, freq='15min'),
        '接单时间': pd.date_range('2024-01-01 08:01:00', periods=100, freq='15min'),
        '上车时间': pd.date_range('2024-01-01 08:05:00', periods=100, freq='15min'),
        '完成时间': pd.date_range('2024-01-01 08:25:00', periods=100, freq='15min'),
        '行驶距离': np.random.uniform(-1, 20, 100),
        '订单金额': np.random.uniform(10, 100, 100).round(2),
        '是否取消': np.random.choice(['是', '否'], 100, p=[0.1, 0.9]),
        '用户评分': np.random.choice([1, 2, 3, 4, 5, np.nan], 100, p=[0.05, 0.05, 0.1, 0.3, 0.4, 0.1])
    }

    analyzer = RideHailingAnalyzer()
    analyzer.run(sample_data)
