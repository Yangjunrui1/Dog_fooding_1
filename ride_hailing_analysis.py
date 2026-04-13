# -*- coding: utf-8 -*-
"""
网约车运营效率分析脚本
功能：对网约车订单数据进行清洗、分析与可视化，帮助平台优化司机调度与订单分配效率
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

class RideHailingAnalyzer:
    """网约车运营效率分析器"""
    
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.df = None
        self.cleaned_df = None
        self.analysis_results = {}
        self.output_dir = 'output_ride_hailing'
        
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
        
        regions = ['朝阳区', '海淀区', '东城区', '西城区', '丰台区', '通州区', '大兴区']
        driver_ids = [f'D{str(i).zfill(4)}' for i in range(1, 51)]
        
        data = {
            '订单ID': [f'O{str(i).zfill(6)}' for i in range(1, n_samples + 1)],
            '司机ID': np.random.choice(driver_ids, n_samples),
            '上车地点': np.random.choice(regions, n_samples),
            '下车地点': np.random.choice(regions, n_samples),
            '下单时间': pd.date_range('2024-01-01', periods=n_samples, freq='10min'),
            '接单时间': None,
            '上车时间': None,
            '完成时间': None,
            '行驶距离': np.random.uniform(1, 30, n_samples),
            '订单金额': None,
            '是否取消': np.random.choice([0, 1, '是', '否', 'Y', 'N'], n_samples, p=[0.85, 0.05, 0.03, 0.03, 0.02, 0.02]),
            '用户评分': np.random.choice([1, 2, 3, 4, 5, np.nan], n_samples, p=[0.02, 0.03, 0.1, 0.25, 0.55, 0.05])
        }
        
        base_times = data['下单时间']
        response_times = np.random.exponential(3, n_samples)
        wait_times = np.random.exponential(5, n_samples)
        trip_times = data['行驶距离'] * np.random.uniform(2, 4, n_samples)
        
        data['接单时间'] = base_times + pd.to_timedelta(response_times, unit='m')
        data['上车时间'] = data['接单时间'] + pd.to_timedelta(wait_times, unit='m')
        data['完成时间'] = data['上车时间'] + pd.to_timedelta(trip_times, unit='m')
        data['订单金额'] = (data['行驶距离'] * np.random.uniform(2.5, 3.5, n_samples) + np.random.uniform(5, 15, n_samples)).round(1)
        
        data['行驶距离'] = np.where(np.random.random(n_samples) < 0.02, 0, data['行驶距离'])
        
        self.df = pd.DataFrame(data)
        print(f"示例数据创建成功，共 {len(self.df)} 条记录")
        return self.df
    
    def clean_data(self):
        """数据清洗"""
        print("\n========== 开始数据清洗 ==========")
        self.cleaned_df = self.df.copy()
        
        print(f"原始数据量: {len(self.cleaned_df)} 条")
        
        self.cleaned_df = self.cleaned_df.drop_duplicates(subset=['订单ID'], keep='first')
        print(f"去重后数据量: {len(self.cleaned_df)} 条")
        
        time_columns = ['下单时间', '接单时间', '上车时间', '完成时间']
        for col in time_columns:
            if col in self.cleaned_df.columns:
                self.cleaned_df[col] = pd.to_datetime(self.cleaned_df[col], errors='coerce')
        print("时间格式统一完成")
        
        if '行驶距离' in self.cleaned_df.columns:
            invalid_distance = (self.cleaned_df['行驶距离'] <= 0).sum()
            self.cleaned_df.loc[self.cleaned_df['行驶距离'] <= 0, '行驶距离'] = 1
            print(f"修正行驶距离≤0的记录: {invalid_distance} 条")
        
        if '是否取消' in self.cleaned_df.columns:
            cancel_mapping = {'是': 1, 'Y': 1, 'y': 1, '否': 0, 'N': 0, 'n': 0, True: 1, False: 0}
            self.cleaned_df['是否取消'] = self.cleaned_df['是否取消'].map(lambda x: cancel_mapping.get(x, x))
            self.cleaned_df['是否取消'] = pd.to_numeric(self.cleaned_df['是否取消'], errors='coerce').fillna(0).astype(int)
            print(f"是否取消字段统一为0/1完成")
        
        if '用户评分' in self.cleaned_df.columns:
            missing_ratings = self.cleaned_df['用户评分'].isna().sum()
            mean_rating = self.cleaned_df['用户评分'].mean()
            self.cleaned_df['用户评分'] = self.cleaned_df['用户评分'].fillna(round(mean_rating, 1))
            print(f"缺失评分填充均值: {missing_ratings} 条, 均值: {mean_rating:.2f}")
        
        output_path = os.path.join(self.output_dir, 'cleaned_data.xlsx')
        self.cleaned_df.to_excel(output_path, index=False)
        print(f"清洗后数据已保存: {output_path}")
        
        return self.cleaned_df
    
    def analyze_data(self):
        """数据分析"""
        print("\n========== 开始数据分析 ==========")
        
        if self.cleaned_df is None:
            raise ValueError("请先执行数据清洗")
        
        self.analysis_results['响应时间分析'] = self._analyze_response_time()
        self.analysis_results['行程时长分析'] = self._analyze_trip_duration()
        self.analysis_results['区域订单分析'] = self._analyze_region_orders()
        self.analysis_results['司机效率分析'] = self._analyze_driver_efficiency()
        self.analysis_results['高取消率司机'] = self._identify_high_cancel_drivers()
        
        return self.analysis_results
    
    def _analyze_response_time(self):
        """接单响应时间分析"""
        df = self.cleaned_df.copy()
        df['响应时间'] = (df['接单时间'] - df['下单时间']).dt.total_seconds() / 60
        
        stats = {
            '平均响应时间': df['响应时间'].mean(),
            '中位数响应时间': df['响应时间'].median(),
            '最大响应时间': df['响应时间'].max(),
            '最小响应时间': df['响应时间'].min(),
            '响应时间标准差': df['响应时间'].std()
        }
        
        print(f"\n【接单响应时间分析】")
        for key, value in stats.items():
            print(f"  {key}: {value:.2f} 分钟")
        
        return {'stats': stats, 'data': df['响应时间']}
    
    def _analyze_trip_duration(self):
        """行程时长分析"""
        df = self.cleaned_df.copy()
        df['行程时长'] = (df['完成时间'] - df['上车时间']).dt.total_seconds() / 60
        
        stats = {
            '平均行程时长': df['行程时长'].mean(),
            '中位数行程时长': df['行程时长'].median(),
            '最大行程时长': df['行程时长'].max(),
            '最小行程时长': df['行程时长'].min()
        }
        
        print(f"\n【行程时长分析】")
        for key, value in stats.items():
            print(f"  {key}: {value:.2f} 分钟")
        
        return {'stats': stats, 'data': df['行程时长']}
    
    def _analyze_region_orders(self):
        """各区域订单量与取消率分析"""
        region_stats = self.cleaned_df.groupby('上车地点').agg({
            '订单ID': 'count',
            '是否取消': 'mean',
            '订单金额': 'mean'
        }).rename(columns={
            '订单ID': '订单量',
            '是否取消': '取消率',
            '订单金额': '平均金额'
        }).reset_index()
        
        region_stats['取消率'] = region_stats['取消率'] * 100
        
        print(f"\n【各区域订单分析】")
        print(region_stats.to_string(index=False))
        
        return region_stats
    
    def _analyze_driver_efficiency(self):
        """司机人均接单量分析"""
        driver_stats = self.cleaned_df.groupby('司机ID').agg({
            '订单ID': 'count',
            '是否取消': 'mean',
            '用户评分': 'mean',
            '订单金额': 'sum'
        }).rename(columns={
            '订单ID': '接单量',
            '是否取消': '取消率',
            '用户评分': '平均评分',
            '订单金额': '总金额'
        }).reset_index()
        
        driver_stats['取消率'] = driver_stats['取消率'] * 100
        
        avg_orders = driver_stats['接单量'].mean()
        print(f"\n【司机效率分析】")
        print(f"  司机人均接单量: {avg_orders:.2f} 单")
        print(f"  最高接单司机: {driver_stats.loc[driver_stats['接单量'].idxmax(), '司机ID']} ({driver_stats['接单量'].max()} 单)")
        
        return driver_stats
    
    def _identify_high_cancel_drivers(self):
        """识别高取消率司机"""
        driver_stats = self.cleaned_df.groupby('司机ID').agg({
            '订单ID': 'count',
            '是否取消': 'sum'
        }).rename(columns={
            '订单ID': '总订单',
            '是否取消': '取消订单'
        }).reset_index()
        
        driver_stats['取消率'] = (driver_stats['取消订单'] / driver_stats['总订单']) * 100
        high_cancel_drivers = driver_stats[driver_stats['取消率'] > 10].sort_values('取消率', ascending=False)
        
        print(f"\n【高取消率司机识别】(取消率>10%)")
        if len(high_cancel_drivers) > 0:
            print(high_cancel_drivers.to_string(index=False))
        else:
            print("  未发现取消率超过10%的司机")
        
        return high_cancel_drivers
    
    def visualize(self):
        """可视化分析"""
        print("\n========== 开始可视化分析 ==========")
        
        self._plot_region_orders()
        self._plot_response_time_distribution()
        self._plot_driver_radar()
        self._plot_amount_distance_scatter()
        
        print(f"所有图表已保存至 {self.output_dir} 目录")
    
    def _plot_region_orders(self):
        """区域订单量柱状图"""
        region_data = self.analysis_results['区域订单分析']
        
        fig, ax1 = plt.subplots(figsize=(12, 6))
        
        x = range(len(region_data))
        bars = ax1.bar(x, region_data['订单量'], color='steelblue', alpha=0.7, label='订单量')
        ax1.set_xlabel('区域', fontsize=12)
        ax1.set_ylabel('订单量', color='steelblue', fontsize=12)
        ax1.tick_params(axis='y', labelcolor='steelblue')
        ax1.set_xticks(x)
        ax1.set_xticklabels(region_data['上车地点'], rotation=45, ha='right')
        
        for bar, val in zip(bars, region_data['订单量']):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    str(int(val)), ha='center', va='bottom', fontsize=9)
        
        ax2 = ax1.twinx()
        ax2.plot(x, region_data['取消率'], color='red', marker='o', linewidth=2, label='取消率(%)')
        ax2.set_ylabel('取消率 (%)', color='red', fontsize=12)
        ax2.tick_params(axis='y', labelcolor='red')
        
        plt.title('各区域订单量与取消率分析', fontsize=14, fontweight='bold')
        fig.legend(loc='upper right', bbox_to_anchor=(0.9, 0.95))
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, 'region_orders.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  区域订单量柱状图已保存: {output_path}")
    
    def _plot_response_time_distribution(self):
        """响应时间分布图"""
        response_data = self.analysis_results['响应时间分析']['data']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(response_data.dropna(), bins=50, color='steelblue', alpha=0.7, edgecolor='white')
        axes[0].axvline(response_data.mean(), color='red', linestyle='--', linewidth=2, label=f'均值: {response_data.mean():.1f}分钟')
        axes[0].axvline(response_data.median(), color='green', linestyle='--', linewidth=2, label=f'中位数: {response_data.median():.1f}分钟')
        axes[0].set_xlabel('响应时间 (分钟)', fontsize=12)
        axes[0].set_ylabel('订单数量', fontsize=12)
        axes[0].set_title('响应时间分布直方图', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        axes[1].boxplot(response_data.dropna(), vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', color='steelblue'),
                       medianprops=dict(color='red', linewidth=2))
        axes[1].set_ylabel('响应时间 (分钟)', fontsize=12)
        axes[1].set_title('响应时间箱线图', fontsize=14, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, 'response_time_distribution.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  响应时间分布图已保存: {output_path}")
    
    def _plot_driver_radar(self):
        """司机效率雷达图"""
        driver_stats = self.analysis_results['司机效率分析'].copy()
        top_drivers = driver_stats.nlargest(10, '接单量')
        
        metrics = ['接单量', '平均评分', '准时率']
        
        fig = plt.figure(figsize=(12, 8))
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        for idx, (_, driver) in enumerate(top_drivers.head(5).iterrows()):
            ax = fig.add_subplot(2, 3, idx + 1, polar=True)
            
            max_orders = driver_stats['接单量'].max()
            values = [
                driver['接单量'] / max_orders,
                driver['平均评分'] / 5,
                1 - driver['取消率'] / 100
            ]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=driver['司机ID'])
            ax.fill(angles, values, alpha=0.25)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(metrics, fontsize=10)
            ax.set_ylim(0, 1)
            ax.set_title(f"司机 {driver['司机ID']}\n接单{int(driver['接单量'])}单", fontsize=11, fontweight='bold')
        
        plt.suptitle('司机效率雷达图 (Top 5)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, 'driver_radar.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  司机效率雷达图已保存: {output_path}")
    
    def _plot_amount_distance_scatter(self):
        """金额vs距离散点图"""
        df = self.cleaned_df.copy()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        scatter = ax.scatter(df['行驶距离'], df['订单金额'], 
                           c=df['用户评分'], cmap='RdYlGn', 
                           alpha=0.6, s=50, edgecolors='white', linewidth=0.5)
        
        z = np.polyfit(df['行驶距离'], df['订单金额'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df['行驶距离'].min(), df['行驶距离'].max(), 100)
        ax.plot(x_line, p(x_line), 'r--', linewidth=2, label=f'趋势线 (斜率: {z[0]:.2f})')
        
        ax.set_xlabel('行驶距离 (公里)', fontsize=12)
        ax.set_ylabel('订单金额 (元)', fontsize=12)
        ax.set_title('订单金额 vs 行驶距离散点图', fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('用户评分', fontsize=11)
        
        ax.legend(loc='upper left')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, 'amount_distance_scatter.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  金额vs距离散点图已保存: {output_path}")
    
    def generate_report(self):
        """生成分析报告"""
        print("\n========== 生成分析报告 ==========")
        
        report = []
        report.append("=" * 60)
        report.append("网约车运营效率分析报告")
        report.append("=" * 60)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        report.append("一、数据概览")
        report.append("-" * 40)
        report.append(f"  总订单数: {len(self.cleaned_df)}")
        report.append(f"  司机数量: {self.cleaned_df['司机ID'].nunique()}")
        report.append(f"  覆盖区域: {self.cleaned_df['上车地点'].nunique()}")
        report.append(f"  取消订单: {self.cleaned_df['是否取消'].sum()} ({self.cleaned_df['是否取消'].mean()*100:.1f}%)")
        report.append("")
        
        report.append("二、响应时间分析")
        report.append("-" * 40)
        stats = self.analysis_results['响应时间分析']['stats']
        report.append(f"  平均响应时间: {stats['平均响应时间']:.2f} 分钟")
        report.append(f"  中位数响应时间: {stats['中位数响应时间']:.2f} 分钟")
        report.append(f"  响应时间标准差: {stats['响应时间标准差']:.2f} 分钟")
        report.append("")
        
        report.append("三、行程时长分析")
        report.append("-" * 40)
        stats = self.analysis_results['行程时长分析']['stats']
        report.append(f"  平均行程时长: {stats['平均行程时长']:.2f} 分钟")
        report.append(f"  中位数行程时长: {stats['中位数行程时长']:.2f} 分钟")
        report.append("")
        
        report.append("四、区域订单分析")
        report.append("-" * 40)
        region_stats = self.analysis_results['区域订单分析']
        report.append(f"  订单量最高区域: {region_stats.loc[region_stats['订单量'].idxmax(), '上车地点']}")
        report.append(f"  取消率最高区域: {region_stats.loc[region_stats['取消率'].idxmax(), '上车地点']}")
        report.append("")
        
        report.append("五、司机效率分析")
        report.append("-" * 40)
        driver_stats = self.analysis_results['司机效率分析']
        report.append(f"  人均接单量: {driver_stats['接单量'].mean():.2f} 单")
        report.append(f"  最高接单量: {driver_stats['接单量'].max()} 单")
        report.append(f"  平均评分: {driver_stats['平均评分'].mean():.2f}")
        report.append("")
        
        report.append("六、优化建议")
        report.append("-" * 40)
        high_cancel = self.analysis_results['高取消率司机']
        if len(high_cancel) > 0:
            report.append(f"  1. 发现{len(high_cancel)}名高取消率司机，建议进行培训和考核")
        
        slow_regions = region_stats[region_stats['取消率'] > region_stats['取消率'].mean()]
        if len(slow_regions) > 0:
            report.append(f"  2. {len(slow_regions)}个区域取消率高于平均水平，需优化调度策略")
        
        report.append("  3. 建议在高峰时段增加热门区域司机配置")
        report.append("  4. 建立司机激励机制，提升服务质量和响应速度")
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
        print("网约车运营效率分析系统")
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
    analyzer = RideHailingAnalyzer()
    analyzer.run_analysis(use_sample=True)


if __name__ == '__main__':
    main()
