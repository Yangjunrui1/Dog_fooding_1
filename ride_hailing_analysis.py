# -*- coding: utf-8 -*-
"""
网约车运营效率分析脚本
功能：对网约车订单数据进行清洗、分析与可视化
作者：数据分析工程师
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class RideHailingAnalyzer:
    """网约车运营效率分析器"""
    
    def __init__(self, data_path=None):
        """
        初始化分析器
        :param data_path: 数据文件路径，若为None则生成模拟数据
        """
        self.data_path = data_path
        self.raw_data = None
        self.cleaned_data = None
        self.analysis_results = {}
        
    def generate_sample_data(self, n_samples=1000):
        """生成模拟网约车订单数据"""
        np.random.seed(42)
        
        # 定义区域
        locations = ['朝阳区', '海淀区', '丰台区', '东城区', '西城区', '通州区', '昌平区']
        
        data = {
            '订单ID': [f'ORDER_{i:06d}' for i in range(n_samples)],
            '司机ID': [f'DRIVER_{np.random.randint(1, 51):03d}' for _ in range(n_samples)],
            '上车地点': np.random.choice(locations, n_samples),
            '下车地点': np.random.choice(locations, n_samples),
            '下单时间': pd.date_range(start='2024-01-01', periods=n_samples, freq='5min'),
            '接单时间': None,
            '上车时间': None,
            '完成时间': None,
            '行驶距离': np.random.exponential(8, n_samples).round(2),
            '订单金额': np.random.normal(35, 15, n_samples).round(2),
            '是否取消': np.random.choice(['是', '否', 'YES', 'NO', 1, 0], n_samples, p=[0.15, 0.15, 0.15, 0.15, 0.20, 0.20]),
            '用户评分': np.random.choice([np.nan, 3.0, 3.5, 4.0, 4.5, 5.0], n_samples, p=[0.1, 0.05, 0.1, 0.25, 0.3, 0.2])
        }
        
        df = pd.DataFrame(data)
        
        # 生成时间序列
        for idx in df.index:
            order_time = df.loc[idx, '下单时间']
            # 接单时间：下单后1-10分钟
            accept_delay = np.random.randint(60, 600)
            df.loc[idx, '接单时间'] = order_time + pd.Timedelta(seconds=accept_delay)
            
            if df.loc[idx, '是否取消'] == 0:
                # 上车时间：接单后2-15分钟
                pickup_delay = np.random.randint(120, 900)
                df.loc[idx, '上车时间'] = df.loc[idx, '接单时间'] + pd.Timedelta(seconds=pickup_delay)
                
                # 完成时间：根据距离计算（假设平均速度30km/h）
                distance = max(df.loc[idx, '行驶距离'], 1)
                trip_duration = int(distance / 30 * 3600) + np.random.randint(0, 300)
                df.loc[idx, '完成时间'] = df.loc[idx, '上车时间'] + pd.Timedelta(seconds=trip_duration)
            else:
                df.loc[idx, '上车时间'] = pd.NaT
                df.loc[idx, '完成时间'] = pd.NaT
        
        # 添加一些异常数据用于测试清洗功能
        # 距离为0或负数的情况
        zero_distance_idx = np.random.choice(df.index, 20, replace=False)
        df.loc[zero_distance_idx, '行驶距离'] = np.random.choice([-5, -1, 0], 20)
        
        # 添加重复订单
        duplicate_rows = df.head(10).copy()
        duplicate_rows['订单ID'] = duplicate_rows['订单ID'].apply(lambda x: x + '_DUP')
        df = pd.concat([df, duplicate_rows], ignore_index=True)
        
        self.raw_data = df
        return df
    
    def load_data(self, path=None):
        """加载数据"""
        if path:
            self.data_path = path
        
        if self.data_path:
            if self.data_path.endswith('.csv'):
                self.raw_data = pd.read_csv(self.data_path)
            elif self.data_path.endswith('.xlsx'):
                self.raw_data = pd.read_excel(self.data_path)
            else:
                raise ValueError("不支持的文件格式，请使用CSV或Excel文件")
        else:
            self.generate_sample_data()
        
        print(f"数据加载完成，共 {len(self.raw_data)} 条记录")
        return self.raw_data
    
    def clean_data(self):
        """数据清洗"""
        if self.raw_data is None:
            raise ValueError("请先加载数据")
        
        df = self.raw_data.copy()
        print("\n=== 数据清洗 ===")
        print(f"清洗前记录数: {len(df)}")
        
        # 1. 时间格式统一
        time_columns = ['下单时间', '接单时间', '上车时间', '完成时间']
        for col in time_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        print("[OK] 时间格式统一完成")
        
        # 2. 距离≤0修正为1
        invalid_distance = df['行驶距离'] <= 0
        invalid_count = invalid_distance.sum()
        df.loc[invalid_distance, '行驶距离'] = 1
        print(f"[OK] 距离修正: {invalid_count} 条记录修正为1公里")
        
        # 3. 是否取消统一为0/1
        cancel_mapping = {
            '是': 1, 'YES': 1, 'yes': 1, 'Y': 1, 'y': 1, True: 1, 1: 1, '1': 1,
            '否': 0, 'NO': 0, 'no': 0, 'N': 0, 'n': 0, False: 0, 0: 0, '0': 0
        }
        df['是否取消'] = df['是否取消'].map(cancel_mapping).fillna(0).astype(int)
        print("[OK] 取消状态统一为0/1")
        
        # 4. 缺失评分填均值
        rating_mean = df['用户评分'].mean()
        missing_rating = df['用户评分'].isna().sum()
        df['用户评分'] = df['用户评分'].fillna(rating_mean)
        print(f"[OK] 评分缺失值填充: {missing_rating} 条记录填充为均值 {rating_mean:.2f}")
        
        # 5. 按订单ID去重
        before_dedup = len(df)
        df = df.drop_duplicates(subset=['订单ID'], keep='first')
        after_dedup = len(df)
        print(f"[OK] 去重完成: 删除 {before_dedup - after_dedup} 条重复记录")
        
        # 6. 计算衍生字段
        # 接单响应时间（分钟）
        df['响应时间_分钟'] = (df['接单时间'] - df['下单时间']).dt.total_seconds() / 60
        
        # 行程时长（分钟）
        df['行程时长_分钟'] = (df['完成时间'] - df['上车时间']).dt.total_seconds() / 60
        
        # 筛选有效数据
        df = df[df['响应时间_分钟'] >= 0]
        
        self.cleaned_data = df
        print(f"清洗后记录数: {len(df)}")
        
        return df
    
    def analyze_data(self):
        """数据分析"""
        if self.cleaned_data is None:
            raise ValueError("请先进行数据清洗")
        
        df = self.cleaned_data
        results = {}
        
        print("\n=== 数据分析 ===")
        
        # 1. 接单响应时间分析
        response_time = df['响应时间_分钟']
        results['响应时间分析'] = {
            '平均响应时间(分钟)': response_time.mean(),
            '中位数响应时间(分钟)': response_time.median(),
            '最小响应时间(分钟)': response_time.min(),
            '最大响应时间(分钟)': response_time.max(),
            'P90响应时间(分钟)': response_time.quantile(0.9)
        }
        print("\n【接单响应时间分析】")
        for k, v in results['响应时间分析'].items():
            print(f"  {k}: {v:.2f}")
        
        # 2. 行程时长分析
        trip_time = df[df['是否取消'] == 0]['行程时长_分钟'].dropna()
        results['行程时长分析'] = {
            '平均行程时长(分钟)': trip_time.mean(),
            '中位数行程时长(分钟)': trip_time.median(),
            '平均行驶距离(公里)': df[df['是否取消'] == 0]['行驶距离'].mean(),
            '平均订单金额(元)': df[df['是否取消'] == 0]['订单金额'].mean()
        }
        print("\n【行程时长分析】")
        for k, v in results['行程时长分析'].items():
            print(f"  {k}: {v:.2f}")
        
        # 3. 各区域订单量与取消率
        region_stats = df.groupby('上车地点').agg({
            '订单ID': 'count',
            '是否取消': 'sum'
        }).rename(columns={'订单ID': '订单量', '是否取消': '取消数'})
        region_stats['取消率'] = (region_stats['取消数'] / region_stats['订单量'] * 100).round(2)
        region_stats = region_stats.sort_values('订单量', ascending=False)
        results['区域分析'] = region_stats
        print("\n【各区域订单量与取消率】")
        print(region_stats)
        
        # 4. 司机人均接单量
        driver_stats = df.groupby('司机ID').agg({
            '订单ID': 'count',
            '是否取消': lambda x: (x == 0).sum(),
            '用户评分': 'mean',
            '订单金额': 'sum'
        }).rename(columns={
            '订单ID': '总接单量',
            '是否取消': '完成订单数',
            '用户评分': '平均评分',
            '订单金额': '总收入'
        })
        driver_stats['完成率'] = (driver_stats['完成订单数'] / driver_stats['总接单量'] * 100).round(2)
        results['司机统计'] = driver_stats
        print(f"\n【司机效率统计】")
        print(f"  司机总数: {len(driver_stats)}")
        print(f"  人均接单量: {driver_stats['总接单量'].mean():.2f}")
        print(f"  人均完成订单: {driver_stats['完成订单数'].mean():.2f}")
        print(f"  平均完成率: {driver_stats['完成率'].mean():.2f}%")
        
        # 5. 高取消率司机识别
        high_cancel_drivers = driver_stats[
            (driver_stats['总接单量'] >= 5) & 
            (driver_stats['完成率'] < 70)
        ].sort_values('完成率')
        results['高取消率司机'] = high_cancel_drivers
        print(f"\n【高取消率司机】（接单≥5单且完成率<70%）")
        print(f"  共识别 {len(high_cancel_drivers)} 名司机")
        if len(high_cancel_drivers) > 0:
            print(high_cancel_drivers.head(10))
        
        self.analysis_results = results
        return results
    
    def visualize(self, output_dir='./output'):
        """数据可视化"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        if self.cleaned_data is None:
            raise ValueError("请先进行数据清洗")
        
        df = self.cleaned_data
        
        print("\n=== 生成可视化图表 ===")
        
        # 设置图表样式
        sns.set_style("whitegrid")
        fig_paths = []
        
        # 1. 区域订单量柱状图
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        region_data = df.groupby('上车地点').size().sort_values(ascending=True)
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(region_data)))
        bars = ax1.barh(region_data.index, region_data.values, color=colors)
        ax1.set_xlabel('订单量', fontsize=12)
        ax1.set_ylabel('区域', fontsize=12)
        ax1.set_title('各区域订单量分布', fontsize=14, fontweight='bold')
        for i, (bar, val) in enumerate(zip(bars, region_data.values)):
            ax1.text(val + 1, bar.get_y() + bar.get_height()/2, str(val), 
                    va='center', fontsize=10)
        plt.tight_layout()
        path1 = f'{output_dir}/01_区域订单量.png'
        plt.savefig(path1, dpi=150, bbox_inches='tight')
        fig_paths.append(path1)
        plt.close()
        print(f"[OK] 生成: {path1}")
        
        # 2. 响应时间分布图
        fig2, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 直方图
        axes[0].hist(df['响应时间_分钟'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        axes[0].axvline(df['响应时间_分钟'].mean(), color='red', linestyle='--', 
                       label=f'均值: {df["响应时间_分钟"].mean():.1f}分钟')
        axes[0].axvline(df['响应时间_分钟'].median(), color='green', linestyle='--',
                       label=f'中位数: {df["响应时间_分钟"].median():.1f}分钟')
        axes[0].set_xlabel('响应时间（分钟）', fontsize=11)
        axes[0].set_ylabel('频次', fontsize=11)
        axes[0].set_title('接单响应时间分布', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].set_xlim(0, df['响应时间_分钟'].quantile(0.95))
        
        # 箱线图
        axes[1].boxplot(df['响应时间_分钟'].dropna(), vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', alpha=0.7))
        axes[1].set_ylabel('响应时间（分钟）', fontsize=11)
        axes[1].set_title('响应时间箱线图', fontsize=12, fontweight='bold')
        axes[1].set_ylim(0, df['响应时间_分钟'].quantile(0.95))
        
        plt.tight_layout()
        path2 = f'{output_dir}/02_响应时间分布.png'
        plt.savefig(path2, dpi=150, bbox_inches='tight')
        fig_paths.append(path2)
        plt.close()
        print(f"[OK] 生成: {path2}")
        
        # 3. 司机效率雷达图
        driver_stats = self.analysis_results.get('司机统计')
        if driver_stats is not None:
            # 选择TOP10司机进行展示
            top_drivers = driver_stats.nlargest(10, '总接单量')
            
            # 数据标准化到0-1范围
            metrics = ['总接单量', '完成率', '平均评分']
            radar_data = top_drivers[metrics].copy()
            radar_data['总接单量'] = (radar_data['总接单量'] - radar_data['总接单量'].min()) / \
                                    (radar_data['总接单量'].max() - radar_data['总接单量'].min() + 0.001)
            radar_data['完成率'] = radar_data['完成率'] / 100
            radar_data['平均评分'] = radar_data['平均评分'] / 5
            
            fig3, axes = plt.subplots(2, 5, figsize=(20, 10), subplot_kw=dict(projection='polar'))
            axes = axes.flatten()
            
            categories = ['接单量', '完成率', '评分']
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            angles += angles[:1]
            
            for idx, (driver_id, row) in enumerate(radar_data.iterrows()):
                if idx >= 10:
                    break
                values = row.values.tolist()
                values += values[:1]
                
                ax = axes[idx]
                ax.plot(angles, values, 'o-', linewidth=2, color=plt.cm.Set3(idx / 10))
                ax.fill(angles, values, alpha=0.25, color=plt.cm.Set3(idx / 10))
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(categories, fontsize=9)
                ax.set_ylim(0, 1)
                ax.set_title(f'{driver_id}\n(TOP{idx+1})', fontsize=10, fontweight='bold', pad=15)
            
            plt.suptitle('司机效率雷达图（TOP10）', fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()
            path3 = f'{output_dir}/03_司机效率雷达图.png'
            plt.savefig(path3, dpi=150, bbox_inches='tight')
            fig_paths.append(path3)
            plt.close()
            print(f"[OK] 生成: {path3}")
        
        # 4. 金额 vs 距离散点图
        fig4, ax4 = plt.subplots(figsize=(10, 7))
        
        completed_orders = df[df['是否取消'] == 0]
        scatter = ax4.scatter(completed_orders['行驶距离'], completed_orders['订单金额'],
                            c=completed_orders['用户评分'], cmap='RdYlGn', 
                            alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        
        # 添加趋势线
        z = np.polyfit(completed_orders['行驶距离'], completed_orders['订单金额'], 1)
        p = np.poly1d(z)
        ax4.plot(completed_orders['行驶距离'].sort_values(), 
                p(completed_orders['行驶距离'].sort_values()), 
                "r--", alpha=0.8, linewidth=2, label=f'趋势线')
        
        ax4.set_xlabel('行驶距离（公里）', fontsize=12)
        ax4.set_ylabel('订单金额（元）', fontsize=12)
        ax4.set_title('订单金额 vs 行驶距离（颜色表示用户评分）', fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(scatter, ax=ax4)
        cbar.set_label('用户评分', fontsize=11)
        
        ax4.legend()
        plt.tight_layout()
        path4 = f'{output_dir}/04_金额距离散点图.png'
        plt.savefig(path4, dpi=150, bbox_inches='tight')
        fig_paths.append(path4)
        plt.close()
        print(f"[OK] 生成: {path4}")
        
        # 5. 区域取消率对比图
        fig5, ax5 = plt.subplots(figsize=(12, 6))
        region_cancel = df.groupby('上车地点').agg({
            '订单ID': 'count',
            '是否取消': 'sum'
        })
        region_cancel['取消率'] = region_cancel['是否取消'] / region_cancel['订单ID'] * 100
        region_cancel = region_cancel.sort_values('取消率', ascending=True)
        
        colors = ['green' if x < 10 else 'orange' if x < 20 else 'red' 
                 for x in region_cancel['取消率']]
        bars = ax5.barh(region_cancel.index, region_cancel['取消率'], color=colors, alpha=0.7)
        ax5.set_xlabel('取消率（%）', fontsize=12)
        ax5.set_ylabel('区域', fontsize=12)
        ax5.set_title('各区域订单取消率对比', fontsize=14, fontweight='bold')
        ax5.axvline(x=15, color='red', linestyle='--', alpha=0.5, label='警戒线(15%)')
        
        for bar, val in zip(bars, region_cancel['取消率']):
            ax5.text(val + 0.5, bar.get_y() + bar.get_height()/2, f'{val:.1f}%', 
                    va='center', fontsize=10)
        
        ax5.legend()
        plt.tight_layout()
        path5 = f'{output_dir}/05_区域取消率.png'
        plt.savefig(path5, dpi=150, bbox_inches='tight')
        fig_paths.append(path5)
        plt.close()
        print(f"[OK] 生成: {path5}")
        
        return fig_paths
    
    def export_report(self, output_dir='./output'):
        """导出分析报告"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        if self.cleaned_data is None:
            raise ValueError("请先进行数据清洗")
        
        print("\n=== 导出报告 ===")
        
        # 1. 导出清洗后的数据
        excel_path = f'{output_dir}/清洗后数据.xlsx'
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            self.cleaned_data.to_excel(writer, sheet_name='订单数据', index=False)
            
            if '区域分析' in self.analysis_results:
                self.analysis_results['区域分析'].to_excel(writer, sheet_name='区域分析')
            
            if '司机统计' in self.analysis_results:
                self.analysis_results['司机统计'].to_excel(writer, sheet_name='司机统计')
            
            if '高取消率司机' in self.analysis_results:
                self.analysis_results['高取消率司机'].to_excel(writer, sheet_name='高取消率司机')
        
        print(f"[OK] 导出Excel: {excel_path}")
        
        # 2. 生成文本报告
        report_path = f'{output_dir}/分析报告.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("       网约车运营效率分析报告\n")
            f.write("=" * 60 + "\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"数据记录数: {len(self.cleaned_data)}\n")
            f.write("-" * 60 + "\n\n")
            
            # 响应时间分析
            if '响应时间分析' in self.analysis_results:
                f.write("【一、接单响应时间分析】\n")
                for k, v in self.analysis_results['响应时间分析'].items():
                    f.write(f"  {k}: {v:.2f}\n")
                f.write("\n")
            
            # 行程时长分析
            if '行程时长分析' in self.analysis_results:
                f.write("【二、行程时长分析】\n")
                for k, v in self.analysis_results['行程时长分析'].items():
                    f.write(f"  {k}: {v:.2f}\n")
                f.write("\n")
            
            # 区域分析
            if '区域分析' in self.analysis_results:
                f.write("【三、各区域订单量与取消率】\n")
                f.write(self.analysis_results['区域分析'].to_string())
                f.write("\n\n")
            
            # 司机统计
            if '司机统计' in self.analysis_results:
                f.write("【四、司机效率统计】\n")
                stats = self.analysis_results['司机统计']
                f.write(f"  司机总数: {len(stats)}\n")
                f.write(f"  人均接单量: {stats['总接单量'].mean():.2f}\n")
                f.write(f"  人均完成订单: {stats['完成订单数'].mean():.2f}\n")
                f.write(f"  平均完成率: {stats['完成率'].mean():.2f}%\n")
                f.write(f"  平均评分: {stats['平均评分'].mean():.2f}\n")
                f.write("\n")
            
            # 高取消率司机
            if '高取消率司机' in self.analysis_results:
                f.write("【五、高取消率司机名单】\n")
                high_cancel = self.analysis_results['高取消率司机']
                f.write(f"共识别 {len(high_cancel)} 名高取消率司机\n")
                if len(high_cancel) > 0:
                    f.write(high_cancel.head(20).to_string())
                f.write("\n\n")
            
            # 优化建议
            f.write("【六、运营优化建议】\n")
            f.write("1. 响应时间优化：\n")
            avg_response = self.analysis_results.get('响应时间分析', {}).get('平均响应时间(分钟)', 0)
            if avg_response > 5:
                f.write(f"   - 当前平均响应时间为 {avg_response:.1f} 分钟，建议优化派单算法\n")
                f.write("   - 考虑增加高峰期司机补贴，提高接单积极性\n")
            else:
                f.write("   - 响应时间表现良好，继续保持\n")
            
            f.write("\n2. 区域调度优化：\n")
            if '区域分析' in self.analysis_results:
                high_cancel_regions = self.analysis_results['区域分析'][
                    self.analysis_results['区域分析']['取消率'] > 15
                ]
                if len(high_cancel_regions) > 0:
                    f.write(f"   - {', '.join(high_cancel_regions.index)} 等区域取消率较高\n")
                    f.write("   - 建议在这些区域增加司机供给或优化定价策略\n")
            
            f.write("\n3. 司机管理建议：\n")
            if '高取消率司机' in self.analysis_results:
                num_high_cancel = len(self.analysis_results['高取消率司机'])
                if num_high_cancel > 0:
                    f.write(f"   - 发现 {num_high_cancel} 名高取消率司机，建议进行培训或约谈\n")
                    f.write("   - 建立司机服务质量考核机制\n")
            
            f.write("\n" + "=" * 60 + "\n")
            f.write("报告生成完毕\n")
        
        print(f"[OK] 导出报告: {report_path}")
        
        return excel_path, report_path
    
    def run_full_analysis(self, output_dir='./output'):
        """运行完整分析流程"""
        print("=" * 60)
        print("   网约车运营效率分析系统")
        print("=" * 60)
        
        # 1. 加载数据
        self.load_data()
        
        # 2. 数据清洗
        self.clean_data()
        
        # 3. 数据分析
        self.analyze_data()
        
        # 4. 可视化
        self.visualize(output_dir)
        
        # 5. 导出报告
        self.export_report(output_dir)
        
        print("\n" + "=" * 60)
        print("分析完成！所有结果已保存到:", output_dir)
        print("=" * 60)


if __name__ == "__main__":
    # 创建分析器实例并运行完整分析
    analyzer = RideHailingAnalyzer()
    analyzer.run_full_analysis(output_dir='./output/ride_hailing')
