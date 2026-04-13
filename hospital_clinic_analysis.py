# -*- coding: utf-8 -*-
"""
医院门诊效率分析脚本
功能：分析医院门诊数据，提高就诊效率与患者满意度
作者：数据分析工程师
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class HospitalClinicAnalyzer:
    """医院门诊效率分析器"""
    
    def __init__(self, data_path=None):
        """
        初始化分析器
        :param data_path: 数据文件路径，若为None则生成模拟数据
        """
        self.data_path = data_path
        self.raw_data = None
        self.cleaned_data = None
        self.analysis_results = {}
        
    def generate_sample_data(self, n_samples=800):
        """生成模拟医院门诊数据"""
        np.random.seed(2024)
        
        # 定义科室
        departments = ['内科', '外科', '儿科', '妇产科', '骨科', '眼科', '耳鼻喉科', '皮肤科', '中医科']
        
        # 生成基础数据
        data = {
            '就诊编号': [f'VISIT_{i:06d}' for i in range(n_samples)],
            '患者ID': [f'PATIENT_{np.random.randint(1, 301):05d}' for _ in range(n_samples)],
            '科室': np.random.choice(departments, n_samples, 
                                  p=[0.20, 0.15, 0.18, 0.12, 0.10, 0.08, 0.07, 0.05, 0.05]),
            '医生ID': [f'DOC_{np.random.randint(1, 41):03d}' for _ in range(n_samples)],
            '挂号时间': None,
            '就诊时间': None,
            '结束时间': None,
            '等待时长': None,
            '费用': np.random.normal(200, 100, n_samples).round(2),
            '是否复诊': np.random.choice([0, 1], n_samples, p=[0.75, 0.25]),
            '满意度评分': np.random.choice([np.nan, 1, 2, 3, 4, 5], n_samples, 
                                        p=[0.08, 0.02, 0.05, 0.15, 0.35, 0.35])
        }
        
        df = pd.DataFrame(data)
        
        # 生成时间序列（模拟一周的数据）
        base_date = datetime(2024, 1, 15)  # 周一
        
        for idx in df.index:
            # 随机选择日期（周一到周日）
            day_offset = np.random.randint(0, 7)
            visit_date = base_date + timedelta(days=day_offset)
            
            # 挂号时间：8:00-17:00
            hour = np.random.randint(8, 17)
            minute = np.random.randint(0, 60)
            register_time = visit_date.replace(hour=hour, minute=minute, second=0)
            df.loc[idx, '挂号时间'] = register_time
            
            # 等待时长：5-120分钟（部分异常值）
            wait_time = np.random.exponential(25) + 5
            if np.random.random() < 0.05:  # 5%的异常等待时间
                wait_time = np.random.choice([200, 300, 500, -10, -5])
            wait_time = max(0, min(wait_time, 180))  # 限制在0-180分钟
            df.loc[idx, '等待时长'] = round(wait_time, 1)
            
            # 就诊时间 = 挂号时间 + 等待时长
            df.loc[idx, '就诊时间'] = register_time + pd.Timedelta(minutes=wait_time)
            
            # 结束时间 = 就诊时间 + 诊疗时长（5-30分钟）
            treatment_time = np.random.randint(5, 31)
            df.loc[idx, '结束时间'] = df.loc[idx, '就诊时间'] + pd.Timedelta(minutes=treatment_time)
        
        # 添加一些异常数据用于测试清洗功能
        # 等待时长异常（负数或过大）
        abnormal_idx = np.random.choice(df.index, 15, replace=False)
        df.loc[abnormal_idx, '等待时长'] = np.random.choice([-30, -5, 400, 500], 15)
        
        # 添加重复记录
        duplicate_rows = df.head(8).copy()
        duplicate_rows['就诊编号'] = duplicate_rows['就诊编号'].apply(lambda x: x + '_DUP')
        df = pd.concat([df, duplicate_rows], ignore_index=True)
        
        # 确保费用为正
        df['费用'] = df['费用'].abs()
        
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
        
        # 1. 时间统一格式
        time_columns = ['挂号时间', '就诊时间', '结束时间']
        for col in time_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        print("[OK] 时间格式统一完成")
        
        # 2. 等待时长异常修正
        # 负数等待时间修正为绝对值
        negative_wait = df['等待时长'] < 0
        negative_count = negative_wait.sum()
        df.loc[negative_wait, '等待时长'] = df.loc[negative_wait, '等待时长'].abs()
        
        # 超过3小时的等待时间视为异常，用中位数填充
        excessive_wait = df['等待时长'] > 180
        excessive_count = excessive_wait.sum()
        median_wait = df.loc[df['等待时长'] <= 180, '等待时长'].median()
        df.loc[excessive_wait, '等待时长'] = median_wait
        
        print(f"[OK] 等待时长修正: {negative_count} 条负数记录取绝对值, {excessive_count} 条超长记录填充中位数")
        
        # 3. 满意度缺失填均值
        satisfaction_mean = df['满意度评分'].mean()
        missing_satisfaction = df['满意度评分'].isna().sum()
        df['满意度评分'] = df['满意度评分'].fillna(satisfaction_mean)
        print(f"[OK] 满意度缺失值填充: {missing_satisfaction} 条记录填充为均值 {satisfaction_mean:.2f}")
        
        # 4. 去重
        before_dedup = len(df)
        df = df.drop_duplicates(subset=['就诊编号'], keep='first')
        after_dedup = len(df)
        print(f"[OK] 去重完成: 删除 {before_dedup - after_dedup} 条重复记录")
        
        # 5. 计算衍生字段
        # 诊疗时长（分钟）
        df['诊疗时长_分钟'] = (df['结束时间'] - df['就诊时间']).dt.total_seconds() / 60
        
        # 时间段（用于分析高峰期）
        df['挂号时段'] = df['挂号时间'].dt.hour.apply(
            lambda x: '上午早班(8-10点)' if 8 <= x < 10 
            else '上午中班(10-12点)' if 10 <= x < 12
            else '下午(12-17点)' if 12 <= x < 17
            else '其他'
        )
        
        # 星期
        df['星期'] = df['挂号时间'].dt.day_name()
        weekday_map = {
            'Monday': '周一', 'Tuesday': '周二', 'Wednesday': '周三',
            'Thursday': '周四', 'Friday': '周五', 'Saturday': '周六', 'Sunday': '周日'
        }
        df['星期'] = df['星期'].map(weekday_map)
        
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
        
        # 1. 各科室平均等待时间
        dept_wait = df.groupby('科室').agg({
            '等待时长': ['mean', 'median', 'max', 'count'],
            '满意度评分': 'mean'
        }).round(2)
        dept_wait.columns = ['平均等待时间', '中位数等待时间', '最长等待时间', '就诊人次', '平均满意度']
        dept_wait = dept_wait.sort_values('平均等待时间', ascending=False)
        results['科室等待时间'] = dept_wait
        print("\n【各科室平均等待时间】")
        print(dept_wait)
        
        # 2. 医生接诊效率
        doctor_stats = df.groupby('医生ID').agg({
            '就诊编号': 'count',
            '等待时长': 'mean',
            '诊疗时长_分钟': 'mean',
            '满意度评分': 'mean',
            '费用': 'sum'
        }).round(2)
        doctor_stats.columns = ['接诊量', '平均等待时间', '平均诊疗时长', '平均满意度', '总费用']
        doctor_stats['接诊效率'] = (60 / doctor_stats['平均诊疗时长']).round(2)  # 每小时接诊量
        results['医生效率'] = doctor_stats
        print(f"\n【医生接诊效率】")
        print(f"  医生总数: {len(doctor_stats)}")
        print(f"  人均接诊量: {doctor_stats['接诊量'].mean():.1f} 人次")
        print(f"  平均诊疗时长: {doctor_stats['平均诊疗时长'].mean():.1f} 分钟")
        print(f"  平均每小时接诊: {doctor_stats['接诊效率'].mean():.1f} 人次")
        
        # 3. 费用分布分析
        results['费用分析'] = {
            '平均费用': df['费用'].mean(),
            '中位数费用': df['费用'].median(),
            '最低费用': df['费用'].min(),
            '最高费用': df['费用'].max(),
            '总费用': df['费用'].sum()
        }
        
        # 各科室费用统计
        dept_fee = df.groupby('科室')['费用'].agg(['mean', 'sum', 'count']).round(2)
        dept_fee.columns = ['平均费用', '总费用', '就诊人次']
        results['科室费用'] = dept_fee
        print("\n【费用分布分析】")
        for k, v in results['费用分析'].items():
            print(f"  {k}: {v:.2f} 元" if k != '总费用' else f"  {k}: {v:.2f} 元")
        
        # 4. 满意度与等待时间关系
        # 按等待时间段分组分析满意度
        df['等待时间段'] = pd.cut(df['等待时长'], 
                               bins=[0, 15, 30, 60, 180], 
                               labels=['0-15分钟', '15-30分钟', '30-60分钟', '60分钟以上'])
        wait_satisfaction = df.groupby('等待时间段').agg({
            '满意度评分': ['mean', 'count'],
            '就诊编号': 'count'
        }).round(2)
        wait_satisfaction.columns = ['平均满意度', '满意度样本数', '就诊人次']
        results['等待与满意度关系'] = wait_satisfaction
        print("\n【满意度与等待时间关系】")
        print(wait_satisfaction)
        
        # 计算相关系数
        correlation = df['等待时长'].corr(df['满意度评分'])
        results['等待满意度相关系数'] = correlation
        print(f"\n  等待时长与满意度相关系数: {correlation:.3f}")
        
        # 5. 高峰期分析
        peak_analysis = df.groupby('挂号时段').agg({
            '就诊编号': 'count',
            '等待时长': 'mean',
            '满意度评分': 'mean'
        }).round(2)
        peak_analysis.columns = ['就诊人次', '平均等待时间', '平均满意度']
        results['高峰期分析'] = peak_analysis
        print("\n【各时段就诊情况】")
        print(peak_analysis)
        
        # 6. 复诊分析
        revisit_analysis = df.groupby('是否复诊').agg({
            '就诊编号': 'count',
            '等待时长': 'mean',
            '费用': 'mean',
            '满意度评分': 'mean'
        }).round(2)
        revisit_analysis.index = ['初诊', '复诊']
        revisit_analysis.columns = ['人次', '平均等待时间', '平均费用', '平均满意度']
        results['复诊分析'] = revisit_analysis
        print("\n【初诊与复诊对比】")
        print(revisit_analysis)
        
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
        
        # 1. 科室等待时间柱状图
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        dept_wait = df.groupby('科室')['等待时长'].mean().sort_values(ascending=True)
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(dept_wait)))
        bars = ax1.barh(dept_wait.index, dept_wait.values, color=colors)
        ax1.set_xlabel('平均等待时间（分钟）', fontsize=12)
        ax1.set_ylabel('科室', fontsize=12)
        ax1.set_title('各科室平均等待时间对比', fontsize=14, fontweight='bold')
        ax1.axvline(x=30, color='red', linestyle='--', alpha=0.5, label='警戒线(30分钟)')
        
        for bar, val in zip(bars, dept_wait.values):
            ax1.text(val + 0.5, bar.get_y() + bar.get_height()/2, f'{val:.1f}分', 
                    va='center', fontsize=10)
        
        ax1.legend()
        plt.tight_layout()
        path1 = f'{output_dir}/01_科室等待时间.png'
        plt.savefig(path1, dpi=150, bbox_inches='tight')
        fig_paths.append(path1)
        plt.close()
        print(f"[OK] 生成: {path1}")
        
        # 2. 等待时间分布图
        fig2, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 直方图
        axes[0].hist(df['等待时长'], bins=40, color='lightcoral', edgecolor='black', alpha=0.7)
        axes[0].axvline(df['等待时长'].mean(), color='blue', linestyle='--', 
                       label=f'均值: {df["等待时长"].mean():.1f}分钟')
        axes[0].axvline(df['等待时长'].median(), color='green', linestyle='--',
                       label=f'中位数: {df["等待时长"].median():.1f}分钟')
        axes[0].set_xlabel('等待时长（分钟）', fontsize=11)
        axes[0].set_ylabel('频次', fontsize=11)
        axes[0].set_title('患者等待时间分布', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].set_xlim(0, min(120, df['等待时长'].quantile(0.95)))
        
        # 箱线图（按科室）
        dept_order = df.groupby('科室')['等待时长'].median().sort_values().index
        sns.boxplot(data=df, y='科室', x='等待时长', order=dept_order, ax=axes[1], palette='Set3')
        axes[1].set_xlabel('等待时长（分钟）', fontsize=11)
        axes[1].set_ylabel('科室', fontsize=11)
        axes[1].set_title('各科室等待时间分布（箱线图）', fontsize=12, fontweight='bold')
        axes[1].set_xlim(0, min(120, df['等待时长'].quantile(0.95)))
        
        plt.tight_layout()
        path2 = f'{output_dir}/02_等待时间分布.png'
        plt.savefig(path2, dpi=150, bbox_inches='tight')
        fig_paths.append(path2)
        plt.close()
        print(f"[OK] 生成: {path2}")
        
        # 3. 医生效率雷达图
        doctor_stats = self.analysis_results.get('医生效率')
        if doctor_stats is not None:
            # 选择TOP10医生进行展示
            top_doctors = doctor_stats.nlargest(10, '接诊量')
            
            # 数据标准化到0-1范围
            metrics = ['接诊量', '接诊效率', '平均满意度']
            radar_data = top_doctors[metrics].copy()
            radar_data['接诊量'] = (radar_data['接诊量'] - radar_data['接诊量'].min()) / \
                                    (radar_data['接诊量'].max() - radar_data['接诊量'].min() + 0.001)
            radar_data['接诊效率'] = radar_data['接诊效率'] / radar_data['接诊效率'].max()
            radar_data['平均满意度'] = radar_data['平均满意度'] / 5
            
            fig3, axes = plt.subplots(2, 5, figsize=(20, 10), subplot_kw=dict(projection='polar'))
            axes = axes.flatten()
            
            categories = ['接诊量', '接诊效率', '满意度']
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            angles += angles[:1]
            
            for idx, (doc_id, row) in enumerate(radar_data.iterrows()):
                if idx >= 10:
                    break
                values = row.values.tolist()
                values += values[:1]
                
                ax = axes[idx]
                ax.plot(angles, values, 'o-', linewidth=2, color=plt.cm.Set2(idx / 10))
                ax.fill(angles, values, alpha=0.25, color=plt.cm.Set2(idx / 10))
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(categories, fontsize=9)
                ax.set_ylim(0, 1)
                ax.set_title(f'{doc_id}\n(TOP{idx+1})', fontsize=10, fontweight='bold', pad=15)
            
            plt.suptitle('医生效率雷达图（TOP10）', fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()
            path3 = f'{output_dir}/03_医生效率雷达图.png'
            plt.savefig(path3, dpi=150, bbox_inches='tight')
            fig_paths.append(path3)
            plt.close()
            print(f"[OK] 生成: {path3}")
        
        # 4. 满意度散点图
        fig4, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 等待时间 vs 满意度
        axes[0].scatter(df['等待时长'], df['满意度评分'], 
                       c=df['费用'], cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        axes[0].set_xlabel('等待时长（分钟）', fontsize=11)
        axes[0].set_ylabel('满意度评分', fontsize=11)
        axes[0].set_title('等待时长 vs 满意度评分', fontsize=12, fontweight='bold')
        axes[0].set_xlim(0, min(120, df['等待时长'].quantile(0.95)))
        axes[0].set_ylim(0.5, 5.5)
        
        # 添加趋势线
        wait_time = df['等待时长'].astype(float)
        satisfaction = df['满意度评分'].astype(float)
        z = np.polyfit(wait_time, satisfaction, 1)
        p = np.poly1d(z)
        x_trend = np.linspace(0, min(120, df['等待时长'].quantile(0.95)), 100)
        axes[0].plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2, label=f'趋势线')
        axes[0].legend()
        
        # 各科室满意度对比
        dept_satisfaction = df.groupby('科室')['满意度评分'].mean().sort_values(ascending=True)
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(dept_satisfaction)))
        bars = axes[1].barh(dept_satisfaction.index, dept_satisfaction.values, color=colors)
        axes[1].set_xlabel('平均满意度评分', fontsize=11)
        axes[1].set_ylabel('科室', fontsize=11)
        axes[1].set_title('各科室平均满意度对比', fontsize=12, fontweight='bold')
        axes[1].set_xlim(0, 5.5)
        
        for bar, val in zip(bars, dept_satisfaction.values):
            axes[1].text(val + 0.05, bar.get_y() + bar.get_height()/2, f'{val:.2f}', 
                        va='center', fontsize=10)
        
        plt.tight_layout()
        path4 = f'{output_dir}/04_满意度分析.png'
        plt.savefig(path4, dpi=150, bbox_inches='tight')
        fig_paths.append(path4)
        plt.close()
        print(f"[OK] 生成: {path4}")
        
        # 5. 费用分布与时段分析
        fig5, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 费用分布直方图
        axes[0, 0].hist(df['费用'], bins=30, color='lightblue', edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(df['费用'].mean(), color='red', linestyle='--', 
                          label=f'均值: {df["费用"].mean():.1f}元')
        axes[0, 0].set_xlabel('费用（元）', fontsize=11)
        axes[0, 0].set_ylabel('频次', fontsize=11)
        axes[0, 0].set_title('就诊费用分布', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        
        # 各科室费用对比
        dept_fee = df.groupby('科室')['费用'].mean().sort_values(ascending=True)
        axes[0, 1].barh(dept_fee.index, dept_fee.values, color='lightgreen')
        axes[0, 1].set_xlabel('平均费用（元）', fontsize=11)
        axes[0, 1].set_ylabel('科室', fontsize=11)
        axes[0, 1].set_title('各科室平均费用对比', fontsize=12, fontweight='bold')
        
        # 时段就诊量
        peak_data = df.groupby('挂号时段').size()
        axes[1, 0].bar(range(len(peak_data)), peak_data.values, color='coral')
        axes[1, 0].set_xticks(range(len(peak_data)))
        axes[1, 0].set_xticklabels(peak_data.index, rotation=15, ha='right')
        axes[1, 0].set_ylabel('就诊人次', fontsize=11)
        axes[1, 0].set_title('各时段就诊量分布', fontsize=12, fontweight='bold')
        
        for i, v in enumerate(peak_data.values):
            axes[1, 0].text(i, v + 5, str(v), ha='center', fontsize=10)
        
        # 复诊vs初诊对比
        revisit_data = df.groupby('是否复诊').agg({'等待时长': 'mean', '满意度评分': 'mean'})
        x = np.arange(2)
        width = 0.35
        
        ax_twin = axes[1, 1].twinx()
        bars1 = axes[1, 1].bar(x - width/2, revisit_data['等待时长'], width, 
                              label='平均等待时间', color='skyblue')
        bars2 = ax_twin.bar(x + width/2, revisit_data['满意度评分'], width, 
                           label='平均满意度', color='lightcoral')
        
        axes[1, 1].set_ylabel('平均等待时间（分钟）', fontsize=11, color='blue')
        ax_twin.set_ylabel('平均满意度', fontsize=11, color='red')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(['初诊', '复诊'])
        axes[1, 1].set_title('初诊与复诊对比', fontsize=12, fontweight='bold')
        
        # 添加图例
        lines1, labels1 = axes[1, 1].get_legend_handles_labels()
        lines2, labels2 = ax_twin.get_legend_handles_labels()
        axes[1, 1].legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        
        plt.tight_layout()
        path5 = f'{output_dir}/05_费用与时段分析.png'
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
            self.cleaned_data.to_excel(writer, sheet_name='门诊数据', index=False)
            
            if '科室等待时间' in self.analysis_results:
                self.analysis_results['科室等待时间'].to_excel(writer, sheet_name='科室分析')
            
            if '医生效率' in self.analysis_results:
                self.analysis_results['医生效率'].to_excel(writer, sheet_name='医生效率')
            
            if '科室费用' in self.analysis_results:
                self.analysis_results['科室费用'].to_excel(writer, sheet_name='科室费用')
            
            if '等待与满意度关系' in self.analysis_results:
                self.analysis_results['等待与满意度关系'].to_excel(writer, sheet_name='满意度分析')
        
        print(f"[OK] 导出Excel: {excel_path}")
        
        # 2. 生成文本报告
        report_path = f'{output_dir}/分析报告.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("       医院门诊效率分析报告\n")
            f.write("=" * 60 + "\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"数据记录数: {len(self.cleaned_data)}\n")
            f.write("-" * 60 + "\n\n")
            
            # 科室等待时间
            if '科室等待时间' in self.analysis_results:
                f.write("【一、各科室等待时间分析】\n")
                f.write(self.analysis_results['科室等待时间'].to_string())
                f.write("\n\n")
            
            # 医生效率
            if '医生效率' in self.analysis_results:
                f.write("【二、医生接诊效率分析】\n")
                stats = self.analysis_results['医生效率']
                f.write(f"医生总数: {len(stats)}\n")
                f.write(f"人均接诊量: {stats['接诊量'].mean():.1f} 人次\n")
                f.write(f"平均诊疗时长: {stats['平均诊疗时长'].mean():.1f} 分钟\n")
                f.write(f"平均每小时接诊: {stats['接诊效率'].mean():.1f} 人次\n")
                f.write(f"平均满意度: {stats['平均满意度'].mean():.2f} 分\n\n")
            
            # 费用分析
            if '费用分析' in self.analysis_results:
                f.write("【三、费用分布分析】\n")
                for k, v in self.analysis_results['费用分析'].items():
                    f.write(f"  {k}: {v:.2f} 元\n")
                f.write("\n")
            
            # 满意度与等待时间关系
            if '等待与满意度关系' in self.analysis_results:
                f.write("【四、满意度与等待时间关系】\n")
                f.write(self.analysis_results['等待与满意度关系'].to_string())
                f.write(f"\n\n等待时长与满意度相关系数: {self.analysis_results.get('等待满意度相关系数', 0):.3f}\n\n")
            
            # 高峰期分析
            if '高峰期分析' in self.analysis_results:
                f.write("【五、各时段就诊情况】\n")
                f.write(self.analysis_results['高峰期分析'].to_string())
                f.write("\n\n")
            
            # 复诊分析
            if '复诊分析' in self.analysis_results:
                f.write("【六、初诊与复诊对比】\n")
                f.write(self.analysis_results['复诊分析'].to_string())
                f.write("\n\n")
            
            # 优化建议
            f.write("【七、门诊效率优化建议】\n")
            
            # 等待时间建议
            avg_wait = self.cleaned_data['等待时长'].mean()
            f.write("1. 等待时间优化：\n")
            if avg_wait > 30:
                f.write(f"   - 当前平均等待时间为 {avg_wait:.1f} 分钟，建议优化分诊流程\n")
                f.write("   - 增加高峰期导诊人员，引导患者合理选择科室\n")
            else:
                f.write("   - 等待时间控制良好，继续保持\n")
            
            # 科室建议
            if '科室等待时间' in self.analysis_results:
                long_wait_depts = self.analysis_results['科室等待时间'][
                    self.analysis_results['科室等待时间']['平均等待时间'] > 40
                ]
                if len(long_wait_depts) > 0:
                    f.write(f"\n2. 科室资源配置：\n")
                    f.write(f"   - {', '.join(long_wait_depts.index)} 等科室等待时间较长\n")
                    f.write("   - 建议增加这些科室的医生排班或诊室数量\n")
            
            # 满意度建议
            correlation = self.analysis_results.get('等待满意度相关系数', 0)
            if correlation < -0.3:
                f.write(f"\n3. 患者满意度提升：\n")
                f.write(f"   - 等待时间与满意度呈负相关（r={correlation:.3f}）\n")
                f.write("   - 缩短等待时间是提升满意度的关键\n")
                f.write("   - 建议推行预约就诊，分散就诊高峰\n")
            
            # 医生效率建议
            if '医生效率' in self.analysis_results:
                high_efficiency = self.analysis_results['医生效率'][
                    self.analysis_results['医生效率']['接诊效率'] > self.analysis_results['医生效率']['接诊效率'].quantile(0.8)
                ]
                f.write(f"\n4. 医生绩效管理：\n")
                f.write(f"   - 识别出 {len(high_efficiency)} 名高效率医生，可作为培训标杆\n")
                f.write("   - 建立医生接诊效率考核机制\n")
            
            f.write("\n" + "=" * 60 + "\n")
            f.write("报告生成完毕\n")
        
        print(f"[OK] 导出报告: {report_path}")
        
        return excel_path, report_path
    
    def run_full_analysis(self, output_dir='./output'):
        """运行完整分析流程"""
        print("=" * 60)
        print("   医院门诊效率分析系统")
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
    analyzer = HospitalClinicAnalyzer()
    analyzer.run_full_analysis(output_dir='./output/hospital_clinic')
