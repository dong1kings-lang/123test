"""
主运行脚本

复现论文：Sun et al. Science Translational Medicine (2022)
"SARS-CoV-2 transmission, persistence of immunity, and estimates of
Omicron's impact in South African population cohorts"
DOI: 10.1126/scitranslmed.abo7081

运行方式：
    python main.py

输出：
    - results/ 目录下的 CSV 数据文件
    - results/ 目录下的 PNG 图表文件
    - 控制台打印关键统计结果
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

# 将项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from data.generate_synthetic_data import generate_all_datasets
from analysis.shedding_kinetics import run_shedding_analysis
from analysis.household_transmission import run_transmission_analysis
from analysis.immunity_protection import run_immunity_analysis
from analysis.omicron_model import run_omicron_analysis
from visualization.plots import generate_all_plots


def print_banner():
    """打印研究摘要信息。"""
    banner = """
╔══════════════════════════════════════════════════════════════════════════╗
║   PHIRST-C 队列 SARS-CoV-2 传播研究 代码复现                           ║
║   Sun et al. Science Translational Medicine (2022)                      ║
║   DOI: 10.1126/scitranslmed.abo7081                                     ║
╠══════════════════════════════════════════════════════════════════════════╣
║   注：使用合成模拟数据（原始 PHIRST-C 数据未公开）                     ║
║   合成数据基于论文报告统计量生成，与真实数据近似                       ║
╚══════════════════════════════════════════════════════════════════════════╝
"""
    print(banner)


def print_paper_targets():
    """打印论文目标值以便对照。"""
    print("\n" + "="*60)
    print("论文关键目标值（供对照）")
    print("="*60)
    targets = {
        "农村累计感染率":         "59.7%",
        "城市累计感染率":         "69.4%",
        "无症状感染比例":         "86.8%",
        "既往感染保护率(0-3月)":  "~92%",
        "既往感染保护率(9月+)":   "~87%",
        "再感染排毒缩短":         "~3.4 天",
        "Beta vs D614G HR":       "~1.51",
        "Delta vs D614G HR":      "~1.96",
        "Omicron R0 vs Delta 倍数": "~2.4×",
        "Omicron 总攻击率":       "~69%（范围 44%-81%）",
        "Omicron 再感染/突破比例": "~68%",
        "感染-报告病例比":        "~0.4%-0.9%",
    }
    for k, v in targets.items():
        print(f"  {k:<30s}: {v}")
    print("="*60)


def run_all_analyses(results_dir: str = 'results') -> dict:
    """
    运行完整分析流程并返回所有结果。
    """
    os.makedirs(results_dir, exist_ok=True)

    # ─── Step 1: 数据生成 ──────────────────────────────────
    print("\n" + "─"*60)
    print("步骤 1/5：生成合成数据")
    print("─"*60)
    all_data = generate_all_datasets(save_dir=results_dir)

    infections   = all_data['infections']
    participants = all_data['participants']
    households   = all_data['households']
    pcr          = all_data['pcr']
    serology     = all_data['serology']

    if infections.empty:
        print("[警告] 未生成任何感染事件，请检查模型参数。")

    # ─── Step 2: 病毒排毒动力学 ────────────────────────────
    print("\n" + "─"*60)
    print("步骤 2/5：病毒排毒动力学分析")
    print("─"*60)
    shedding_results = run_shedding_analysis(infections, pcr)

    # ─── Step 3: 家庭传播模型 ──────────────────────────────
    print("\n" + "─"*60)
    print("步骤 3/5：家庭传播模型分析")
    print("─"*60)
    transmission_results = run_transmission_analysis(
        infections, participants, households
    )

    # ─── Step 4: 既往感染免疫保护 ─────────────────────────
    print("\n" + "─"*60)
    print("步骤 4/5：既往感染免疫保护分析")
    print("─"*60)
    immunity_results = run_immunity_analysis(
        infections, participants, serology
    )

    # ─── Step 5: Omicron 传播模型 ─────────────────────────
    print("\n" + "─"*60)
    print("步骤 5/5：Omicron 传播模型")
    print("─"*60)
    omicron_results = run_omicron_analysis()

    all_results = {
        'shedding':      shedding_results,
        'transmission':  transmission_results,
        'immunity':      immunity_results,
        'omicron':       omicron_results,
    }

    return all_data, all_results


def save_summary_csv(all_results: dict, save_dir: str = 'results'):
    """将关键结果保存为 CSV 文件。"""
    # 保护率表
    all_results['immunity']['protection_by_time'].to_csv(
        f'{save_dir}/protection_by_time.csv', index=False
    )
    # Omicron 参数扫描
    all_results['omicron']['parameter_scan'].to_csv(
        f'{save_dir}/omicron_parameter_scan.csv', index=False
    )
    # SAR 汇总
    if not all_results['transmission']['sar_by_variant'].empty:
        all_results['transmission']['sar_by_variant'].to_csv(
            f'{save_dir}/sar_by_variant.csv', index=False
        )
    print(f"\n汇总 CSV 已保存至 {save_dir}/")


def main():
    print_banner()
    print_paper_targets()

    # 运行所有分析
    all_data, all_results = run_all_analyses(results_dir='results')

    # 保存汇总 CSV
    save_summary_csv(all_results, save_dir='results')

    # 生成图表
    generate_all_plots(all_data, all_results, save_dir='results')

    # 最终总结
    print("\n" + "="*60)
    print("复现完成！关键结果对照")
    print("="*60)

    infections   = all_data['infections']
    participants = all_data['participants']

    # 感染率
    for site in ['rural', 'urban']:
        pids = participants[participants['site'] == site]['participant_id']
        rate = infections[infections['participant_id'].isin(pids)]['participant_id'].nunique() / len(pids)
        target = {'rural': 0.597, 'urban': 0.694}[site]
        print(f"  {site} 感染率：{rate:.1%}（论文：{target:.1%}）")

    # 无症状比例
    asymp = infections['is_asymptomatic'].mean() if not infections.empty else 0
    print(f"  无症状比例：{asymp:.1%}（论文：86.8%）")

    # 排毒对比
    comp = all_results['shedding']['primary_vs_reinf']
    print(f"  排毒缩短：{comp['duration_diff_days']:.1f}天（论文：~3.4天）")

    # HR
    cox = all_results['transmission']['cox_results']
    print(f"  Beta HR：{cox['hr_beta']:.2f}（论文：~1.51）")
    print(f"  Delta HR：{cox['hr_delta']:.2f}（论文：~1.96）")

    # 保护率
    prot = all_results['immunity']['protection_by_time']
    prot_early = prot[prot['time_stratum'] == '0-3mo']['protection'].values
    prot_late  = prot[prot['time_stratum'] == '>9mo']['protection'].values
    if len(prot_early) > 0:
        print(f"  保护率（0-3月）：{prot_early[0]:.1%}（论文：~92%）")
    if len(prot_late) > 0:
        print(f"  保护率（>9月）：{prot_late[0]:.1%}（论文：~87%）")

    # Omicron
    ref = all_results['omicron']['reference_scenario']
    ratio = ref['R0_omicron'] / 5.0
    print(f"  Omicron R0 倍数：{ratio:.1f}×Delta（论文：~2.4×）")
    print(f"  Omicron 总攻击率：{ref['attack_rate_total']:.1%}（论文：~69%）")
    print(f"  再感染/突破比例：{ref['reinfection_fraction']:.1%}（论文：~68%）")

    print("\n✓ 所有图表已保存至 results/ 目录")
    print("="*60)


if __name__ == '__main__':
    main()
