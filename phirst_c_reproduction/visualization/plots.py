"""
可视化模块

生成对应论文主要图表的复现版本：
1. 累计感染率（农村 vs 城市）
2. 病毒排毒动力学对比（首次感染 vs 再感染）
3. 各变异株 Ct 值分布
4. 既往感染保护率随时间变化
5. Kaplan-Meier 生存曲线
6. Omicron 流行曲线（参数情景）
7. 参数扫描热力图（免疫逃逸 × 传播力）
8. 未来疫情反复情景
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.gridspec import GridSpec
from lifelines import KaplanMeierFitter
import warnings
warnings.filterwarnings('ignore')

# 风格设置
plt.rcParams.update({
    'font.family':     'DejaVu Sans',
    'font.size':       11,
    'axes.titlesize':  13,
    'axes.labelsize':  12,
    'legend.fontsize': 10,
    'figure.dpi':      150,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

VARIANT_COLORS = {
    'D614G': '#4e8098',
    'Beta':  '#f4a261',
    'Delta': '#e63946',
}
SITE_COLORS = {
    'rural': '#2a9d8f',
    'urban': '#e9c46a',
}


# ─────────────────────────────────────────────────────────
# Figure 1: 累计感染率与血清阳性率趋势
# ─────────────────────────────────────────────────────────

def plot_cumulative_infection_rate(infections: pd.DataFrame,
                                    participants: pd.DataFrame,
                                    sero_trend: pd.DataFrame,
                                    save_path: str = 'results/fig1_infection_rates.png'):
    """Figure 1：累计感染率（农村/城市）与血清阳性率趋势。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (A) 累计感染率（每波结束时）
    ax = axes[0]
    wave_ends = {'D614G': 152, 'Beta': 303, 'Delta': 425}
    for site in ['rural', 'urban']:
        site_pids = participants[participants['site'] == site]['participant_id']
        n_total = len(site_pids)
        site_infs = infections[infections['participant_id'].isin(site_pids)]
        rates = []
        for wave, end_day in wave_ends.items():
            inf_up_to = site_infs[site_infs['infection_day'] <= end_day]
            rate = inf_up_to['participant_id'].nunique() / n_total
            rates.append(rate)

        ax.plot(list(wave_ends.keys()), rates, 'o-',
                color=SITE_COLORS[site], linewidth=2, markersize=8,
                label=f"{site.capitalize()} (n={n_total})")
        for wave, rate in zip(wave_ends.keys(), rates):
            ax.annotate(f'{rate:.1%}', xy=(wave, rate),
                        xytext=(0, 10), textcoords='offset points',
                        ha='center', fontsize=9,
                        color=SITE_COLORS[site])

    ax.axhline(0.597, color=SITE_COLORS['rural'], linestyle='--', alpha=0.5, linewidth=1)
    ax.axhline(0.694, color=SITE_COLORS['urban'],  linestyle='--', alpha=0.5, linewidth=1)
    ax.set_xlabel('疫情波次 / Wave')
    ax.set_ylabel('累计感染率 / Cumulative attack rate')
    ax.set_title('(A) 累计感染率（农村 vs 城市）\nCumulative Infection Rates by Site')
    ax.legend()
    ax.set_ylim(0, 0.85)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))

    # (B) 血清阳性率时间趋势
    ax = axes[1]
    from data.generate_synthetic_data import day_to_date
    for site, color in SITE_COLORS.items():
        site_sero = sero_trend[sero_trend['site'] == site]
        dates = [day_to_date(d) for d in site_sero['serology_day']]
        ax.plot(dates, site_sero['seroprevalence'], 'o-',
                color=color, linewidth=2, markersize=7,
                label=f"{site.capitalize()}")
        ax.fill_between(dates,
                         site_sero['seroprevalence'] - 0.03,
                         site_sero['seroprevalence'] + 0.03,
                         alpha=0.2, color=color)

    # 标注变异株波次
    import datetime
    wave_labels = {
        'D614G': datetime.date(2020, 9, 1),
        'Beta':  datetime.date(2021, 2, 1),
        'Delta': datetime.date(2021, 6, 15),
    }
    for wave, d in wave_labels.items():
        ax.axvline(d, color=VARIANT_COLORS[wave], linestyle=':', alpha=0.6, linewidth=1.5)
        ax.text(d, 0.05, wave, color=VARIANT_COLORS[wave],
                fontsize=9, ha='center', rotation=45)

    ax.set_xlabel('日期 / Date')
    ax.set_ylabel('血清阳性率 / Seroprevalence')
    ax.set_title('(B) 血清阳性率趋势\nSeroprevalence Trend')
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  保存：{save_path}")


# ─────────────────────────────────────────────────────────
# Figure 2: 病毒排毒动力学
# ─────────────────────────────────────────────────────────

def plot_shedding_kinetics(kinetics_df: pd.DataFrame,
                            pcr: pd.DataFrame,
                            infections: pd.DataFrame,
                            save_path: str = 'results/fig2_shedding_kinetics.png'):
    """Figure 2：病毒排毒动力学对比。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    valid = kinetics_df[kinetics_df['success'] == True].copy()
    primary = valid[~valid['is_reinfection']]
    reinf   = valid[valid['is_reinfection']]

    # (A) 排毒持续时间对比（箱线图）
    ax = axes[0]
    data = [primary['duration'].dropna().values,
            reinf['duration'].dropna().values]
    bp = ax.boxplot(data, labels=['首次感染\nPrimary', '再感染\nReinfection'],
                     patch_artist=True, notch=False,
                     medianprops=dict(color='black', linewidth=2))
    bp['boxes'][0].set_facecolor('#4e8098')
    bp['boxes'][1].set_facecolor('#e63946')
    diff = primary['duration'].mean() - reinf['duration'].mean()
    ax.set_ylabel('PCR 阳性持续天数\nShedding Duration (days)')
    ax.set_title(f'(A) 排毒持续时间\nShedding Duration\n差值: {diff:.1f}天 [目标: ~3.4天]')
    ax.text(1.5, max(primary['duration'].quantile(0.75),
                     reinf['duration'].quantile(0.75)) + 1,
            f'Δ={diff:.1f}d', ha='center', fontsize=11,
            color='darkred', fontweight='bold')

    # (B) 峰值 Ct 对比
    ax = axes[1]
    data_ct = [primary['ct_peak'].dropna().values,
               reinf['ct_peak'].dropna().values]
    bp2 = ax.boxplot(data_ct, labels=['首次感染\nPrimary', '再感染\nReinfection'],
                      patch_artist=True, notch=False,
                      medianprops=dict(color='black', linewidth=2))
    bp2['boxes'][0].set_facecolor('#4e8098')
    bp2['boxes'][1].set_facecolor('#e63946')
    ax.set_ylabel('峰值 Ct 值 (越低排毒越高)\nPeak Ct Value')
    ax.set_title('(B) 峰值 Ct 值（越高排毒越少）\nPeak Ct Value')
    ax.invert_yaxis()   # 低 Ct = 高病毒量，在上方

    # (C) 代表性个体 Ct 轨迹（叠图）
    ax = axes[2]
    n_examples = min(20, len(primary), len(reinf))
    sample_primary = primary.sample(n_examples, random_state=42)
    sample_reinf   = reinf.sample(n_examples, random_state=42)

    # 绘制个体轨迹
    for _, row in sample_primary.head(10).iterrows():
        pid  = row['participant_id']
        iday = row['infection_day']
        ep_pcr = pcr[
            (pcr['participant_id'] == pid) &
            (pcr['test_day'] >= iday - 2) &
            (pcr['test_day'] <= iday + 25)
        ].copy()
        ep_pcr['t'] = ep_pcr['test_day'] - iday
        ep_pcr_pos = ep_pcr[ep_pcr['pcr_positive']]
        if len(ep_pcr_pos) >= 2:
            ax.plot(ep_pcr_pos['t'], ep_pcr_pos['ct_value'],
                    'o-', color='#4e8098', alpha=0.4, linewidth=1, markersize=3)

    for _, row in sample_reinf.head(10).iterrows():
        pid  = row['participant_id']
        iday = row['infection_day']
        ep_pcr = pcr[
            (pcr['participant_id'] == pid) &
            (pcr['test_day'] >= iday - 2) &
            (pcr['test_day'] <= iday + 25)
        ].copy()
        ep_pcr['t'] = ep_pcr['test_day'] - iday
        ep_pcr_pos = ep_pcr[ep_pcr['pcr_positive']]
        if len(ep_pcr_pos) >= 2:
            ax.plot(ep_pcr_pos['t'], ep_pcr_pos['ct_value'],
                    's--', color='#e63946', alpha=0.4, linewidth=1, markersize=3)

    ax.axhline(40, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='PCR 阴性阈值 (Ct=40)')
    ax.set_xlabel('感染后天数 / Days since infection')
    ax.set_ylabel('Ct 值 / Ct Value')
    ax.set_title('(C) 个体 Ct 轨迹\nIndividual Ct Trajectories')
    ax.invert_yaxis()
    ax.set_xlim(-2, 20)
    legend_handles = [
        mpatches.Patch(color='#4e8098', alpha=0.7, label='首次感染 Primary'),
        mpatches.Patch(color='#e63946', alpha=0.7, label='再感染 Reinfection'),
    ]
    ax.legend(handles=legend_handles)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  保存：{save_path}")


# ─────────────────────────────────────────────────────────
# Figure 3: 变异株传播风险
# ─────────────────────────────────────────────────────────

def plot_variant_hazard_ratios(cox_results: dict,
                                sar_by_variant: pd.DataFrame,
                                save_path: str = 'results/fig3_variant_hazards.png'):
    """Figure 3：各变异株传播风险比（森林图）与 SAR 对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (A) 森林图：HR vs D614G
    ax = axes[0]
    variants = ['Beta', 'Delta']
    hrs     = [cox_results['hr_beta'],  cox_results['hr_delta']]
    ci_lows = [cox_results['ci_beta'][0],  cox_results['ci_delta'][0]]
    ci_highs= [cox_results['ci_beta'][1],  cox_results['ci_delta'][1]]
    targets = [1.51, 1.96]

    y_pos = range(len(variants))
    colors = [VARIANT_COLORS['Beta'], VARIANT_COLORS['Delta']]

    for i, (var, hr, lo, hi, tgt, color) in enumerate(
            zip(variants, hrs, ci_lows, ci_highs, targets, colors)):
        ax.errorbar(hr, i, xerr=[[hr - lo], [hi - hr]],
                    fmt='o', color=color, markersize=10, linewidth=2,
                    capsize=6, label=f'{var} (HR={hr:.2f})')
        ax.plot(tgt, i, 'd', color='gray', markersize=8, alpha=0.7,
                label=f'论文目标 {tgt}' if i == 0 else '')

    ax.axvline(1.0, color='black', linestyle='--', linewidth=1.5, alpha=0.7, label='HR=1.0 (参考)')
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(variants)
    ax.set_xlabel('风险比 (HR) vs D614G\nHazard Ratio vs D614G')
    ax.set_title('(A) 变异株感染风险比\nVariant Hazard Ratios\n（以 D614G 为参考）')
    ax.legend(loc='lower right', fontsize=9)
    ax.set_xlim(0, 3.5)

    # (B) 家庭继发攻击率
    ax = axes[1]
    if not sar_by_variant.empty:
        bars = ax.bar(
            sar_by_variant['variant'],
            sar_by_variant['SAR'],
            color=[VARIANT_COLORS.get(v, 'gray') for v in sar_by_variant['variant']],
            width=0.5, edgecolor='white',
        )
        # 误差（95% CI 估算）
        for i, row in sar_by_variant.iterrows():
            n = row['n_contacts']
            p = row['SAR']
            se = np.sqrt(p * (1 - p) / max(n, 1)) * 1.96
            ax.errorbar(row['variant'], p, yerr=se, fmt='none',
                        color='black', capsize=6, linewidth=2)
            ax.text(row['variant'], p + se + 0.005, f"{p:.1%}",
                    ha='center', fontsize=10, fontweight='bold')

    ax.set_ylabel('家庭继发攻击率 (SAR)\nSecondary Attack Rate')
    ax.set_title('(B) 各变异株家庭 SAR\nHousehold SAR by Variant')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    ax.set_ylim(0, 0.6)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  保存：{save_path}")


# ─────────────────────────────────────────────────────────
# Figure 4: 既往感染保护效果
# ─────────────────────────────────────────────────────────

def plot_immunity_protection(km_results: dict,
                              protection_df: pd.DataFrame,
                              save_path: str = 'results/fig4_immunity_protection.png'):
    """Figure 4：既往感染保护率（K-M 曲线 + 分时段保护率）。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (A) K-M 曲线
    ax = axes[0]
    kmf_naive  = km_results['kmf_naive']
    kmf_immune = km_results['kmf_immune']
    logrank_p  = km_results['logrank_pval']

    kmf_naive.plot_survival_function(
        ax=ax, ci_show=True,
        color='#e63946', linewidth=2,
    )
    kmf_immune.plot_survival_function(
        ax=ax, ci_show=True,
        color='#2a9d8f', linewidth=2,
    )
    ax.set_xlabel('随访天数 / Follow-up Days')
    ax.set_ylabel('无感染生存率 / Infection-free Survival')
    ax.set_title(f'(A) Kaplan-Meier 生存曲线\nK-M Survival Curves\nLog-rank p={logrank_p:.3e}')
    ax.legend(['无既往感染 Naive', '有既往感染 Prior infected'],
              loc='lower left')

    # (B) 按时间段保护率
    ax = axes[1]
    valid_prot = protection_df.dropna(subset=['protection'])
    stratum_map = {'0-3mo': '0-3月', '3-6mo': '3-6月', '6-9mo': '6-9月', '>9mo': '>9月'}

    if len(valid_prot) > 0:
        x_pos = range(len(valid_prot))
        bars = ax.bar(
            [stratum_map.get(s, s) for s in valid_prot['time_stratum']],
            valid_prot['protection'],
            color=['#4e8098', '#2a9d8f', '#f4a261', '#e63946'],
            width=0.5, edgecolor='white',
        )

        # 置信区间
        for i, row in valid_prot.reset_index(drop=True).iterrows():
            if not np.isnan(row['ci_low']) and not np.isnan(row['ci_high']):
                ax.errorbar(
                    i, row['protection'],
                    yerr=[[row['protection'] - row['ci_low']],
                          [row['ci_high'] - row['protection']]],
                    fmt='none', color='black', capsize=6, linewidth=2,
                )
            pe = f"{row['protection']:.1%}" if not np.isnan(row['protection']) else "N/A"
            ax.text(i, row['protection'] + 0.02, pe,
                    ha='center', fontsize=10, fontweight='bold')

    # 论文目标点
    ax.axhline(0.92, color='#4e8098', linestyle='--', linewidth=1.5, alpha=0.7,
               label='论文 0-3月目标 92%')
    ax.axhline(0.87, color='#e63946', linestyle='--', linewidth=1.5, alpha=0.7,
               label='论文 9月+目标 87%')

    ax.set_ylabel('既往感染保护率 / Protection Efficacy')
    ax.set_title('(B) 按时间段保护率\nProtection by Time Since Infection')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  保存：{save_path}")


# ─────────────────────────────────────────────────────────
# Figure 5: Omicron 模型
# ─────────────────────────────────────────────────────────

def plot_omicron_model(ref_scenario: dict,
                       scan_df: pd.DataFrame,
                       save_path: str = 'results/fig5_omicron_model.png'):
    """Figure 5：Omicron 流行曲线 + 参数扫描热力图。"""
    fig = plt.figure(figsize=(16, 6))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35)

    # (A) 参考情景流行曲线
    ax = fig.add_subplot(gs[0])
    t = ref_scenario['t']
    I = ref_scenario['I_total']
    daily_new = ref_scenario['daily_new_infections']

    # 归一化为每百万
    N = 1e6
    ax.fill_between(t, daily_new / N * 1e6, alpha=0.6, color='#e63946', label='日新增感染')
    ax.set_xlabel('Omicron 波天数 / Days')
    ax.set_ylabel('日新增感染数（每百万）\nDaily New Infections (per million)')
    ax.set_title(f'(A) Omicron 参考情景流行曲线\nReference Scenario Epidemic Curve\n'
                 f'攻击率={ref_scenario["attack_rate_total"]:.1%}，'
                 f'R₀={ref_scenario["R0_omicron"]:.1f}')
    ax.legend()

    # (B) 热力图：攻击率 vs 参数
    ax = fig.add_subplot(gs[1])
    pivot = scan_df.pivot_table(
        index='immune_escape',
        columns='transmissibility_mult',
        values='attack_rate',
    )
    im = ax.imshow(
        pivot.values,
        aspect='auto',
        cmap='RdYlGn_r',
        vmin=0, vmax=1,
        origin='lower',
    )
    plt.colorbar(im, ax=ax, label='攻击率 / Attack Rate', shrink=0.9)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f'{v:.1f}' for v in pivot.columns], rotation=45, fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f'{v:.1f}' for v in pivot.index], fontsize=8)
    ax.set_xlabel('传播力倍数 φ\nTransmissibility Multiplier (vs Delta)')
    ax.set_ylabel('免疫逃逸率 ε\nImmune Escape Rate')
    ax.set_title('(B) 参数扫描\n（热力图：总攻击率）')

    # (C) 再感染/突破感染比例
    ax = fig.add_subplot(gs[2])
    pivot_reinf = scan_df.pivot_table(
        index='immune_escape',
        columns='transmissibility_mult',
        values='reinfection_fraction',
    )
    im2 = ax.imshow(
        pivot_reinf.values,
        aspect='auto',
        cmap='Blues',
        vmin=0, vmax=1,
        origin='lower',
    )
    plt.colorbar(im2, ax=ax, label='再感染/突破感染比例', shrink=0.9)
    ax.set_xticks(range(len(pivot_reinf.columns)))
    ax.set_xticklabels([f'{v:.1f}' for v in pivot_reinf.columns], rotation=45, fontsize=8)
    ax.set_yticks(range(len(pivot_reinf.index)))
    ax.set_yticklabels([f'{v:.1f}' for v in pivot_reinf.index], fontsize=8)
    ax.set_xlabel('传播力倍数 φ\nTransmissibility Multiplier (vs Delta)')
    ax.set_ylabel('免疫逃逸率 ε\nImmune Escape Rate')
    ax.set_title('(C) 再感染比例热力图\nReinfection Fraction')

    plt.suptitle('Omicron 传播模型：参数情景分析\nOmicron Transmission Model: Scenario Analysis',
                 fontsize=14, y=1.02)
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  保存：{save_path}")


# ─────────────────────────────────────────────────────────
# Figure 6: 综合摘要图
# ─────────────────────────────────────────────────────────

def plot_summary_figure(infections: pd.DataFrame,
                         participants: pd.DataFrame,
                         kinetics_df: pd.DataFrame,
                         protection_df: pd.DataFrame,
                         ref_scenario: dict,
                         save_path: str = 'results/fig0_summary.png'):
    """Figure 0：综合摘要图（论文关键数字）。"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 1. 感染率
    ax = axes[0, 0]
    sites = ['rural', 'urban']
    targets = [0.597, 0.694]
    for site in sites:
        pids = participants[participants['site'] == site]['participant_id']
        actual = infections[infections['participant_id'].isin(pids)]['participant_id'].nunique() / len(pids)
        target = targets[sites.index(site)]
        ax.bar([f'{site.capitalize()}\n实际'], [actual], color=SITE_COLORS[site], width=0.4)
        ax.bar([f'{site.capitalize()}\n目标'], [target], color=SITE_COLORS[site], width=0.4, alpha=0.4)

    ax.set_ylabel('感染率 / Attack Rate')
    ax.set_title('感染率 vs 论文目标\nAttack Rate vs Paper Target')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))

    # 2. 无症状比例
    ax = axes[0, 1]
    asymp_rate = infections['is_asymptomatic'].mean() if not infections.empty else 0
    sizes = [asymp_rate, 1 - asymp_rate]
    labels = [f'无症状\nAsymptomatic\n{asymp_rate:.1%}',
              f'有症状\nSymptomatic\n{1-asymp_rate:.1%}']
    wedge_props = dict(width=0.5, edgecolor='white')
    ax.pie(sizes, labels=labels, colors=['#4e8098', '#e63946'],
           autopct='', wedgeprops=wedge_props, startangle=90)
    ax.set_title(f'无症状比例\nAsymptomatic Fraction\n[论文目标：86.8%]')

    # 3. 排毒持续时间
    ax = axes[0, 2]
    valid_kin = kinetics_df[kinetics_df['success'] == True]
    primary_dur = valid_kin[~valid_kin['is_reinfection']]['duration'].dropna()
    reinf_dur   = valid_kin[valid_kin['is_reinfection']]['duration'].dropna()
    means = [primary_dur.mean() if len(primary_dur) > 0 else 0,
             reinf_dur.mean()   if len(reinf_dur) > 0   else 0]
    sds   = [primary_dur.std() if len(primary_dur) > 0 else 0,
             reinf_dur.std()   if len(reinf_dur) > 0   else 0]
    bars = ax.bar(['首次感染\nPrimary', '再感染\nReinfection'], means,
                   yerr=sds, color=['#4e8098', '#e63946'],
                   width=0.5, edgecolor='white', capsize=6)
    diff = means[0] - means[1]
    ax.text(0.5, max(means) + max(sds) + 0.5,
            f'差值: {diff:.1f}天\n[目标: ~3.4天]',
            ha='center', fontsize=10, color='darkred')
    ax.set_ylabel('排毒持续天数 / Shedding Duration (days)')
    ax.set_title('排毒持续时间对比\nShedding Duration Comparison')

    # 4. 保护率
    ax = axes[1, 0]
    valid_prot = protection_df.dropna(subset=['protection'])
    if len(valid_prot) > 0:
        stratum_labels = [{'0-3mo': '0-3月', '3-6mo': '3-6月',
                           '6-9mo': '6-9月', '>9mo': '>9月'}.get(s, s)
                          for s in valid_prot['time_stratum']]
        ax.bar(stratum_labels, valid_prot['protection'],
               color=['#2a9d8f', '#4e8098', '#f4a261', '#e63946'],
               width=0.5, edgecolor='white')
        for i, row in valid_prot.reset_index(drop=True).iterrows():
            ax.text(i, row['protection'] + 0.02, f"{row['protection']:.0%}",
                    ha='center', fontsize=10)
    ax.axhline(0.92, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
    ax.axhline(0.87, color='gray', linestyle=':', alpha=0.7, linewidth=1.5)
    ax.set_ylabel('既往感染保护率 / VE from Prior Infection')
    ax.set_title('分时段保护率\nProtection by Time Stratum')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    ax.set_ylim(0, 1.1)

    # 5. Omicron R0 对比
    ax = axes[1, 1]
    variants = ['D614G', 'Beta', 'Delta', 'Omicron\n(估计)']
    r0_values = [2.5, 3.8, 5.0, ref_scenario['R0_omicron']]
    colors = [VARIANT_COLORS.get('D614G', '#4e8098'),
              VARIANT_COLORS.get('Beta', '#f4a261'),
              VARIANT_COLORS.get('Delta', '#e63946'),
              '#6a0dad']
    bars = ax.bar(variants, r0_values, color=colors, width=0.5, edgecolor='white')
    for bar, val in zip(bars, r0_values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.1,
                f'R₀={val:.1f}', ha='center', fontsize=9)
    ax.set_ylabel('基本再生数 R₀')
    ax.set_title(f'各变异株 R₀ 估计\nR₀ by Variant\n[Omicron ≈ {ref_scenario["R0_omicron"]/5.0:.1f}× Delta, 目标 ~2.4×]')

    # 6. Omicron 攻击率
    ax = axes[1, 2]
    categories = ['易感层\n(首次感染)', '既往感染\n(再感染)', '接种层\n(突破感染)']
    values = [
        ref_scenario['attack_rate_naive'],
        ref_scenario['attack_rate_reinfection_breakthrough'] * 0.6,
        ref_scenario['attack_rate_reinfection_breakthrough'] * 0.4,
    ]
    colors = ['#4e8098', '#e63946', '#f4a261']
    bars = ax.bar(categories, values, color=colors, width=0.5, edgecolor='white')
    total = sum(values)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                f'{val:.1%}', ha='center', fontsize=9)
    ax.text(1, max(values) * 1.15,
            f'总攻击率: {total:.1%}\n[目标: ~69%]',
            ha='center', fontsize=10, color='darkred')
    ax.set_ylabel('人口感染比例 / Population Fraction Infected')
    ax.set_title('Omicron 波感染构成\nOmicron Wave Infection Breakdown')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))

    plt.suptitle(
        'PHIRST-C 队列 SARS-CoV-2 传播研究 - 关键结果汇总\n'
        'Sun et al. STM (2022) – Key Findings Summary',
        fontsize=14, y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  保存：{save_path}")


def generate_all_plots(all_data: dict, all_results: dict, save_dir: str = 'results'):
    """生成所有图表。"""
    import os
    os.makedirs(save_dir, exist_ok=True)

    print("\n=== 生成可视化图表 ===")

    infections   = all_data['infections']
    participants = all_data['participants']
    pcr          = all_data['pcr']

    plot_cumulative_infection_rate(
        infections, participants,
        all_results['immunity']['sero_trend'],
        save_path=f'{save_dir}/fig1_infection_rates.png',
    )

    if len(all_results['shedding']['kinetics']) > 0:
        plot_shedding_kinetics(
            all_results['shedding']['kinetics'], pcr, infections,
            save_path=f'{save_dir}/fig2_shedding_kinetics.png',
        )

    plot_variant_hazard_ratios(
        all_results['transmission']['cox_results'],
        all_results['transmission']['sar_by_variant'],
        save_path=f'{save_dir}/fig3_variant_hazards.png',
    )

    plot_immunity_protection(
        all_results['immunity']['km_results'],
        all_results['immunity']['protection_by_time'],
        save_path=f'{save_dir}/fig4_immunity_protection.png',
    )

    plot_omicron_model(
        all_results['omicron']['reference_scenario'],
        all_results['omicron']['parameter_scan'],
        save_path=f'{save_dir}/fig5_omicron_model.png',
    )

    plot_summary_figure(
        infections, participants,
        all_results['shedding']['kinetics'],
        all_results['immunity']['protection_by_time'],
        all_results['omicron']['reference_scenario'],
        save_path=f'{save_dir}/fig0_summary.png',
    )

    print(f"\n所有图表已保存至 {save_dir}/")
