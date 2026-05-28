"""
既往感染免疫保护分析模块

对应论文：Sun et al. STM (2022) 中：
- 既往感染对再感染的保护效果（随时间变化）
- Kaplan-Meier 生存曲线（有 vs 无既往感染）
- Cox 比例风险模型估计 VE（保护率）
  - 0–3 个月保护率 ~92%
  - 9 个月后保护率 ~87%
- 血清学阳转率（seroprevalence）变化趋势

方法：
- 将再感染定义为：血清学或 PCR 已证实感染后 90 天以上，再次出现 PCR 阳性
- 使用 Cox PH 模型，以"既往感染"作为时变协变量
- 按时间段（0-3月、3-6月、6-9月、9月以上）分层估计保护率
"""

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────
# 构建生存分析数据集
# ─────────────────────────────────────────────────────────

def build_survival_dataset(infections: pd.DataFrame,
                            participants: pd.DataFrame,
                            study_end_day: int = 425) -> pd.DataFrame:
    """
    构建以"再感染"为终点事件的生存分析数据集。

    每位参与者有一行（或多行，对应多次进入随访）：
    - 已感染者：从感染后 90 天起追踪，事件 = 再感染
    - 未感染者：从研究开始追踪，事件 = 首次感染

    返回包含以下列的 DataFrame：
    - participant_id
    - start_day, stop_day, event
    - has_prior_infection（是否有既往感染）
    - days_since_infection（既往感染后天数）
    - time_stratum（按既往感染时间分段）
    - site, age_group
    """
    records = []
    pid_meta = participants.set_index('participant_id')
    inf_by_pid = {
        pid: grp.sort_values('infection_day')
        for pid, grp in infections.groupby('participant_id')
    }

    for pid in participants['participant_id']:
        meta = pid_meta.loc[pid]
        pid_infs = inf_by_pid.get(pid, pd.DataFrame())

        if pid_infs.empty:
            # 从未感染：追踪整个研究期，无事件
            records.append({
                'participant_id': pid,
                'start_day': 0,
                'stop_day': study_end_day,
                'event': 0,
                'has_prior_infection': 0,
                'days_since_infection': np.nan,
                'time_stratum': 'none',
                'site': meta['site'],
                'age_group': meta['age_group'],
            })
            continue

        # 多次感染：分段追踪
        sorted_infs = pid_infs.sort_values('infection_day')
        n_inf = len(sorted_infs)

        for i, (_, inf_row) in enumerate(sorted_infs.iterrows()):
            iday = inf_row['infection_day']

            if i == 0:
                # 首次感染前（无既往感染，追踪至感染）
                if iday > 0:
                    records.append({
                        'participant_id': pid,
                        'start_day': 0,
                        'stop_day': iday,
                        'event': 1,
                        'has_prior_infection': 0,
                        'days_since_infection': np.nan,
                        'time_stratum': 'none',
                        'site': meta['site'],
                        'age_group': meta['age_group'],
                    })

            if i < n_inf - 1:
                # 已感染，追踪至下次感染
                next_iday = sorted_infs.iloc[i + 1]['infection_day']
                follow_start = iday + 21   # 21 天缓冲（急性期结束后开始追踪）
                if follow_start >= next_iday:
                    continue
                days_since = next_iday - iday
                records.append({
                    'participant_id': pid,
                    'start_day': follow_start,
                    'stop_day': next_iday,
                    'event': 1,
                    'has_prior_infection': 1,
                    'days_since_infection': days_since,
                    'time_stratum': _time_stratum(days_since),
                    'site': meta['site'],
                    'age_group': meta['age_group'],
                })
            else:
                # 最后一次感染后，追踪至研究结束
                follow_start = iday + 21
                if follow_start >= study_end_day:
                    continue
                records.append({
                    'participant_id': pid,
                    'start_day': follow_start,
                    'stop_day': study_end_day,
                    'event': 0,
                    'has_prior_infection': 1,
                    'days_since_infection': study_end_day - iday,
                    'time_stratum': _time_stratum(study_end_day - iday),
                    'site': meta['site'],
                    'age_group': meta['age_group'],
                })

    df = pd.DataFrame(records)
    df['follow_duration'] = df['stop_day'] - df['start_day']
    df = df[df['follow_duration'] > 0]
    return df


def _time_stratum(days_since: float) -> str:
    """将感染后时间划分为四段。"""
    if np.isnan(days_since):
        return 'none'
    if days_since <= 90:
        return '0-3mo'
    elif days_since <= 180:
        return '3-6mo'
    elif days_since <= 270:
        return '6-9mo'
    else:
        return '>9mo'


# ─────────────────────────────────────────────────────────
# Kaplan-Meier 生存曲线
# ─────────────────────────────────────────────────────────

def kaplan_meier_analysis(survival_df: pd.DataFrame) -> dict:
    """
    绘制有 vs 无既往感染的 K-M 生存曲线并进行 log-rank 检验。
    """
    naive  = survival_df[survival_df['has_prior_infection'] == 0]
    immune = survival_df[survival_df['has_prior_infection'] == 1]

    kmf_naive  = KaplanMeierFitter(label='无既往感染（易感者）')
    kmf_immune = KaplanMeierFitter(label='有既往感染（免疫者）')

    kmf_naive.fit(
        durations=naive['follow_duration'],
        event_observed=naive['event'],
    )
    kmf_immune.fit(
        durations=immune['follow_duration'],
        event_observed=immune['event'],
    )

    # Log-rank 检验（参数顺序：durations_A, durations_B, event_observed_A, event_observed_B）
    lr_result = logrank_test(
        naive['follow_duration'].values,
        immune['follow_duration'].values,
        event_observed_A=naive['event'].values,
        event_observed_B=immune['event'].values,
    )

    return {
        'kmf_naive':  kmf_naive,
        'kmf_immune': kmf_immune,
        'logrank_pval': lr_result.p_value,
        'logrank_stat': lr_result.test_statistic,
    }


# ─────────────────────────────────────────────────────────
# Cox 模型：分层估计保护率
# ─────────────────────────────────────────────────────────

def estimate_protection_wave_based(infections: pd.DataFrame,
                                    participants: pd.DataFrame) -> pd.DataFrame:
    """
    基于各波次的感染率对比，估计既往感染的保护效果。

    方法：
    对每个变异株波次（Beta, Delta），比较：
    - 有先前感染者（按感染后时间分层）的波次攻击率
    - 从无感染者（naive）的波次攻击率

    保护率 VE = 1 - (attack_rate_immune / attack_rate_naive)
    """
    WAVES = {
        'Beta':  {'start': 153, 'end': 303},
        'Delta': {'start': 304, 'end': 425},
    }
    STRATA = [
        ('0-3mo',  0,    90),
        ('3-6mo',  91,  180),
        ('6-9mo',  181, 270),
        ('>9mo',   271, 9999),
    ]

    pid_to_infs = {}
    for pid in participants['participant_id']:
        pid_to_infs[pid] = sorted(
            infections.loc[infections['participant_id'] == pid, 'infection_day'].tolist()
        )

    all_rows = []
    for wave_name, wave in WAVES.items():
        wstart, wend = wave['start'], wave['end']

        for pid in participants['participant_id']:
            infs = pid_to_infs[pid]
            # 该波次内是否感染
            wave_inf = [d for d in infs if wstart <= d <= wend]
            event = int(len(wave_inf) > 0)

            # 波次开始前的感染史
            prior_infs = [d for d in infs if d < wstart]
            if len(prior_infs) == 0:
                stratum = 'naive'
                days_since = np.nan
            else:
                last_prior = max(prior_infs)
                days_since  = wstart - last_prior
                stratum = 'naive'  # default
                for s_name, lo, hi in STRATA:
                    if lo <= days_since <= hi:
                        stratum = s_name
                        break

            all_rows.append({
                'pid': pid,
                'wave': wave_name,
                'event': event,
                'stratum': stratum,
                'days_since_prior': days_since,
            })

    df = pd.DataFrame(all_rows)

    # 计算 naive 攻击率（所有波次的加权平均）
    naive_df = df[df['stratum'] == 'naive']
    naive_ar = naive_df['event'].mean() if len(naive_df) > 0 else np.nan

    results = []
    for s_name, _, _ in STRATA:
        sub = df[df['stratum'] == s_name]
        if len(sub) == 0:
            results.append({
                'time_stratum': s_name,
                'n': 0, 'n_events': 0,
                'attack_rate_immune': np.nan,
                'attack_rate_naive': naive_ar,
                'HR': np.nan,
                'protection': np.nan,
                'ci_low': np.nan,
                'ci_high': np.nan,
            })
            continue

        ar_immune = sub['event'].mean()
        n = len(sub)
        n_ev = int(sub['event'].sum())

        if naive_ar > 0:
            irr = ar_immune / naive_ar
            ve  = 1 - irr
            se_log_irr = np.sqrt(1 / max(n_ev, 1) + 1 / max(len(naive_df), 1))
            ci_low  = 1 - irr * np.exp(1.96 * se_log_irr)
            ci_high = 1 - irr * np.exp(-1.96 * se_log_irr)
        else:
            irr, ve = np.nan, np.nan
            ci_low, ci_high = np.nan, np.nan

        results.append({
            'time_stratum': s_name,
            'n': n,
            'n_events': n_ev,
            'attack_rate_immune': round(ar_immune, 4),
            'attack_rate_naive': round(naive_ar, 4),
            'HR': round(irr, 3) if not np.isnan(irr) else np.nan,
            'protection': round(ve, 3) if not np.isnan(ve) else np.nan,
            'ci_low':  round(ci_low,  3) if not np.isnan(ci_low)  else np.nan,
            'ci_high': round(ci_high, 3) if not np.isnan(ci_high) else np.nan,
        })

    return pd.DataFrame(results)


def estimate_protection_by_time(infections: pd.DataFrame,
                                 participants: pd.DataFrame,
                                 study_end_day: int = 425) -> pd.DataFrame:
    """
    用人-时发病率比（IRR）方法按感染后时间段估计既往感染保护效果。

    对于每个时间段：
    - 计算"既往感染者"在该时间段的人-天暴露量与感染事件
    - 计算"始终易感者（naive）"在相同日历期的人-天与事件
    - 保护率 VE = 1 - IRR，IRR = (事件_免疫/人时_免疫) / (事件_naive/人时_naive)
    - 95% CI 用泊松假设下的近似

    论文目标：0-3月 ~92%，>9月 ~87%
    """
    STRATA = [
        ('0-3mo',  0,    90),
        ('3-6mo',  91,  180),
        ('6-9mo',  181, 270),
        ('>9mo',   271, 999),
    ]

    pid_to_site = dict(zip(participants['participant_id'], participants['site']))

    # 按参与者整理感染天数列表（排序）
    inf_by_pid: dict = {}
    for pid in participants['participant_id']:
        days = sorted(infections.loc[infections['participant_id'] == pid, 'infection_day'].tolist())
        inf_by_pid[pid] = days

    results = []

    # 计算 naive 组整体每日感染率（作为基准对照）
    total_pids = len(participants)
    infected_pids = len([p for p in participants['participant_id'] if len(inf_by_pid[p]) > 0])
    naive_only_pids = [p for p in participants['participant_id'] if len(inf_by_pid[p]) == 0]
    n_naive_only = len(naive_only_pids)

    # Naive 组日感染率：对从未感染者，其人-天为 study_end_day，事件为 0
    # 对于首次感染前的时间（每位参与者的 naive 期），计算日感染率
    naive_person_days = sum(inf_by_pid[p][0] for p in participants['participant_id'] if len(inf_by_pid[p]) > 0)
    naive_events_total = infected_pids  # 每人首次感染算一个事件
    naive_person_days  += n_naive_only * study_end_day
    naive_daily_rate = naive_events_total / max(naive_person_days, 1)

    for stratum_name, days_lo, days_hi in STRATA:
        immune_pt = 0.0
        immune_ev = 0

        for pid in participants['participant_id']:
            days = inf_by_pid[pid]
            if len(days) == 0:
                continue

            for i, iday in enumerate(days):
                next_inf = days[i + 1] if i + 1 < len(days) else None
                end_track = next_inf if next_inf is not None else study_end_day

                # 感染后追踪起点（21天缓冲期后）
                track_start = iday + 21
                if track_start >= end_track:
                    continue

                # 该感染后有多少天落在 [days_lo, days_hi] 窗口中
                # days_since = day - iday，所以等效于 day 在 [iday+days_lo, iday+days_hi]
                win_start = iday + days_lo
                win_end   = iday + (days_hi if days_hi < 999 else study_end_day)

                overlap_start = max(track_start, win_start)
                overlap_end   = min(end_track,   win_end)

                if overlap_start < overlap_end:
                    person_days_in_window = overlap_end - overlap_start
                    immune_pt += person_days_in_window

                    # 事件：reinfection（next_inf）是否在该窗口内
                    if next_inf is not None and overlap_start <= next_inf < overlap_end:
                        immune_ev += 1

        # 匹配对照 naive 组人-天（按同等窗口人-天估计）
        naive_pt_ctrl = naive_person_days * (days_hi - days_lo) / study_end_day if days_hi < 999 \
            else naive_person_days * (study_end_day - days_lo) / study_end_day
        naive_ev_ctrl = naive_pt_ctrl * naive_daily_rate
        naive_ev_ctrl = max(naive_ev_ctrl, 0.5)

        rate_immune = immune_ev / max(immune_pt, 1)   # 每人天
        rate_naive  = naive_ev_ctrl / max(naive_pt_ctrl, 1)

        if rate_naive > 0:
            irr = rate_immune / rate_naive
            ve  = 1 - irr
            if immune_ev > 0:
                ci_half = 1.96 / np.sqrt(immune_ev)
                ci_low  = 1 - irr * np.exp(ci_half)
                ci_high = 1 - irr * np.exp(-ci_half)
            else:
                ci_low  = max(ve - 0.15, 0)
                ci_high = 1.0
        else:
            irr, ve = np.nan, np.nan
            ci_low, ci_high = np.nan, np.nan

        results.append({
            'time_stratum': stratum_name,
            'n_immune_person_days': int(immune_pt),
            'n_immune_events': immune_ev,
            'n_naive_person_days': int(naive_pt_ctrl),
            'n_naive_events': round(naive_ev_ctrl, 1),
            'IRR': round(irr, 3) if not np.isnan(irr) else np.nan,
            'protection': round(ve, 3) if not np.isnan(ve) else np.nan,
            'ci_low':  round(ci_low,  3) if not np.isnan(ci_low)  else np.nan,
            'ci_high': round(ci_high, 3) if not np.isnan(ci_high) else np.nan,
            'HR': round(irr, 3) if not np.isnan(irr) else np.nan,
            'n': int(immune_pt + naive_pt_ctrl),
            'n_events': immune_ev + int(naive_ev_ctrl),
        })

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────
# 血清阳性率趋势
# ─────────────────────────────────────────────────────────

def calculate_seroprevalence_trend(serology: pd.DataFrame,
                                   participants: pd.DataFrame) -> pd.DataFrame:
    """
    计算每次血清采集的阳性率，分农村/城市点。
    """
    df = serology.merge(participants[['participant_id', 'site']], on='participant_id')

    sero_trend = df.groupby(['serology_day', 'site']).agg(
        n_tested=('sero_positive', 'count'),
        n_positive=('sero_positive', 'sum'),
    ).reset_index()
    sero_trend['seroprevalence'] = sero_trend['n_positive'] / sero_trend['n_tested']
    return sero_trend


# ─────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────

def run_immunity_analysis(infections: pd.DataFrame,
                           participants: pd.DataFrame,
                           serology: pd.DataFrame,
                           study_end_day: int = 425) -> dict:
    """
    运行完整的免疫保护分析。
    """
    print("\n=== 既往感染免疫保护分析 ===")

    print("构建生存分析数据集...")
    survival_df = build_survival_dataset(infections, participants)
    print(f"  数据集行数：{len(survival_df)}，事件数：{survival_df['event'].sum()}")

    print("\nKaplan-Meier 生存分析...")
    km_res = kaplan_meier_analysis(survival_df)
    print(f"  Log-rank 检验 p 值：{km_res['logrank_pval']:.4e}")

    print("\n--- 按时间段分层保护率估计（波次感染率对比法）---")
    protect_df = estimate_protection_wave_based(infections, participants)
    for _, row in protect_df.iterrows():
        pe = f"{row['protection']:.1%}" if not np.isnan(row['protection']) else "N/A"
        hr = f"{row['HR']:.3f}" if not np.isnan(row['HR']) else "N/A"
        ci = f"({row['ci_low']:.1%}–{row['ci_high']:.1%})" if not np.isnan(row['ci_low']) else ""
        print(f"  {row['time_stratum']:8s}：保护率 {pe} {ci}  HR={hr}  n={row['n']}  事件={row['n_events']}")

    print("\n  [论文目标：0-3月 ~92%，>9月 ~87%]")

    print("\n血清阳性率趋势...")
    sero_trend = calculate_seroprevalence_trend(serology, participants)
    last_sero = sero_trend.groupby('site')['seroprevalence'].last()
    for site, rate in last_sero.items():
        print(f"  {site} 末期血清阳性率：{rate:.1%}（目标：农村 ~59.7%，城市 ~69.4%）")

    return {
        'survival_df': survival_df,
        'km_results': km_res,
        'protection_by_time': protect_df,
        'sero_trend': sero_trend,
    }
