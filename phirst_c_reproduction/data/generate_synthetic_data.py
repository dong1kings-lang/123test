"""
合成数据生成模块
模拟 PHIRST-C 南非家庭队列数据

基于论文：Sun et al. Science Translational Medicine (2022)
DOI: 10.1126/scitranslmed.abo7081

数据特征：
- 222 个家庭，约 1200 名参与者
- 农村（Agincourt）+ 城市（Klerksdorp）两个点
- 随访：2020年7月 - 2021年8月（13个月）
- 每周两次 PCR 鼻拭子检测
- 每约 2 个月一次血清学检测
- 三波疫情：D614G、Beta、Delta
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)


# ─────────────────────────────────────────────────────────
# 全局参数
# ─────────────────────────────────────────────────────────
STUDY_START = date(2020, 7, 1)
STUDY_END   = date(2021, 8, 31)
N_DAYS      = (STUDY_END - STUDY_START).days + 1

N_HOUSEHOLDS_RURAL = 111
N_HOUSEHOLDS_URBAN = 111

# 各变异株流行时间窗口（近似）
WAVE_WINDOWS = {
    'D614G': (date(2020, 7, 1),  date(2020, 11, 30)),
    'Beta':  (date(2020, 12, 1), date(2021, 4, 30)),
    'Delta': (date(2021, 5, 1),  date(2021, 8, 31)),
}

# 家庭内继发攻击率（secondary attack rate）按变异株
# Beta ~ 1.51×D614G, Delta ~ 1.96×D614G
BASE_SAR = 0.12      # D614G 参考值
VARIANT_SAR = {
    'D614G': BASE_SAR,
    'Beta':  BASE_SAR * 1.51,
    'Delta': BASE_SAR * 1.96,
}

# 社区暴露概率（每天）
COMMUNITY_FORCE_OF_INFECTION = {
    'D614G': 0.0015,
    'Beta':  0.0020,
    'Delta': 0.0025,
}

# 无症状感染比例（论文报告 86.8%）
ASYMP_RATE = 0.868

# 既往感染保护效果（论文：3 个月内 92%，9 个月后 87%）
PROTECTION_EARLY = 0.92
PROTECTION_LATE  = 0.87

# 累计感染率目标（论文：农村 59.7%，城市 69.4%）
TARGET_ATTACK_RATE = {'rural': 0.597, 'urban': 0.694}

# PCR Ct 值参数（越低排毒量越高，通常阳性 < 40）
CT_PEAK_PRIMARY     = 22.0   # 首次感染峰值 Ct（对数尺度低=多）
CT_PEAK_REINF       = 26.0   # 再感染峰值 Ct 更高（排毒少）
CT_SD               = 3.5
SHEDDING_DURATION_PRIMARY = 12.0   # 天，首次感染
SHEDDING_DURATION_REINF   =  8.6   # 天，再感染（缩短约 3.4 天）


# ─────────────────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────────────────

def date_to_day(d: date) -> int:
    """将 date 转换为相对研究开始日的天数（0-indexed）。"""
    return (d - STUDY_START).days


def day_to_date(day) -> date:
    """将相对天数转回 date。"""
    return STUDY_START + timedelta(days=int(day))


def wave_at_day(day: int) -> str | None:
    """返回某天所属的主导变异株名称，若不在研究窗口内则返回 None。"""
    d = day_to_date(day)
    for variant, (start, end) in WAVE_WINDOWS.items():
        if start <= d <= end:
            return variant
    return None


def generate_wave_intensity(n_days: int) -> dict:
    """
    生成各变异株每天流行强度曲线（正态钟形近似流行波）。
    返回 {variant: np.array(n_days)} 强度归一化为 [0,1]。
    """
    intensity = {}
    for variant, (start, end) in WAVE_WINDOWS.items():
        mid = date_to_day(start + (end - start) / 2)
        sigma = (date_to_day(end) - date_to_day(start)) / 4
        days = np.arange(n_days)
        curve = np.exp(-0.5 * ((days - mid) / sigma) ** 2)
        intensity[variant] = curve
    return intensity


# ─────────────────────────────────────────────────────────
# 家庭与个人特征生成
# ─────────────────────────────────────────────────────────

def generate_households(n_rural: int = N_HOUSEHOLDS_RURAL,
                        n_urban: int = N_HOUSEHOLDS_URBAN) -> pd.DataFrame:
    """生成家庭基本信息表。"""
    records = []
    hid = 1
    for site, n in [('rural', n_rural), ('urban', n_urban)]:
        for _ in range(n):
            size = np.random.choice([3, 4, 5, 6, 7], p=[0.15, 0.30, 0.30, 0.15, 0.10])
            records.append({'household_id': hid, 'site': site, 'size': size})
            hid += 1
    return pd.DataFrame(records)


def generate_participants(households: pd.DataFrame) -> pd.DataFrame:
    """根据家庭表生成个人信息表。"""
    records = []
    pid = 1
    for _, hh in households.iterrows():
        for _ in range(hh['size']):
            age = np.random.choice(
                ['0-4', '5-17', '18-44', '45-64', '65+'],
                p=[0.10, 0.25, 0.35, 0.20, 0.10]
            )
            sex = np.random.choice(['M', 'F'])
            # 基础免疫脆弱性因子（高年龄略高）
            vuln = {'0-4': 1.1, '5-17': 0.8, '18-44': 1.0, '45-64': 1.2, '65+': 1.4}[age]
            records.append({
                'participant_id': pid,
                'household_id': hh['household_id'],
                'site': hh['site'],
                'age_group': age,
                'sex': sex,
                'vulnerability': vuln,
            })
            pid += 1
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────
# 感染事件模拟
# ─────────────────────────────────────────────────────────

def simulate_infections(participants: pd.DataFrame,
                        households: pd.DataFrame) -> pd.DataFrame:
    """
    使用离散时间危险模型模拟感染事件。

    每天对每位参与者计算感染危险，考虑：
    1. 社区暴露（当前流行强度 × 基础社区 FOI）
    2. 家庭内暴露（家庭内当前感染人数 × SAR / 感染期天数）
    3. 既往感染带来的保护（按感染后时间衰减）

    返回感染事件表，每行一次感染，包含开始/结束日期和变异株。
    """
    wave_intensity = generate_wave_intensity(N_DAYS)

    # 按比例调整社区 FOI 以接近目标攻击率
    adj_foi = {'rural': 0.85, 'urban': 0.95}

    # 追踪每位参与者状态
    pid_list = participants['participant_id'].tolist()
    pid_to_hid = dict(zip(participants['participant_id'],
                          participants['household_id']))
    pid_to_site = dict(zip(participants['participant_id'],
                           participants['site']))
    pid_to_vuln = dict(zip(participants['participant_id'],
                           participants['vulnerability']))
    hid_to_pids = participants.groupby('household_id')['participant_id'].apply(list).to_dict()

    # 感染状态：None 或感染开始天
    infection_start  = {p: None for p in pid_list}  # 当前感染开始天
    infection_end    = {p: -999 for p in pid_list}   # 上次感染结束天
    last_infect_day  = {p: None for p in pid_list}   # 上次感染开始天

    infection_events = []  # 收集所有感染事件

    for day in range(N_DAYS):
        variant = wave_at_day(day)
        if variant is None:
            continue

        # 各变异株当天流行强度
        intensities = {v: wave_intensity[v][day] for v in WAVE_WINDOWS}

        for pid in pid_list:
            # 如果当前正在感染中，检查是否结束
            if infection_start[pid] is not None:
                duration = SHEDDING_DURATION_PRIMARY
                if last_infect_day[pid] is not None and last_infect_day[pid] < day - 30:
                    duration = SHEDDING_DURATION_REINF
                if day - infection_start[pid] >= duration:
                    infection_end[pid]   = day
                    infection_start[pid] = None
                continue

            # 既往感染保护
            protection = 0.0
            if last_infect_day[pid] is not None:
                days_since = day - last_infect_day[pid]
                if days_since <= 90:
                    protection = PROTECTION_EARLY
                else:
                    # 线性衰减：90 天 -> 270 天，从 EARLY 降至 LATE
                    t = min((days_since - 90) / 180, 1.0)
                    protection = PROTECTION_EARLY - t * (PROTECTION_EARLY - PROTECTION_LATE)

            site = pid_to_site[pid]
            vuln = pid_to_vuln[pid]
            adj   = adj_foi[site]

            # 社区 FOI
            lambda_community = (
                COMMUNITY_FORCE_OF_INFECTION[variant]
                * intensities[variant]
                * adj * vuln
            )

            # 家庭内 FOI
            hid = pid_to_hid[pid]
            hh_members = hid_to_pids[hid]
            infectious_hh = sum(
                1 for m in hh_members
                if m != pid and infection_start[m] is not None
            )
            lambda_household = (
                VARIANT_SAR[variant]
                * infectious_hh
                / max(len(hh_members) - 1, 1)
                * intensities[variant]
                * adj
            )

            lambda_total = (lambda_community + lambda_household) * (1 - protection)
            p_infect = 1 - np.exp(-lambda_total)

            if np.random.random() < p_infect:
                infection_start[pid] = day
                is_reinf = (last_infect_day[pid] is not None)
                is_asymp = np.random.random() < ASYMP_RATE

                infection_events.append({
                    'participant_id': pid,
                    'household_id': pid_to_hid[pid],
                    'site': pid_to_site[pid],
                    'infection_day': day,
                    'variant': variant,
                    'is_reinfection': is_reinf,
                    'is_asymptomatic': is_asymp,
                    'prev_infection_day': last_infect_day[pid],
                })
                last_infect_day[pid] = day

    df = pd.DataFrame(infection_events)
    if not df.empty:
        df['infection_date'] = df['infection_day'].apply(day_to_date)
    return df


# ─────────────────────────────────────────────────────────
# PCR 检测数据生成
# ─────────────────────────────────────────────────────────

def generate_pcr_schedule() -> list[int]:
    """
    生成每周两次 PCR 检测日（0-indexed 天数）。
    近似为每 3-4 天一次检测。
    """
    days = []
    d = 0
    while d < N_DAYS:
        days.append(d)
        d += np.random.choice([3, 4])
    return days


def generate_ct_trajectory(infection_day: int,
                           is_reinfection: bool,
                           pcr_days: list[int]) -> pd.DataFrame:
    """
    为单次感染生成 Ct 值轨迹（分段线性模型）。

    Ct 值随时间变化：
    - 感染后 3 天内：Ct 从高值（~38）下降到峰值（~22）
    - 峰值后：Ct 缓慢上升直至结束（>40 为阴性）
    """
    peak_ct = CT_PEAK_REINF if is_reinfection else CT_PEAK_PRIMARY
    peak_ct += np.random.normal(0, CT_SD)

    duration = SHEDDING_DURATION_REINF if is_reinfection else SHEDDING_DURATION_PRIMARY
    duration += np.random.normal(0, 1.5)
    duration = max(duration, 4)

    ramp_days = 3  # 升至峰值（Ct 下降）的天数

    records = []
    for day in pcr_days:
        delta = day - infection_day
        if delta < 0 or delta > duration:
            ct = np.random.normal(40, 1.0)  # 阴性背景
            positive = False
        elif delta <= ramp_days:
            # Ct 从 38 线性降至 peak_ct
            ct = 38 - (38 - peak_ct) * (delta / ramp_days)
            ct += np.random.normal(0, 1.0)
            positive = ct < 40
        else:
            # Ct 从 peak_ct 线性升至 42（阴性）
            remaining = duration - ramp_days
            frac = (delta - ramp_days) / remaining
            ct = peak_ct + (42 - peak_ct) * frac
            ct += np.random.normal(0, 1.0)
            positive = ct < 40

        records.append({'day': day, 'ct_value': ct, 'pcr_positive': positive})
    return pd.DataFrame(records)


def generate_pcr_dataset(participants: pd.DataFrame,
                         infections: pd.DataFrame) -> pd.DataFrame:
    """
    为所有参与者生成完整 PCR 检测数据集。
    每位参与者有规律检测记录，感染期间 Ct < 40。
    """
    pcr_days = generate_pcr_schedule()
    records = []

    for pid in participants['participant_id']:
        pid_infections = infections[infections['participant_id'] == pid]

        for day in pcr_days:
            ct = np.random.normal(40.5, 0.8)   # 默认阴性
            positive = False
            variant = None
            episode_id = None

            for i, (_, inf) in enumerate(pid_infections.iterrows()):
                iday = inf['infection_day']
                is_reinf = inf['is_reinfection']
                dur = SHEDDING_DURATION_REINF if is_reinf else SHEDDING_DURATION_PRIMARY
                if iday <= day <= iday + dur:
                    delta = day - iday
                    peak_ct = CT_PEAK_REINF if is_reinf else CT_PEAK_PRIMARY
                    peak_ct += np.random.normal(0, 1.5)
                    ramp = 3
                    if delta <= ramp:
                        ct = 38 - (38 - peak_ct) * (delta / ramp)
                    else:
                        remaining = dur - ramp
                        frac = (delta - ramp) / max(remaining, 1)
                        ct = peak_ct + (42 - peak_ct) * frac
                    ct += np.random.normal(0, 1.0)
                    positive = ct < 40
                    variant = inf['variant']
                    episode_id = i
                    break

            records.append({
                'participant_id': pid,
                'test_day': day,
                'test_date': day_to_date(day),
                'ct_value': round(ct, 2),
                'pcr_positive': positive,
                'variant': variant,
                'episode_id': episode_id,
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────
# 血清学数据生成
# ─────────────────────────────────────────────────────────

def generate_serology_dataset(participants: pd.DataFrame,
                              infections: pd.DataFrame) -> pd.DataFrame:
    """
    每约 2 个月一次血清检测（Roche Elecsys Anti-SARS-CoV-2）。
    若最近 14 天内有感染事件，血清可能转阳。
    """
    sero_days = list(range(0, N_DAYS, 60))   # 每 60 天一次
    records = []

    for pid in participants['participant_id']:
        pid_infections = set(
            infections.loc[infections['participant_id'] == pid, 'infection_day'].tolist()
        )
        sero_positive_from = None  # 第一次血清阳转的天数

        for day in sero_days:
            # 若之前已有感染（14 天后抗体出现）
            infected_before = any(iday <= day - 14 for iday in pid_infections)
            if infected_before and sero_positive_from is None:
                first_inf = min(d for d in pid_infections if d <= day - 14)
                sero_positive_from = first_inf + 14

            sero_pos = (sero_positive_from is not None and day >= sero_positive_from)
            # 添加少量假阳性/假阴性
            if sero_pos and np.random.random() < 0.02:   # 2% 假阴
                sero_pos = False
            if not sero_pos and np.random.random() < 0.005:  # 0.5% 假阳
                sero_pos = True

            records.append({
                'participant_id': pid,
                'serology_day': day,
                'serology_date': day_to_date(day),
                'sero_positive': sero_pos,
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────
# 主函数：生成并保存所有数据集
# ─────────────────────────────────────────────────────────

def generate_all_datasets(save_dir: str = 'results') -> dict:
    """
    生成完整合成数据集，返回字典包含所有 DataFrame。

    Returns
    -------
    {
        'households': pd.DataFrame,
        'participants': pd.DataFrame,
        'infections': pd.DataFrame,
        'pcr': pd.DataFrame,
        'serology': pd.DataFrame,
    }
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    print("生成家庭信息...")
    households = generate_households()

    print("生成参与者信息...")
    participants = generate_participants(households)
    print(f"  共 {len(households)} 个家庭，{len(participants)} 名参与者")

    print("模拟感染事件...")
    infections = simulate_infections(participants, households)
    n_inf = len(infections)
    n_part = len(participants)
    print(f"  总感染事件：{n_inf}，感染过的参与者：{infections['participant_id'].nunique()}")
    if n_inf > 0:
        for site in ['rural', 'urban']:
            site_p = participants[participants['site'] == site]['participant_id']
            site_inf = infections[infections['participant_id'].isin(site_p)]
            rate = site_inf['participant_id'].nunique() / len(site_p)
            print(f"  {site} 感染率：{rate:.1%}（目标 {TARGET_ATTACK_RATE[site]:.1%}）")

    print("生成 PCR 检测数据...")
    pcr = generate_pcr_dataset(participants, infections)
    print(f"  PCR 记录总数：{len(pcr):,}")

    print("生成血清学数据...")
    serology = generate_serology_dataset(participants, infections)
    print(f"  血清学记录总数：{len(serology):,}")

    # 保存 CSV
    households.to_csv(f'{save_dir}/households.csv', index=False)
    participants.to_csv(f'{save_dir}/participants.csv', index=False)
    infections.to_csv(f'{save_dir}/infections.csv', index=False)
    pcr.to_csv(f'{save_dir}/pcr_data.csv', index=False)
    serology.to_csv(f'{save_dir}/serology_data.csv', index=False)
    print(f"\n数据已保存至 {save_dir}/")

    return {
        'households': households,
        'participants': participants,
        'infections': infections,
        'pcr': pcr,
        'serology': serology,
    }


if __name__ == '__main__':
    datasets = generate_all_datasets(save_dir='../results')
