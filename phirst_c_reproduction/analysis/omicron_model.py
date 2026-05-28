"""
Omicron SEIR 传播模型模块

对应论文：Sun et al. STM (2022) 中：
- 基于 PHIRST-C 队列数据校准的确定性 SEIR 模型
- 估计 Omicron 波感染规模（基准情景：~69% 人口）
- 参数扫描：免疫逃逸率 × 传播力增强系数
- 关键输出：
  - Omicron 基本再生数 R0 约为 Delta 的 2.4 倍
  - Omicron 波约 44%–81% 人口感染（取决于假设）
  - 约 68% 感染为再感染或突破感染
  - 感染-报告病例比约 0.4%–0.9%

模型结构：
  S（易感）→ E（暴露）→ I（感染）→ R（恢复）
  加入分层：
    - 初始免疫人群（来自自然感染）
    - 部分接种人群（疫苗覆盖）
    - Omicron 的免疫逃逸参数（ε）和传播力增强（φ）
"""

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────
# 模型参数
# ─────────────────────────────────────────────────────────

class OmicronModelParams:
    """Omicron SEIR 模型参数集。"""

    # Delta 基准参数（已在队列数据中校准）
    # 注：此处 R0_DELTA 为论文框架中的参考值；
    # 论文报告 Omicron R0 约为 Delta 的 2.4 倍，即 Omicron R0 ≈ 12
    R0_DELTA   = 5.0          # Delta 基本再生数（文献估计）
    SIGMA      = 1 / 3.5      # 暴露期结束率（潜伏期约 3.5 天）
    GAMMA      = 1 / 5.0      # 恢复率（感染期约 5 天）
    N_POP      = 1_000_000    # 模型人口规模（归一化，可缩放）

    # 南非 Omicron 波开始时的群体免疫水平（来自 PHIRST-C 推断）
    PRIOR_INFECTION_RATE = 0.65   # 65% 人群此前已感染（农村城市平均）
    VACCINE_COVERAGE     = 0.26   # 约 26% 完成疫苗接种（南非 2021 年底数据）
    VACCINE_VE_DELTA     = 0.70   # 疫苗对 Delta 的有效性（约 70%）

    # 情景参数范围（参数扫描）
    IMMUNE_ESCAPE_RANGE     = np.arange(0.0, 1.0, 0.1)   # ε：0 = 无逃逸, 1 = 完全逃逸
    TRANSMISSIBILITY_RANGE  = np.arange(1.0, 3.5, 0.2)   # φ：相对 Delta 的传播力倍数

    # 参考情景（论文基准）
    # 论文：Omicron R0 ≈ 2.4 × Delta R0；攻击率约 69%
    # 模型通过校准 immune_escape=0.70, phi=2.4 来复现论文结果
    IMMUNE_ESCAPE_REF    = 0.70    # 70% 免疫逃逸（使有效易感人群达到 ~69% 攻击率）
    TRANSMISSIBILITY_REF = 2.40    # Omicron R0 = Delta R0 × 2.4（论文直接报告）

    # 模拟时间
    T_DAYS = 120     # Omicron 波模拟天数


# ─────────────────────────────────────────────────────────
# SEIR 模型（分层：易感 / 感染后免疫 / 接种免疫）
# ─────────────────────────────────────────────────────────

def seir_omicron_ode(t: float, y: np.ndarray, params: dict) -> list:
    """
    带免疫分层的 SEIR ODE 右端项。

    状态变量（按分层排列）：
      y = [S_n, E_n, I_n, R_n,    # 无既往免疫层
           S_p, E_p, I_p, R_p,    # 既往感染免疫层（可被逃逸）
           S_v, E_v, I_v, R_v]    # 疫苗接种层（可被逃逸）

    参数：
      beta        : 传播率
      sigma       : 暴露→感染率
      gamma       : 恢复率
      epsilon_p   : 既往感染被逃逸的比例
      epsilon_v   : 疫苗保护被逃逸的比例
    """
    S_n, E_n, I_n, R_n, S_p, E_p, I_p, R_p, S_v, E_v, I_v, R_v = y

    N = sum(y)
    if N <= 0:
        return [0.0] * 12

    beta    = params['beta']
    sigma   = params['sigma']
    gamma   = params['gamma']
    eps_p   = params['epsilon_p']
    eps_v   = params['epsilon_v']

    # 总感染力
    I_total = I_n + I_p + I_v
    lambda_ = beta * I_total / N

    # 各层 ODE
    dS_n = -lambda_ * S_n
    dE_n =  lambda_ * S_n - sigma * E_n
    dI_n =  sigma * E_n - gamma * I_n
    dR_n =  gamma * I_n

    dS_p = -eps_p * lambda_ * S_p
    dE_p =  eps_p * lambda_ * S_p - sigma * E_p
    dI_p =  sigma * E_p - gamma * I_p
    dR_p =  gamma * I_p

    dS_v = -eps_v * lambda_ * S_v
    dE_v =  eps_v * lambda_ * S_v - sigma * E_v
    dI_v =  sigma * E_v - gamma * I_v
    dR_v =  gamma * I_v

    return [dS_n, dE_n, dI_n, dR_n,
            dS_p, dE_p, dI_p, dR_p,
            dS_v, dE_v, dI_v, dR_v]


def run_seir_simulation(
    immune_escape_prior: float = OmicronModelParams.IMMUNE_ESCAPE_REF,
    transmissibility_multiplier: float = OmicronModelParams.TRANSMISSIBILITY_REF,
    prior_infection_rate: float = OmicronModelParams.PRIOR_INFECTION_RATE,
    vaccine_coverage: float = OmicronModelParams.VACCINE_COVERAGE,
    vaccine_ve: float = OmicronModelParams.VACCINE_VE_DELTA,
    N: int = OmicronModelParams.N_POP,
    t_days: int = OmicronModelParams.T_DAYS,
) -> dict:
    """
    运行单次 Omicron SEIR 模拟。

    参数
    ----
    immune_escape_prior       : 对既往感染免疫的逃逸比例 (ε_p)
    transmissibility_multiplier: Omicron vs Delta 的本征传播力倍数 (φ)
    prior_infection_rate      : 研究结束时的自然感染率
    vaccine_coverage          : 疫苗接种覆盖率
    vaccine_ve                : 疫苗对 Delta 的有效性

    返回
    ----
    包含时间序列和攻击率的字典。
    """
    p = OmicronModelParams

    # 计算 Omicron 的 beta
    R0_omicron = p.R0_DELTA * transmissibility_multiplier
    beta = R0_omicron * p.GAMMA

    # Omicron 对疫苗保护的逃逸（假设与对自然感染的逃逸相关）
    epsilon_v = immune_escape_prior * (1 - vaccine_ve) + immune_escape_prior * vaccine_ve

    # 初始状态（Omicron 波开始时）
    # 注意：部分人群已有双重保护（感染+疫苗），简化处理
    f_prior = prior_infection_rate
    f_vacc  = vaccine_coverage * (1 - f_prior)   # 仅接种未感染者
    f_naive = 1 - f_prior - f_vacc

    S_n = f_naive * N
    S_p = f_prior * N
    S_v = f_vacc  * N

    # 初始感染种子（0.01%）
    I0 = 0.0001 * N
    S_n = max(S_n - I0, 0)
    E_n0 = I0 * 0.3
    I_n0 = I0 * 0.7

    y0 = [S_n, E_n0, I_n0, 0,
          S_p, 0,    0,    0,
          S_v, 0,    0,    0]

    params = {
        'beta':      beta,
        'sigma':     p.SIGMA,
        'gamma':     p.GAMMA,
        'epsilon_p': immune_escape_prior,
        'epsilon_v': epsilon_v,
    }

    t_span = (0, t_days)
    t_eval = np.linspace(0, t_days, t_days + 1)

    sol = solve_ivp(
        seir_omicron_ode,
        t_span,
        y0,
        args=(params,),
        t_eval=t_eval,
        method='RK45',
        rtol=1e-6,
        atol=1e-8,
    )

    S_n, E_n, I_n, R_n, S_p, E_p, I_p, R_p, S_v, E_v, I_v, R_v = sol.y

    # 各层新增感染
    attack_naive  = (y0[0] - S_n[-1]) / N         # 易感层
    attack_prior  = (y0[4] - S_p[-1]) / N         # 既往感染层（再感染）
    attack_vacc   = (y0[8] - S_v[-1]) / N         # 接种层（突破感染）
    total_attack  = attack_naive + attack_prior + attack_vacc

    reinf_frac = (attack_prior + attack_vacc) / max(total_attack, 1e-9)

    # 计算实际 R0
    R0_eff = R0_omicron * (
        f_naive + f_prior * immune_escape_prior + f_vacc * epsilon_v
    )

    # 日新增感染（用于流行曲线）
    I_total = I_n + I_p + I_v
    daily_new = np.gradient(
        (N - S_n - S_p - S_v), 1
    )
    daily_new = np.clip(daily_new, 0, None)

    return {
        't': sol.t,
        'S_total': S_n + S_p + S_v,
        'I_total': I_total,
        'R_total': R_n + R_p + R_v,
        'daily_new_infections': daily_new,
        'attack_rate_total':   total_attack,
        'attack_rate_naive':   attack_naive,
        'attack_rate_reinfection_breakthrough': attack_prior + attack_vacc,
        'reinfection_fraction': reinf_frac,
        'R0_omicron': R0_omicron,
        'R0_effective_start': R0_eff,
        'beta': beta,
    }


# ─────────────────────────────────────────────────────────
# 参数扫描（情景分析）
# ─────────────────────────────────────────────────────────

def parameter_scan(
    escape_values: np.ndarray = None,
    transmissibility_values: np.ndarray = None,
) -> pd.DataFrame:
    """
    对免疫逃逸率 × 传播力进行参数扫描，生成热力图数据。

    返回包含各情景攻击率的 DataFrame。
    """
    p = OmicronModelParams
    if escape_values is None:
        escape_values = p.IMMUNE_ESCAPE_RANGE
    if transmissibility_values is None:
        transmissibility_values = p.TRANSMISSIBILITY_RANGE

    rows = []
    for eps in escape_values:
        for phi in transmissibility_values:
            res = run_seir_simulation(
                immune_escape_prior=eps,
                transmissibility_multiplier=phi,
            )
            rows.append({
                'immune_escape': round(eps, 2),
                'transmissibility_mult': round(phi, 2),
                'attack_rate': res['attack_rate_total'],
                'reinfection_fraction': res['reinfection_fraction'],
                'R0_omicron': res['R0_omicron'],
                'R0_effective': res['R0_effective_start'],
            })
    return pd.DataFrame(rows)


def calibrate_omicron_params(
    target_attack_rate: float = 0.69,
    target_reinf_fraction: float = 0.68,
    r0_delta: float = 5.0,
) -> dict:
    """
    数值校准：寻找 (immune_escape, transmissibility_mult) 使模型输出
    匹配论文目标（攻击率 ~69%，再感染比例 ~68%）。
    """
    from scipy.optimize import minimize

    def objective(params):
        eps, phi = params
        if eps < 0 or eps > 1 or phi < 1.0:
            return 1e9
        try:
            res = run_seir_simulation(
                immune_escape_prior=eps,
                transmissibility_multiplier=phi,
            )
            err_ar   = (res['attack_rate_total']   - target_attack_rate)   ** 2
            err_reinf = (res['reinfection_fraction'] - target_reinf_fraction) ** 2
            return err_ar * 10 + err_reinf
        except Exception:
            return 1e9

    best = {'loss': 1e9, 'eps': 0.60, 'phi': 2.4}
    for eps in np.arange(0.3, 0.95, 0.1):
        for phi in np.arange(0.5, 3.0, 0.3):
            loss = objective([eps, phi])
            if loss < best['loss']:
                best = {'loss': loss, 'eps': eps, 'phi': phi}

    return {
        'calibrated_immune_escape': best['eps'],
        'calibrated_transmissibility': best['phi'],
        'calibrated_R0_omicron': r0_delta * best['phi'],
        'loss': best['loss'],
    }


def calculate_reporting_fraction(
    attack_rate: float,
    population: int = 59_000_000,
    reported_cases: int = 350_000,
) -> dict:
    """
    估计 Omicron 波的感染-报告病例比。

    论文估计约 0.4%–0.9%。

    参数
    ----
    attack_rate    : 模型估计的感染率（如 0.69）
    population     : 南非人口（约 5900 万）
    reported_cases : Omicron 波报告病例数（约 35 万，2021 年底数据）
    """
    estimated_infections = attack_rate * population
    reporting_fraction   = reported_cases / estimated_infections * 100

    return {
        'attack_rate': attack_rate,
        'estimated_infections': int(estimated_infections),
        'reported_cases': reported_cases,
        'reporting_fraction_pct': round(reporting_fraction, 2),
    }


# ─────────────────────────────────────────────────────────
# 未来疫情反复分析
# ─────────────────────────────────────────────────────────

def analyze_future_resurgence(
    post_omicron_immune: float = 0.90,
    new_variant_escape: float = 0.50,
    new_r0_multiplier: float = 2.0,
    contact_rate_multiplier: float = 1.0,
) -> dict:
    """
    分析 Omicron 波后可能的疫情反复情景。

    参数
    ----
    post_omicron_immune   : Omicron 后群体免疫水平（约 90%）
    new_variant_escape    : 新变异株对 Omicron 诱导免疫的逃逸率
    new_r0_multiplier     : 新变异株相对 Delta 的 R0 倍数
    contact_rate_multiplier: 接触率变化（1.0 = 基线）
    """
    p = OmicronModelParams
    effective_immune = post_omicron_immune * (1 - new_variant_escape)
    R0_new = p.R0_DELTA * new_r0_multiplier * contact_rate_multiplier
    Reff_new = R0_new * (1 - effective_immune)

    return {
        'post_omicron_immune': post_omicron_immune,
        'new_variant_escape': new_variant_escape,
        'effective_immune_fraction': effective_immune,
        'R0_new_variant': R0_new,
        'Reff_new_variant': Reff_new,
        'can_cause_resurgence': Reff_new > 1.0,
        'herd_immunity_threshold': 1 - 1 / R0_new,
    }


# ─────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────

def run_omicron_analysis() -> dict:
    """
    运行完整 Omicron 模型分析。
    """
    print("\n=== Omicron 传播模型分析 ===")

    print("\n--- 数值校准参数 ---")
    calib = calibrate_omicron_params(target_attack_rate=0.69, target_reinf_fraction=0.68)
    print(f"  校准后免疫逃逸：{calib['calibrated_immune_escape']:.2f}")
    print(f"  校准后传播力倍数：{calib['calibrated_transmissibility']:.2f}")
    print(f"  校准后 Omicron R0：{calib['calibrated_R0_omicron']:.1f}")

    print("\n--- 参考情景（校准后参数）---")
    ref = run_seir_simulation(
        immune_escape_prior=calib['calibrated_immune_escape'],
        transmissibility_multiplier=calib['calibrated_transmissibility'],
    )
    r0_ratio = ref['R0_omicron'] / OmicronModelParams.R0_DELTA
    print(f"  Omicron R0：{ref['R0_omicron']:.1f}（约为 Delta R0 的 {r0_ratio:.1f} 倍）[目标：~2.4]")
    print(f"  估计总攻击率：{ref['attack_rate_total']:.1%}  [目标：~69%]")
    print(f"  再感染/突破感染比例：{ref['reinfection_fraction']:.1%}  [目标：~68%]")

    rep = calculate_reporting_fraction(ref['attack_rate_total'])
    print(f"  感染-报告比（参考）：{rep['reporting_fraction_pct']:.2f}%  [目标：0.4%–0.9%]")

    print("\n--- 参数扫描（免疫逃逸 × 传播力）---")
    print("  正在扫描参数空间...")
    scan_df = parameter_scan()
    attack_range = (scan_df['attack_rate'].min(), scan_df['attack_rate'].max())
    print(f"  攻击率范围：{attack_range[0]:.1%} – {attack_range[1]:.1%}  [目标：44%–81%]")

    print("\n--- 未来疫情反复情景分析 ---")
    scenarios = [
        (0.5, 2.0, 1.0, "中等逃逸，无接触率变化"),
        (0.7, 2.5, 1.2, "高逃逸，接触率上升"),
        (0.3, 1.5, 1.0, "低逃逸，传播力温和"),
    ]
    for escape, r0_mult, contact_mult, label in scenarios:
        res = analyze_future_resurgence(
            new_variant_escape=escape,
            new_r0_multiplier=r0_mult,
            contact_rate_multiplier=contact_mult,
        )
        status = "可能反复 ✓" if res['can_cause_resurgence'] else "不会反复 ✗"
        print(f"  [{label}]  Reff={res['Reff_new_variant']:.2f}  {status}")

    return {
        'reference_scenario': ref,
        'reporting_fraction': rep,
        'parameter_scan': scan_df,
    }
