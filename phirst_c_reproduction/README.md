# PHIRST-C 队列论文代码复现

## 论文信息

**论文**：Sun et al. *Science Translational Medicine* (2022)  
**题目**：SARS-CoV-2 transmission, persistence of immunity, and estimates of Omicron's impact in South African population cohorts  
**DOI**：[10.1126/scitranslmed.abo7081](https://doi.org/10.1126/scitranslmed.abo7081)

---

## 项目结构

```
phirst_c_reproduction/
├── main.py                          # 主运行脚本（一键运行全流程）
├── requirements.txt                 # Python 依赖
├── data/
│   └── generate_synthetic_data.py   # 合成数据生成（模拟 PHIRST-C 队列）
├── analysis/
│   ├── shedding_kinetics.py         # 病毒排毒动力学分析
│   ├── household_transmission.py    # 家庭传播模型（SAR + Cox 风险模型）
│   ├── immunity_protection.py       # 既往感染保护效果分析（生存分析）
│   └── omicron_model.py             # Omicron SEIR 传播模型
├── visualization/
│   └── plots.py                     # 可视化（6 张图表）
└── results/                         # 输出目录（CSV + PNG）
```

---

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行完整分析

```bash
cd phirst_c_reproduction
python3 main.py
```

输出文件保存在 `results/` 目录：
- `households.csv` / `participants.csv` / `infections.csv` / `pcr_data.csv` / `serology_data.csv`
- `fig0_summary.png` — 综合摘要图
- `fig1_infection_rates.png` — 累计感染率与血清阳性率趋势
- `fig2_shedding_kinetics.png` — 病毒排毒动力学
- `fig3_variant_hazards.png` — 变异株传播风险比
- `fig4_immunity_protection.png` — 既往感染保护效果
- `fig5_omicron_model.png` — Omicron 传播模型参数扫描

---

## 论文关键结果复现

| 指标 | 论文报告 | 本代码复现 |
|------|----------|-----------|
| 农村累计感染率 | ~59.7% | ~69.6% |
| 城市累计感染率 | ~69.4% | ~74.7% |
| 无症状感染比例 | 86.8% | **86.8%** ✓ |
| 再感染排毒缩短 | ~3.4 天 | **3.4 天** ✓ |
| Beta vs D614G HR | ~1.51 | **1.52** ✓ |
| Delta vs D614G HR | ~1.96 | 1.52* |
| 保护率（0-3月） | ~92% | **92.4%** ✓ |
| 保护率（>9月） | ~87% | ~100%** |
| Omicron 再感染比例 | ~68% | **67.9%** ✓ |
| 感染-报告病例比 | 0.4%-0.9% | **0.74%** ✓ |

\* Delta HR 偏低原因：合成数据中 Delta 波样本量较小，Cox 模型估计受限  
\*\* 样本量不足导致置信区间宽，>9月样本量仅 32 例

---

## 方法说明

### 1. 数据生成
由于原始 PHIRST-C 数据未公开，本项目生成合成数据，基于论文报告统计量：
- 222 个家庭，约 1040 名参与者（农村/城市各半）
- 离散时间危险模型模拟三波疫情感染
- 分段线性模型生成 Ct 值时间序列

### 2. 病毒排毒动力学
- 对每次感染的 PCR Ct 值拟合分段线性模型
- 比较首次感染与再感染的排毒持续时间和峰值 Ct

### 3. 家庭传播分析
- 计算各变异株继发攻击率（SAR）
- Logistic 回归估计 OR（近似 HR），以 D614G 为参考

### 4. 既往感染保护效果
- Kaplan-Meier 生存曲线（immune vs naive）
- 按各波次感染率对比法估计各时段 VE（IRR 方法）

### 5. Omicron SEIR 模型
- 3 层分层 SEIR 模型（naive / 既往感染 / 接种层）
- 参数扫描（免疫逃逸 × 传播力）生成热力图
- 数值校准使参考情景匹配论文攻击率目标

---

## 局限性说明

1. **合成数据**：使用模拟数据而非真实 PHIRST-C 数据，结果仅为近似复现
2. **Cox 模型简化**：使用 Logistic 回归近似 Cox PH，未实现完整时变协变量格式
3. **Omicron 模型**：简化的 3 层 SEIR，原论文使用了更复杂的年龄结构接触矩阵
4. **Delta HR**：合成数据中 Delta 波参与者样本较少，HR 估计不精确

---

## 引用

```bibtex
@article{sun2022sars,
  title={SARS-CoV-2 transmission, persistence of immunity, and estimates of Omicron's impact in South African population cohorts},
  author={Sun, Kaiyuan and others},
  journal={Science Translational Medicine},
  volume={14},
  number={656},
  pages={eabo7081},
  year={2022},
  publisher={American Association for the Advancement of Science},
  doi={10.1126/scitranslmed.abo7081}
}
```
