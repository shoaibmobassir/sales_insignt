# Root Cause Analysis (RCA) Report

**Generated:** 2026-02-10T11:25:52.816078  
**Best Model:** Decision Tree

---

## Executive Summary

This report identifies the root causes of win rate decline and provides actionable recommendations.

### Key Findings


**Win Rate Trend:**
- Recent Periods (2023-Q4, 2024-Q1): 45.8%
- Earlier Periods (2023-Q1, 2023-Q2, 2023-Q3): 44.9%
- **Change:** +1.0 percentage points (+2.2%)
- **Trend:** 🟢 IMPROVING


## Top 10 Contributors to Win Rate Decline

| Rank | Feature | Worst Value | Win Rate | Impact Score | Deals Affected |
|------|---------|-------------|----------|--------------|----------------|
| 1 | sales_cycle_days | 113.0 | 23.8% | -0.0806 | 42 |
| 2 | sales_rep_id | rep_22 | 40.1% | -0.0172 | 212 |
| 3 | deal_stage | Qualified | 42.3% | -0.0031 | 956 |
| 4 | industry | EdTech | 44.2% | -0.0006 | 992 |
| 5 | lead_source | Partner | 44.0% | -0.0004 | 1240 |
| 6 | region | North America | 44.8% | -0.0004 | 1239 |

## Feature-Level Root Cause Analysis

### deal_amount

**Importance Score:** 0.2828

### sales_cycle_days

**Importance Score:** 0.2024

- **Worst Performing:** 113.0 (Win Rate: 23.8%, Deals: 42)
- **Best Performing:** 81.0 (Win Rate: 63.6%, Deals: 44)
- **Impact:** high_negative

**Recommendation:** Critical: 113.0 shows 23.8% win rate vs 63.6% for 81.0. Immediate action required.

### sales_rep_id

**Importance Score:** 0.1582

- **Worst Performing:** rep_22 (Win Rate: 40.1%, Deals: 212)
- **Best Performing:** rep_21 (Win Rate: 51.0%, Deals: 208)
- **Impact:** medium_negative

**Recommendation:** Significant: rep_22 underperforms by 10.9pp. Review and optimize.

### industry_region

**Importance Score:** 0.0921

### deal_stage

**Importance Score:** 0.0693

- **Worst Performing:** Qualified (Win Rate: 42.3%, Deals: 956)
- **Best Performing:** Closed (Win Rate: 46.7%, Deals: 997)
- **Impact:** low_negative

**Recommendation:** Monitor: Qualified shows lower performance. Investigate root causes.

### product_lead_source

**Importance Score:** 0.0600

### region

**Importance Score:** 0.0395

- **Worst Performing:** North America (Win Rate: 44.8%, Deals: 1239)
- **Best Performing:** India (Win Rate: 45.7%, Deals: 1286)
- **Impact:** low_negative

**Recommendation:** Monitor: North America shows lower performance. Investigate root causes.

### month

**Importance Score:** 0.0304

### lead_source

**Importance Score:** 0.0194

- **Worst Performing:** Partner (Win Rate: 44.0%, Deals: 1240)
- **Best Performing:** Inbound (Win Rate: 46.0%, Deals: 1262)
- **Impact:** low_negative

**Recommendation:** Monitor: Partner shows lower performance. Investigate root causes.

### industry

**Importance Score:** 0.0163

- **Worst Performing:** EdTech (Win Rate: 44.2%, Deals: 992)
- **Best Performing:** FinTech (Win Rate: 47.7%, Deals: 937)
- **Impact:** low_negative

**Recommendation:** Monitor: EdTech shows lower performance. Investigate root causes.

### sales_cycle_category

**Importance Score:** 0.0137

- **Worst Performing:** Medium (Win Rate: 43.2%, Deals: 1311)
- **Best Performing:** Fast (Win Rate: 49.1%, Deals: 1029)
- **Impact:** low_negative

**Recommendation:** Monitor: Medium shows lower performance. Investigate root causes.

### quarter

**Importance Score:** 0.0110

### product_type

**Importance Score:** 0.0048

- **Worst Performing:** Enterprise (Win Rate: 45.0%, Deals: 1630)
- **Best Performing:** Core (Win Rate: 45.5%, Deals: 1694)
- **Impact:** low_negative

**Recommendation:** Monitor: Enterprise shows lower performance. Investigate root causes.

### deal_size_category

**Importance Score:** 0.0000

- **Worst Performing:** Medium (Win Rate: 44.7%, Deals: 2047)
- **Best Performing:** Large (Win Rate: 46.9%, Deals: 1042)
- **Impact:** low_negative

**Recommendation:** Monitor: Medium shows lower performance. Investigate root causes.


## Segment-Level Analysis

### industry_region

**Worst Segment:** {'industry': 'EdTech', 'region': 'APAC', 'win_rate': 0.4107883817427386, 'deals': 241}
**Best Segment:** {'industry': 'FinTech', 'region': 'North America', 'win_rate': 0.49361702127659574, 'deals': 235}
**Recommendation:** Focus on improving EdTech + APAC segment (WR: 41.1%)

### product_type_lead_source

**Worst Segment:** {'product_type': 'Enterprise', 'lead_source': 'Partner', 'win_rate': 0.39518072289156625, 'deals': 415}
**Best Segment:** {'product_type': 'Pro', 'lead_source': 'Partner', 'win_rate': 0.5, 'deals': 416}
**Recommendation:** Focus on improving Enterprise + Partner segment (WR: 39.5%)


## Actionable Recommendations

### 1. 🟠 [HIGH] Feature Optimization

**Issue:** sales_cycle_days = 113.0

**Impact:** Win rate 23.8% (vs 63.6% best)

**Action:** Immediate review of sales_cycle_days = 113.0 deals. Analyze why this segment underperforms.

**Expected Improvement:** Improving this segment to average could increase overall win rate by ~8.06pp

---

### 2. 🟠 [HIGH] Segment Optimization

**Issue:** industry_region: EdTech + APAC

**Impact:** Win rate 41.1% with 241 deals

**Action:** Develop targeted strategy for industry_region segment. Review competitive positioning, pricing, and sales approach.

**Expected Improvement:** Improving this segment to 50% win rate would add ~12 more wins

---

### 3. 🟠 [HIGH] Segment Optimization

**Issue:** product_type_lead_source: Enterprise + Partner

**Impact:** Win rate 39.5% with 415 deals

**Action:** Develop targeted strategy for product_type_lead_source segment. Review competitive positioning, pricing, and sales approach.

**Expected Improvement:** Improving this segment to 50% win rate would add ~21 more wins

---

