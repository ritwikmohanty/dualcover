# Coordination of Benefits — Rules & Worked Example

DuCO-Agent's money math is **deterministic Python** (`duco/cob/`). The LLM never computes amounts.
All values are `Decimal` rupees, rounded half-up to whole rupees after every step.

## 1. Which plan pays first

**NAIC COB Model Regulation (MDL-120), Rule 1: Non-Dependent/Dependent.** The plan that covers the person
as an employee/subscriber is **primary**. The plan that covers them as a dependent is **secondary**.

| Claim | Patient | Employee on | Dependent on | Primary | Secondary |
|---|---|---|---|---|---|
| Physical therapy ₹30,000 | Priya | Plan A (Insurer1) | Plan B (Insurer2) | **A** | B |
| ACL + meniscus surgery ₹4,50,000 | Aarav | Plan B (Insurer2) | Plan A (Insurer1) | **B** | A |

> India note: IRDAI's contribution clause lets a policyholder with several indemnity policies choose which
> insurer settles first. DuCO-Agent reports the NAIC order as the answer and shows the alternative only as
> an informational comparison.

## 2. Plans

| | Plan A — Insurer1 | Plan B — Insurer2 |
|---|---|---|
| Sum insured | ₹5,00,000 family floater | ₹3,00,000 family floater |
| Deductible / member / year | ₹10,000 | ₹15,000 |
| Plan share (coinsurance) | 80 % | 90 % |
| Out-of-pocket max / member | ₹60,000 | ₹50,000 |
| Outpatient physiotherapy sub-limit | ₹25,000 | ₹15,000 |
| Pre-authorization | CPT 29888, 29881; PT > 10 sessions | CPT 29888, 29881 |
| Year-to-date at start | Priya: ₹4,000 deductible met | nil |

## 3. Per-plan "normal benefit" (as if it were the only plan)

1. `allowed = min(billed, PT sub-limit − PT already allowed this year)` (annual sub-limit, outpatient PT only)
2. `deductible = min(deductible − max(met on this plan, credit from the other plan), allowed)`
3. `coinsurance = (allowed − deductible) × (1 − plan share)`
4. `cost share = min(deductible + coinsurance, OOP max − OOP met)`
5. `benefit = min(allowed − cost share, sum insured − floater used)`

**Primary** pays its normal benefit.
**Secondary** pays `min(normal benefit, balance after primary)`.

**Deductible credit:** the secondary plan counts the deductible the member has already met under the primary
plan this year toward its own deductible. Because a member's earlier payment is posted to both plans' accumulators,
the larger of the two is used, never their sum, so no rupee is credited twice across claims.

**Accumulators** (deductible met, OOP met, floater used) post after every payment. Claims are processed in
service-date order, so earlier claims affect later ones.

## 4. Worked example

### Priya — physical therapy ₹30,000 (12 sessions, 05-10-2026 → 20-11-2026)

| Step | Plan A (primary) | Plan B (secondary) |
|---|---|---|
| Allowed | ₹25,000 (sub-limit) | ₹15,000 (sub-limit) |
| Deductible | ₹10,000 − ₹4,000 met = **₹6,000** | ₹15,000 − ₹10,000 credit = **₹5,000** |
| Coinsurance | 20 % × ₹19,000 = ₹3,800 | 10 % × ₹10,000 = ₹1,000 |
| Normal benefit | ₹15,200 | ₹9,000 |
| **Pays** | **₹15,200** | min(₹9,000, ₹14,800) = **₹9,000** |

**Priya pays ₹5,800.** Check: 15,200 + 9,000 + 5,800 = 30,000.

### Aarav — ACL reconstruction + meniscectomy ₹4,50,000 (planned 18-12-2026)

| Step | Plan B (primary) | Plan A (secondary) |
|---|---|---|
| Deductible | **₹15,000** | ₹15,000 credited → **₹0** |
| Coinsurance | 10 % × ₹4,35,000 = ₹43,500 | 20 % × ₹4,50,000 = ₹90,000 |
| Cost share | ₹58,500 → OOP cap **₹50,000** | ₹90,000 → OOP cap **₹60,000** |
| Benefit before cap | ₹4,00,000 | ₹3,90,000 |
| Floater remaining | ₹3,00,000 − ₹9,000 (Priya's PT) = **₹2,91,000** | ₹5,00,000 − ₹15,200 = ₹4,84,800 |
| **Pays** | **₹2,91,000** | min(₹3,90,000, ₹1,59,000) = **₹1,59,000** |

**Aarav pays ₹0.** Check: 2,91,000 + 1,59,000 = 4,50,000.

### Family

| | Without coordination (primary only) | With DuCO-Agent COB |
|---|---|---|
| Priya | ₹14,800 | ₹5,800 |
| Aarav | ₹1,50,000 | ₹0 |
| **Total out of pocket** | **₹1,64,800** | **₹5,800** |

## 5. Guarantees (enforced by `tests/test_cob_properties.py`, Hypothesis, 300 random cases)

- Conservation: `primary + secondary + patient == billed`.
- No negative payments.
- Secondary never pays more than its normal benefit.
- No plan pays beyond its remaining floater sum insured.
