"""Seed data for the two mock insurers (design spec §8). Policy year 2026-04-01 → 2027-03-31."""

from decimal import Decimal

POLICY_YEAR = ("2026-04-01", "2027-03-31")

POLICIES: dict[str, dict] = {
    "insurer1": {
        "plan_id": "A",
        "insurer": "insurer1",
        "insurer_name": "Insurer1 Health (Plan A)",
        "policy_number": "I1-GRP-2026-58821",
        "sum_insured": Decimal(500000),
        "deductible": Decimal(10000),
        "plan_share": Decimal("0.80"),
        "oop_max": Decimal(60000),
        "pt_sublimit": Decimal(25000),
        "preauth_cpts": {"29888", "29881"},
        "pt_preauth_session_threshold": 10,
        "cob_deductible_credit": True,
    },
    "insurer2": {
        "plan_id": "B",
        "insurer": "insurer2",
        "insurer_name": "Insurer2 Assurance (Plan B)",
        "policy_number": "I2-CORP-2026-30417",
        "sum_insured": Decimal(300000),
        "deductible": Decimal(15000),
        "plan_share": Decimal("0.90"),
        "oop_max": Decimal(50000),
        "pt_sublimit": Decimal(15000),
        "preauth_cpts": {"29888", "29881"},
        "pt_preauth_session_threshold": None,
        "cob_deductible_credit": True,
    },
}

ENROLLMENTS: dict[str, dict[str, dict]] = {
    "insurer1": {
        "priya": {"relationship": "employee", "member_id": "I1-58821-01", "subscriber": "priya"},
        "aarav": {"relationship": "dependent", "member_id": "I1-58821-02", "subscriber": "priya"},
    },
    "insurer2": {
        "aarav": {"relationship": "employee", "member_id": "I2-30417-01", "subscriber": "aarav"},
        "priya": {"relationship": "dependent", "member_id": "I2-30417-02", "subscriber": "aarav"},
    },
}

ACCUMULATORS: dict[str, dict[str, dict]] = {
    "insurer1": {"priya": {"deductible_met": Decimal(4000), "oop_met": Decimal(4000)},
                 "aarav": {"deductible_met": Decimal(0), "oop_met": Decimal(0)}},
    "insurer2": {"aarav": {"deductible_met": Decimal(0), "oop_met": Decimal(0)},
                 "priya": {"deductible_met": Decimal(0), "oop_met": Decimal(0)}},
}

FLOATER_USED: dict[str, Decimal] = {"insurer1": Decimal(0), "insurer2": Decimal(0)}
