from decimal import Decimal

from duco.models import Ledger, inr, rupees


def test_inr_indian_grouping():
    assert inr(450000) == "₹4,50,000"
    assert inr(30000) == "₹30,000"
    assert inr(164800) == "₹1,64,800"
    assert inr(999) == "₹999"
    assert inr(12345678) == "₹1,23,45,678"
    assert inr(0) == "₹0"


def test_rupees_half_up():
    assert rupees(Decimal("10.5")) == Decimal(11)
    assert rupees(Decimal("10.49")) == Decimal(10)


def test_ledger_copy_is_independent():
    led = Ledger()
    led.get("A", "priya").deductible_met = Decimal(4000)
    clone = led.copy_deep()
    clone.get("A", "priya").deductible_met = Decimal(9)
    assert led.get("A", "priya").deductible_met == Decimal(4000)
