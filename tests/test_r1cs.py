import pytest

from r1cs_ml.gates import (
    WitnessBuilder,
    range_check_signed,
    range_check_unsigned,
    relu,
)
from r1cs_ml.r1cs import ONE_VAR, P, ConstraintSystem, eval_lc, lc


def test_linear_constraint_and_witness_check():
    cs = ConstraintSystem()
    wb = WitnessBuilder(cs)
    x = wb.var(7, "x")
    y = wb.var(11, "y")
    cs.assert_equal(lc((x, 2), (y, 3)), lc((ONE_VAR, 48)), tag="lin")
    # 2*7 + 3*11 = 47, so requiring 48 must fail.
    ok, failing = cs.check(wb.values)
    assert not ok and failing == 0
    cs.constraints.clear()
    cs.tags.clear()
    cs.assert_equal(lc((x, 2), (y, 3)), lc((ONE_VAR, 47)), tag="lin")
    assert cs.check(wb.values) == (True, None)


@pytest.mark.parametrize("bits,value", [(4, 0), (4, 15), (8, 127), (8, 200)])
def test_unsigned_range_check(bits, value):
    cs = ConstraintSystem()
    wb = WitnessBuilder(cs)
    v = wb.var(value)
    range_check_unsigned(wb, v, value, bits)
    assert cs.check(wb.values) == (True, None)


@pytest.mark.parametrize("bits,value", [(4, 16), (8, -1)])
def test_unsigned_range_check_rejects_out_of_range(bits, value):
    cs = ConstraintSystem()
    wb = WitnessBuilder(cs)
    v = wb.var(0)
    with pytest.raises(OverflowError):
        range_check_unsigned(wb, v, value, bits)


@pytest.mark.parametrize("value", [-127, -1, 0, 1, 127])
def test_signed_range_and_relu(value):
    cs = ConstraintSystem()
    wb = WitnessBuilder(cs)
    v = wb.var(value)
    pos = range_check_signed(wb, v, value, 8)
    assert wb.values[pos] == (1 if value >= 0 else 0)
    q = relu(wb, v, value, pos, 8)
    assert wb.values[q] == max(value, 0)
    assert cs.check(wb.values) == (True, None)


def test_field_wraparound_is_honored():
    cs = ConstraintSystem()
    a = lc((0, P - 1))
    assert eval_lc(a, [1]) == P - 1
