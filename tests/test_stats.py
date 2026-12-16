import math

import pytest

from docvault_evals.stats import (
    bootstrap_ci,
    cases_needed,
    cohen_kappa,
    fleiss_kappa,
    mcnemar,
    paired_bootstrap,
    sign_flip_test,
    wilson_interval,
)


def test_wilson_matches_reference_values():
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert wilson_interval(0, 20)[0] == 0.0 and wilson_interval(20, 20)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar_exact():
    # 10 discordant pairs split 9:1 -> p = 2 * P(X<=1 | n=10, 0.5) = 22/1024
    a = [True] * 9 + [False] * 1 + [True] * 20
    b = [False] * 9 + [True] * 1 + [True] * 20
    r = mcnemar(a, b)
    assert (r.a_only, r.b_only) == (9, 1)
    assert r.p_value == pytest.approx(22 / 1024)
    assert mcnemar([True, False], [True, False]).p_value == 1.0


def test_paired_bootstrap_detects_a_real_difference_and_not_noise():
    a = [0.0] * 30 + [1.0] * 30
    better = [1.0] * 60
    r = paired_bootstrap(a, better)
    assert r.diff == pytest.approx(0.5) and r.ci_low > 0 and r.significant
    same = paired_bootstrap(a, a)
    assert same.diff == 0 and not same.significant
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])


def test_sign_flip_and_bootstrap_ci():
    assert sign_flip_test([0.1] * 20, [0.9] * 20) < 0.01
    assert sign_flip_test([0.5] * 5, [0.5] * 5) == 1.0
    lo, hi = bootstrap_ci([1.0, 0.0] * 50)
    assert lo < 0.5 < hi
    assert all(math.isnan(x) for x in bootstrap_ci([]))


def test_kappas():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]) == pytest.approx(0.0)
    # Wikipedia's Fleiss example would need 14 raters; a hand-checked small one instead:
    assert fleiss_kappa([[1, 1], [0, 0], [1, 1], [0, 0]]) == pytest.approx(1.0)
    assert fleiss_kappa([[1, 0], [1, 0], [0, 1], [0, 1]]) < 0


def test_cases_needed_grows_as_effects_shrink():
    big, small = cases_needed(0.6, 0.15), cases_needed(0.6, 0.05)
    assert small > big > 30
    with pytest.raises(ValueError):
        cases_needed(0.6, 0.0)
