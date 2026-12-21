"""An injected shock is recovered; a no-shock panel is not flagged.

The panels here are SYNTHETIC (tariffstudy.synthetic), not market data.
"""

import pytest

from tariffstudy import eventstudy, synthetic


def test_injected_shock_is_recovered():
    out = eventstudy.run(synthetic.panel(shock=0.10, seed=1)).set_index("industry")
    hit = out.loc["I00"]
    # residual sd is 0.01, so a 2-day CAR has se of about 0.0142; a 10% shock
    # should be estimated within 3 se and be clearly significant.
    assert abs(hit.car - 0.10) < 3 * hit.se
    assert hit.t > 3
    assert hit.ci_low > 0
    others = out.drop("I00")
    assert (others.t.abs() < 3).all()


def test_no_shock_panel_is_not_flagged():
    out = eventstudy.run(synthetic.panel(shock=0.0, seed=2))
    assert (out.t.abs() < 3).all()


def test_false_positive_rate_close_to_five_percent():
    # Across 400 synthetic no-shock industries, about 5% should have |t| > 1.96.
    flagged = total = 0
    for seed in range(40):
        out = eventstudy.run(synthetic.panel(shock=0.0, seed=100 + seed))
        flagged += int((out.t.abs() > eventstudy.Z95).sum())
        total += len(out)
    rate = flagged / total
    assert total == 400
    assert 0.02 <= rate <= 0.09, rate


def test_negative_shock_has_negative_car():
    out = eventstudy.run(synthetic.panel(shock=-0.05, seed=3)).set_index("industry")
    assert out.loc["I00", "ci_high"] < 0


@pytest.mark.parametrize("seed", [4, 5])
def test_betas_recovered(seed):
    out = eventstudy.run(synthetic.panel(n_industries=3, seed=seed)).set_index("industry")
    assert out.loc["I00", "beta"] == pytest.approx(0.6, abs=0.15)
    assert out.loc["I02", "beta"] == pytest.approx(1.4, abs=0.15)
