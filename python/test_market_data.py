import numpy as np
import pandas as pd
import pytest

from market_data import (
    BOND_EXCESS,
    BOND_MATURITY,
    EQUITY_EXCESS,
    REAL_BILL,
    annual_log_returns,
    end_of_month,
    load_monthly_returns,
    load_snapshot,
    par_bond_return,
    parse_ken_french_factors,
    save_snapshot,
)


def modified_duration(y, maturity):

    # Modified duration of a par bond with semiannual coupons (equal to the yield) and `maturity` years left
    n = 2 * maturity
    return (1 - (1 + y / 2) ** (-n)) / y


@pytest.mark.parametrize("y", [0.01, 0.05, 0.15])
def test_par_bond_return_with_unchanged_yield_is_the_coupon(y):

    # A bond with a coupon equal to its yield is priced at par, whatever its maturity, so if the yield doesn't change
    # the bond only earns a month of its coupon
    np.testing.assert_allclose(par_bond_return(y, y), y / 12, rtol=1e-12)


@pytest.mark.parametrize("y", [0.02, 0.06])
def test_par_bond_return_matches_duration(y):

    # For a small change in the yield, the price change is minus the modified duration times the change,
    # up to convexity (second order in the change)
    change = 1e-4
    price_change = par_bond_return(y, y + change) - y / 12
    np.testing.assert_allclose(price_change, -modified_duration(y, BOND_MATURITY - 1 / 12) * change, rtol=1e-3)
    assert par_bond_return(y, y + change) < y / 12 < par_bond_return(y, y - change)


def test_par_bond_return_at_zero_yield():

    # At a zero yield the bond is worth its principal plus its (zero) coupons, and the formula's 0 / 0 is handled
    assert par_bond_return(0.0, 0.0) == pytest.approx(0.0)
    assert np.isfinite(par_bond_return(0.01, 0.0))
    np.testing.assert_allclose(par_bond_return(0.01, 0.0), par_bond_return(0.01, 1e-9), atol=1e-6)


def test_parse_ken_french_factors_keeps_only_the_monthly_table():

    text = "\n".join(
        [
            "This file was created using the 202610 CRSP database.",
            "",
            ",Mkt-RF,SMB,HML,RF",
            "192607,   2.89,  -2.42,  -2.75,   0.22",
            "192608,   2.64,  -1.44,   4.13,   0.25",
            "",
            " Annual Factors: January-December ",
            ",Mkt-RF,SMB,HML,RF",
            "  1927,  29.47,  -2.04,  -3.79,   3.12",
        ]
    )
    df = parse_ken_french_factors(text)
    assert list(df.index.astype(str)) == ["1926-07", "1926-08"]
    np.testing.assert_allclose(df["market_return"], [0.0311, 0.0289])
    np.testing.assert_allclose(df["bill_return"], [0.0022, 0.0025])


def test_end_of_month_takes_the_last_trading_day():

    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-31", "2020-02-03", "2020-02-28"]), "DGS10": [1.0, 2.0, 3.0, 4.0]})
    result = end_of_month(df, "DGS10")
    assert list(result.index.astype(str)) == ["2020-01", "2020-02"]
    np.testing.assert_array_equal(result, [2.0, 4.0])


def test_annual_log_returns_only_keeps_full_years():

    months = pd.period_range("2000-07", "2002-03", freq="M")
    monthly = pd.DataFrame({"a": np.arange(len(months), dtype=float), "b": 1.0}, index=months)
    monthly.loc["2001-05", "b"] = np.nan  # A missing month in one column makes the whole year incomplete
    annual = annual_log_returns(monthly)
    assert annual.empty

    monthly.loc["2001-05", "b"] = 1.0
    annual = annual_log_returns(monthly)
    assert list(annual.index) == [2001]
    np.testing.assert_allclose(annual.loc[2001], [sum(range(6, 18)), 12.0])


@pytest.mark.parametrize("path", ["monthly_returns.csv", "new_directory/monthly_returns.csv"])
def test_save_and_load_snapshot(tmp_path, monkeypatch, path):

    # Saving works with a bare filename (in the current directory) or a directory that doesn't exist yet, and loading
    # gives back the same monthly data (6 significant digits are enough for returns in percent with 2 decimals)
    monkeypatch.chdir(tmp_path)
    months = pd.period_range("1962-01", periods=3, freq="M", name="month")
    df = pd.DataFrame(
        {"market_return": [-0.0363, 0.0201, -0.0048], "bill_return": [0.0024, 0.002, 0.002], "ten_year_yield": [np.nan, 0.04, 0.0386], "cpi": [30.0, 30.1, 30.1]},
        index=months,
    )
    save_snapshot(df, path)
    pd.testing.assert_frame_equal(load_snapshot(path), df, check_names=False)


def test_snapshot():

    # The committed snapshot: contiguous months from July 1926, with no missing equity or T-bill returns, and 10-year
    # yields (so bond returns) from 1962
    snapshot = load_snapshot()
    months = snapshot.index
    assert str(months[0]) == "1926-07"
    assert len(months) == (months[-1] - months[0]).n + 1  # No gaps
    assert snapshot[["market_return", "bill_return"]].notna().all(axis=None)
    assert str(snapshot["ten_year_yield"].first_valid_index()) == "1962-01"
    assert snapshot.loc["1962-01":, "ten_year_yield"].notna().all()
    assert snapshot["ten_year_yield"].dropna().between(0, 0.2).all()  # Decimals, not percent
    assert snapshot["bill_return"].between(-0.01, 0.02).all()

    returns = load_monthly_returns()
    assert returns[EQUITY_EXCESS].notna().all()
    assert str(returns[BOND_EXCESS].first_valid_index()) == "1962-02"
    assert returns.loc["1962-02":, BOND_EXCESS].notna().all()
    # Only the first month has no inflation (and so no real T-bill return): a missing CPI month is interpolated
    assert returns[REAL_BILL].isna().sum() == 1 and np.isnan(returns[REAL_BILL].iloc[0])

    # Annualized moments in a plausible range
    joint = returns.loc["1962-02":]
    assert 0.03 < 12 * joint[EQUITY_EXCESS].mean() < 0.09
    assert 0.12 < np.sqrt(12) * joint[EQUITY_EXCESS].std() < 0.2
    assert 0.0 < 12 * joint[BOND_EXCESS].mean() < 0.03
    assert 0.05 < np.sqrt(12) * joint[BOND_EXCESS].std() < 0.1
