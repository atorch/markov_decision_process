"""Monthly US stock, bond and T-bill returns, for fitting the regime-switching (HMM) model of returns to real data.

Sources (all free, and all downloaded by `uv run python market_data.py`, which rewrites the snapshot in data/):

* Equities and T-bills: Kenneth French's data library (Fama/French 3 factors, monthly), July 1926 onward.
  The market return is Mkt-RF + RF: the value-weighted return (with dividends) on all CRSP firms listed on the NYSE,
  AMEX or NASDAQ. RF is the 1-month T-bill return.
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
* 10-year Treasury yields: FRED series DGS10 (daily, 1962 onward), sampled on the last trading day of each month.
  Monthly bond returns are computed from these yields (see par_bond_return): we don't have a free source of monthly
  Treasury returns. FRED's monthly GS10 starts earlier (1953) but is an average over the month, which smooths returns
  and blurs their timing relative to the end-of-month equity returns; earlier monthly yields are interpolated from annual
  data or are for a different (longer) maturity, so the bond series starts in 1962.
* Consumer prices: FRED series CPIAUCNS (CPI-U, not seasonally adjusted), to convert the T-bill rate into a real rate.

The snapshot (data/monthly_returns.csv) is committed, so the fits and tests never need the network.
"""

import argparse
import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SNAPSHOT_PATH = os.path.join(DATA_DIR, "monthly_returns.csv")

KEN_FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

# Maturity (in years) of the constant maturity Treasury yield that bond returns are computed from
BOND_MATURITY = 10.0

# Column names of the derived monthly log returns (see load_monthly_returns)
EQUITY_EXCESS, BOND_EXCESS, REAL_BILL = "equity_excess", "bond_excess", "real_bill"


def _download(url):

    # Python's default User-Agent. (FRED drops connections from a bare "Mozilla/5.0", and can take ~10 seconds to respond)
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def parse_ken_french_factors(text):

    # The CSV has a few lines of notes, then the monthly table (YYYYMM, Mkt-RF, SMB, HML, RF in percent), then an
    # annual table. Keep the monthly rows only: their first field has exactly six digits
    rows = []
    for line in text.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 5 and len(fields[0]) == 6 and fields[0].isdigit():
            rows.append((fields[0], float(fields[1]), float(fields[4])))

    df = pd.DataFrame(rows, columns=["month", "market_excess", "bill_return"])
    df["month"] = pd.PeriodIndex(pd.to_datetime(df["month"], format="%Y%m"), freq="M")
    df = df.set_index("month")
    assert df.index.is_unique and df.index.is_monotonic_increasing

    # Percent to decimal. The market return is the excess return plus the T-bill return
    return pd.DataFrame({"market_return": (df["market_excess"] + df["bill_return"]) / 100, "bill_return": df["bill_return"] / 100})


def parse_fred(text, series):

    df = pd.read_csv(io.StringIO(text), na_values=["."])
    df.columns = ["date", series]
    df["date"] = pd.to_datetime(df["date"])

    return df.dropna()


def end_of_month(df, series):

    # The last available observation in each month (daily yields: the last trading day)
    return df.groupby(df["date"].dt.to_period("M"))[series].last()


def download_monthly_data():

    with zipfile.ZipFile(io.BytesIO(_download(KEN_FRENCH_URL))) as archive:
        (name,) = archive.namelist()
        ken_french = parse_ken_french_factors(archive.read(name).decode("latin-1"))

    ten_year = end_of_month(parse_fred(_download(FRED_URL.format(series="DGS10")).decode(), "DGS10"), "DGS10") / 100
    cpi = parse_fred(_download(FRED_URL.format(series="CPIAUCNS")).decode(), "CPIAUCNS")
    cpi = cpi.set_index(cpi["date"].dt.to_period("M"))["CPIAUCNS"]

    # One row per month of Ken French's data (the yield is missing before 1962). It's published a month or two after
    # the end of the month, so the months it covers are over, and have complete daily yields
    df = ken_french.join(ten_year.rename("ten_year_yield"), how="left").join(cpi.rename("cpi"), how="left")
    df.index.name = "month"

    return df


def save_snapshot(df, path=SNAPSHOT_PATH):

    directory = os.path.dirname(path)
    if directory:  # A bare filename goes in the current directory
        os.makedirs(directory, exist_ok=True)
    df.to_csv(path, float_format="%.6g")


def par_bond_return(previous_yield, current_yield, maturity=BOND_MATURITY, period=1 / 12):

    # The return over one period of a bond bought at par at the start of the period: a bond with `maturity` years
    # left and a coupon equal to the yield at the time (previous_yield). At the end of the period it has
    # maturity - period years left, and we price it at the new yield (current_yield). Coupons and yields are annual
    # rates with semiannual compounding, as for Treasuries. The bond earns its coupon (accrued interest) over the period.
    # This is the standard way of building bond returns from constant maturity yields; it ignores the difference
    # between the yield on a 10-year bond and on a slightly shorter one (the "roll down")
    previous_yield, current_yield = np.asarray(previous_yield, dtype=float), np.asarray(current_yield, dtype=float)
    n = 2 * (maturity - period)  # Remaining semiannual coupon periods (not necessarily an integer)
    discount = (1 + current_yield / 2) ** (-n)
    # Price of the remaining coupons (an annuity) plus the principal, per dollar of face value
    with np.errstate(divide="ignore", invalid="ignore"):
        annuity = np.where(current_yield != 0, (1 - discount) / current_yield, n / 2)
    price = previous_yield * annuity + discount

    return price + previous_yield * period - 1


def load_snapshot(path=SNAPSHOT_PATH):

    df = pd.read_csv(path)
    df.index = pd.PeriodIndex(df.pop("month"), freq="M")

    return df


def load_monthly_returns(path=SNAPSHOT_PATH):

    # Monthly log returns, from the snapshot:
    #   equity_excess: log(1 + market return) - log(1 + T-bill return)
    #   bond_excess: the same for the 10-year Treasury (missing before Feb 1962: it needs the previous month's yield)
    #   real_bill: log(1 + T-bill return) - log(CPI / last month's CPI)
    # Excess returns don't depend on inflation, and the regime-switching model is fit to them; the lifecycle model's
    # safer asset (a bank account) pays a constant real rate, the average of real_bill
    df = load_snapshot(path)
    bond_return = par_bond_return(df["ten_year_yield"].shift(1), df["ten_year_yield"])

    # A month of missing CPI between two months that we have (BLS didn't publish October 2025's CPI) is interpolated
    # in logs, so that the inflation of the two months is split evenly between them
    log_cpi = np.log(df["cpi"]).interpolate(limit_area="inside")

    log_bill = np.log1p(df["bill_return"])
    returns = pd.DataFrame(index=df.index)
    returns[EQUITY_EXCESS] = np.log1p(df["market_return"]) - log_bill
    returns[BOND_EXCESS] = np.log1p(bond_return) - log_bill
    returns[REAL_BILL] = log_bill - log_cpi.diff()

    return returns


def annual_log_returns(monthly):

    # Calendar-year log returns: the sum of the monthly log returns, for years in which every month is available
    # (in every column), so a year with missing months isn't mistaken for a full year
    counts = monthly.notna().all(axis=1).groupby(monthly.index.year).sum()
    full_years = counts.index[counts == 12]
    complete = monthly[monthly.notna().all(axis=1)]
    annual = complete.groupby(complete.index.year).sum()

    return annual.loc[full_years]


def main():

    df = download_monthly_data()
    save_snapshot(df)
    print(f"Saved {len(df)} months ({df.index[0]} to {df.index[-1]}) to {SNAPSHOT_PATH}")
    print(f"10-year yields from {df['ten_year_yield'].first_valid_index()}, CPI through {df['cpi'].last_valid_index()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the monthly return data and rewrite the snapshot in data/")
    parser.parse_args()
    main()
