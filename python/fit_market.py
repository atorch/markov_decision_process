"""Fit the regime-switching (HMM) model of stock and bond returns to US data, and convert it to an annual model.

The lifecycle model in consumption_portfolio_hmm.py makes one decision a year, and the regime is constant within a year.
A year of data is one observation, and an HMM fit to a few decades of annual returns has few observations per regime,
so we fit the HMM to monthly returns (with about 12 times as many observations), and then convert the monthly HMM into
an annual one:

1. Fit a K-regime Gaussian HMM (hmm.fit_gaussian_hmm) to monthly log excess returns (over T-bills) on 10-year
   Treasuries and equities, February 1962 onward (see market_data.py).
2. Simulate a long monthly path from the fitted HMM, add up the monthly log returns of each block of 12 months
   (a year), and fit a K-regime HMM to the simulated annual returns. That's the annual HMM that's closest
   (in the sense of maximum likelihood) to the monthly one, although regimes in the monthly model can switch within a year.
3. The lifecycle model's bank account pays the average real T-bill rate over the same months, in every regime, without
   risk; equities and bonds pay that rate plus their excess returns. So both lifecycle markets (bank and equities,
   bonds and equities) share one HMM, with the same regimes.

As cross-checks: an HMM fit directly to the annual returns (only about 60 observations), HMMs with K = 1, 2 and 3 regimes
(compared by BIC and by their out-of-sample log likelihood, with the forward algorithm run over the whole sample, as in
finance_playground), separate fits before and after 2000 (the stock-bond correlation changed sign around then), and an
HMM fit to equities alone from July 1926, which includes the Great Depression (we don't have monthly bond returns that early).

Writes data/fitted_markets.json (read by load_fitted_market) and plots/market_hmm_history.png.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from consumption_portfolio_hmm import CALM_COLOR, IID_COLOR, TURBULENT_COLOR, Market
from consumption_savings import PLOT_STYLE, get_plot_path
from hmm import GaussianHMM, fit_gaussian_hmm, forward_backward, stationary_distribution
from market_data import BOND_EXCESS, DATA_DIR, EQUITY_EXCESS, REAL_BILL, annual_log_returns, load_monthly_returns

FITTED_MARKETS_PATH = os.path.join(DATA_DIR, "fitted_markets.json")

# Columns of the monthly returns that the HMMs are fit to. Equities go last: fit_gaussian_hmm orders the regimes by
# the volatility of the last asset, so regime 0 is calm and regime 1 is turbulent
STOCKS_AND_BONDS = [BOND_EXCESS, EQUITY_EXCESS]
STOCKS_ONLY = [EQUITY_EXCESS]
ASSET_NAMES = {BOND_EXCESS: "bonds", EQUITY_EXCESS: "equities"}
COLUMNS = {asset: column for column, asset in ASSET_NAMES.items()}
REGIME_NAMES = ("calm", "turbulent")
MONTHS_PER_YEAR = 12

# Out-of-sample comparison: fit to the months before TEST_START, score the months from TEST_START onward
TEST_START = "2000-01"

N_RANDOM_STARTS = 10
N_SIMULATED_YEARS = 50_000
MAX_EM_ITERATIONS = 1000

# The fitted markets that are saved, and used in the lifecycle model: name -> (columns, first month). Each sample runs
# through the last month in the data
STOCKS_AND_BONDS_SINCE_1962 = "stocks and bonds since 1962"
STOCKS_SINCE_1926 = "stocks since 1926"
FITTED_MARKETS = {
    STOCKS_AND_BONDS_SINCE_1962: (STOCKS_AND_BONDS, "1962-02"),  # The first month with a bond return
    STOCKS_SINCE_1926: (STOCKS_ONLY, "1926-07"),  # Includes the Great Depression, but no bonds
}

ROLLING_CORRELATION_MONTHS = 36


def sample(returns, columns, start=None, end=None):

    # The rows of the monthly returns between start and end (inclusive) where every column is available
    df = returns.loc[start:end, columns]
    assert df.notna().all(axis=None), f"Missing returns between {df.index[0]} and {df.index[-1]}"

    return df


def fit(log_returns, n_regimes, seed, n_random_starts=N_RANDOM_STARTS, initial_hmms=()):

    # Regimes are relabeled by the volatility of the last asset (equities); with 2 regimes, they're named calm and turbulent
    hmm = fit_gaussian_hmm(
        np.asarray(log_returns),
        n_regimes,
        np.random.default_rng(seed),
        n_random_starts=n_random_starts,
        max_iter=MAX_EM_ITERATIONS,
        initial_hmms=initial_hmms,
    )
    if n_regimes == len(REGIME_NAMES):
        hmm.regime_names = REGIME_NAMES

    return hmm


def majority_regime_hmm(annual_returns, labels, n_regimes):

    # An annual HMM in which each year's regime is the given label: the empirical transition matrix of the labels, and
    # the mean and covariance of the returns of the years with each label. A starting point for EM
    transitions = np.zeros((n_regimes, n_regimes))
    np.add.at(transitions, (labels[:-1], labels[1:]), 1)
    means = np.array([annual_returns[labels == k].mean(axis=0) for k in range(n_regimes)])
    covariances = np.array([np.cov(annual_returns[labels == k], rowvar=False, bias=True) for k in range(n_regimes)])

    return GaussianHMM(transitions / transitions.sum(axis=1, keepdims=True), means, covariances)


def monthly_to_annual(monthly_hmm, seed, n_years=N_SIMULATED_YEARS):

    # Simulate n_years of monthly returns from the monthly HMM (starting from its stationary distribution), add up each
    # block of 12 monthly log returns, and fit an HMM with the same number of regimes to the simulated annual returns.
    # EM starts from the annual HMM in which each simulated year's regime is the regime it spent the most months in
    # (we know the regimes in a simulation). That start is close to the maximum likelihood estimate (random starts
    # reach the same log likelihood, but take longer), so it's the only one, unless some regime is never the majority.
    # The log likelihood is flat in the direction of more or less persistent regimes, so the annual transition
    # probabilities move by about 0.01-0.02 with the simulation's seed (with 50,000 years)
    rng = np.random.default_rng(seed)
    n_regimes = monthly_hmm.n_regimes
    regimes, monthly = monthly_hmm.simulate(MONTHS_PER_YEAR * n_years, rng)
    annual = monthly.reshape(n_years, MONTHS_PER_YEAR, monthly_hmm.n_assets).sum(axis=1)

    months_in_regime = np.stack([(regimes.reshape(n_years, MONTHS_PER_YEAR) == k).sum(axis=1) for k in range(n_regimes)], axis=1)
    labels = months_in_regime.argmax(axis=1)  # Ties go to the lower (calmer) regime
    if np.all(np.bincount(labels, minlength=n_regimes) > monthly_hmm.n_assets):
        return fit(annual, n_regimes, seed + 1, n_random_starts=0, initial_hmms=[majority_regime_hmm(annual, labels, n_regimes)])

    return fit(annual, n_regimes, seed + 1, n_random_starts=3)


def n_parameters(n_regimes, n_assets):

    # Free parameters: transition probabilities, means, and covariances (the initial distribution is the stationary one)
    return n_regimes * (n_regimes - 1) + n_regimes * n_assets + n_regimes * n_assets * (n_assets + 1) // 2


def out_of_sample_log_likelihood(hmm, log_returns, test):

    # The average log predictive density log Pr(Y_t | Y_1, ..., Y_t-1) over the test months, with the forward algorithm
    # run from the start of the sample (so the belief at the start of the test period uses the data before it), and the
    # HMM's parameters fit to the training months only. test is a boolean mask over the rows of log_returns
    return forward_backward(hmm, np.asarray(log_returns))["predictive_log_density"][test].mean()


def compare_number_of_regimes(returns, seed, max_regimes=3):

    # Log likelihood, BIC and out-of-sample log likelihood (per month) of HMMs with 1, ..., max_regimes regimes
    df = sample(returns, STOCKS_AND_BONDS, FITTED_MARKETS[STOCKS_AND_BONDS_SINCE_1962][1])
    test = df.index >= pd.Period(TEST_START, freq="M")
    rows = []
    for n_regimes in range(1, max_regimes + 1):
        hmm = fit(df, n_regimes, seed)
        train_hmm = fit(df[~test], n_regimes, seed)
        log_likelihood = hmm.loglik_path[-1]
        k = n_parameters(n_regimes, len(STOCKS_AND_BONDS))
        rows.append(
            {
                "regimes": n_regimes,
                "parameters": k,
                "log likelihood": log_likelihood,
                "BIC": k * np.log(len(df)) - 2 * log_likelihood,
                f"log likelihood per month, {df.index[0]} to {df.index[-1]}": log_likelihood / len(df),
                f"out-of-sample log likelihood per month, {TEST_START} onward (fit before)": out_of_sample_log_likelihood(train_hmm, df, test),
                "regime shares (stationary)": np.round(stationary_distribution(hmm.transition_matrix), 3).tolist(),
            }
        )

    return pd.DataFrame(rows).set_index("regimes")


def regime_table(hmm, columns, periods_per_year=1):

    # One row per regime: mean (annualized) log excess return and volatility of each asset, their correlation, the
    # probability of staying in the regime, its expected duration and its long run share of the time
    stationary = stationary_distribution(hmm.transition_matrix)
    rows = []
    for k, name in enumerate(hmm.regime_names):
        stay = hmm.transition_matrix[k, k]
        row = {"regime": name, "Pr(same regime next period)": stay, "mean duration (years)": 1 / (1 - stay) / periods_per_year if stay < 1 else np.inf}
        row["long run share"] = stationary[k]
        vols = np.sqrt(np.diag(hmm.covariances[k]) * periods_per_year)
        for i, column in enumerate(columns):
            row[f"{ASSET_NAMES[column]}: mean excess log return"] = hmm.means[k, i] * periods_per_year
            row[f"{ASSET_NAMES[column]}: volatility"] = vols[i]
        if len(columns) == 2:
            row["correlation"] = hmm.covariances[k, 0, 1] / np.sqrt(hmm.covariances[k, 0, 0] * hmm.covariances[k, 1, 1])
        rows.append(row)

    return pd.DataFrame(rows).set_index("regime").T


def hmm_to_dict(hmm):

    return {
        "transition_matrix": hmm.transition_matrix.tolist(),
        "means": hmm.means.tolist(),
        "covariances": hmm.covariances.tolist(),
        "regime_names": list(hmm.regime_names),
    }


def hmm_from_dict(d):

    # The initial distribution is the stationary distribution (GaussianHMM's default)
    return GaussianHMM(d["transition_matrix"], d["means"], d["covariances"], regime_names=tuple(d["regime_names"]))


def fit_markets(returns, seed, n_years=N_SIMULATED_YEARS):

    # The monthly and annual HMMs of each market in FITTED_MARKETS, and the average real T-bill rate (annual, in logs)
    # over the same months
    fitted = {}
    for name, (columns, start) in FITTED_MARKETS.items():
        df = sample(returns, columns, start)
        monthly = fit(df, len(REGIME_NAMES), seed)
        annual = monthly_to_annual(monthly, seed, n_years)
        fitted[name] = {
            "first_month": str(df.index[0]),
            "last_month": str(df.index[-1]),
            "assets": [ASSET_NAMES[column] for column in columns],
            "real_bill_rate": MONTHS_PER_YEAR * returns.loc[df.index, REAL_BILL].mean(),
            "monthly": hmm_to_dict(monthly),
            "annual": hmm_to_dict(annual),
        }

    return fitted


def save_fitted_markets(fitted, path=FITTED_MARKETS_PATH):

    with open(path, "w") as f:
        json.dump(fitted, f, indent=2)
        f.write("\n")


def load_fitted_markets(path=FITTED_MARKETS_PATH):

    with open(path) as f:
        return json.load(f)


def load_fitted_market(name=STOCKS_AND_BONDS_SINCE_1962, safer_asset="bank", path=FITTED_MARKETS_PATH):

    # A lifecycle Market (see consumption_portfolio_hmm.py) from a fitted annual HMM of excess returns. The safer asset
    # is either a bank account that pays the average real T-bill rate in every regime, without risk, or bonds, whose
    # log return is that rate plus the bond excess return. Equities pay that rate plus the equity excess return.
    # Both markets have the same regimes: the bank market drops the bonds from the HMM (and its agent only learns
    # about the regime from equity returns)
    spec = load_fitted_markets(path)[name]
    hmm = hmm_from_dict(spec["annual"])
    rate = spec["real_bill_rate"]
    equities = spec["assets"].index("equities")

    if safer_asset == "bank":
        means = [[rate, rate + m[equities]] for m in hmm.means]
        covariances = [np.diag([0.0, c[equities, equities]]) for c in hmm.covariances]
        asset_names = ("bank", "equities")
    elif safer_asset == "bonds":
        assert spec["assets"] == ["bonds", "equities"], f"{name} has no bond returns"
        means = rate + hmm.means
        covariances = hmm.covariances
        asset_names = ("bonds", "equities")
    else:
        raise ValueError(f"Unknown safer asset: {safer_asset}")

    market_hmm = GaussianHMM(hmm.transition_matrix, means, covariances, regime_names=hmm.regime_names)

    return Market(f"{asset_names[0]} and equities, fitted to {name}", asset_names, market_hmm)


def save_history_plot(returns, monthly_hmm, outfile="market_hmm_history.png"):

    # Three panels over the sample: cumulative excess log returns, with the months that the smoothed probability says
    # are more likely turbulent than not shaded; the filtered (real time) and smoothed probability that the month is
    # turbulent; and the rolling correlation between monthly stock and bond excess returns, against each regime's correlation
    df = sample(returns, STOCKS_AND_BONDS, FITTED_MARKETS[STOCKS_AND_BONDS_SINCE_1962][1])
    fb = forward_backward(monthly_hmm, df.to_numpy())
    dates = df.index.to_timestamp()
    turbulent = REGIME_NAMES.index("turbulent")
    smoothed = fb["smoothed"][:, turbulent]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1]})

    # Shade runs of months that are more likely turbulent than not
    shaded = np.concatenate([[False], smoothed > 0.5, [False]]).astype(int)
    starts, ends = np.flatnonzero(np.diff(shaded) == 1), np.flatnonzero(np.diff(shaded) == -1)
    month = pd.Timedelta(days=31)
    for ax in axes:
        for start, end in zip(starts, ends):
            ax.axvspan(dates[start], dates[end - 1] + month, color=TURBULENT_COLOR, alpha=0.12, linewidth=0, zorder=0)

    ax = axes[0]
    ax.plot(dates, df[EQUITY_EXCESS].cumsum(), color=CALM_COLOR, label="equities")
    ax.plot(dates, df[BOND_EXCESS].cumsum(), color=IID_COLOR, label="10-year Treasuries")
    ax.axhline(0, color="#898781", linewidth=0.8)
    ax.set_ylabel("cumulative log return")
    ax.set_title("Cumulative excess log returns over T-bills (shaded: smoothed Pr(turbulent) > 0.5)", loc="left")
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.plot(dates, fb["filtered"][:, turbulent], color=TURBULENT_COLOR, linewidth=0.9, label="filtered (real time): uses returns up to that month")
    ax.plot(dates, smoothed, color="#0b0b0b", linewidth=1.2, label="smoothed: uses the whole sample")
    # Leave a band above 1 for the legend, so it doesn't hide the lines
    ax.set_ylim(-0.02, 1.25)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("Pr(turbulent)")
    ax.set_title("Probability that the month is turbulent (monthly 2-regime HMM)", loc="left")
    ax.legend(loc="upper left", ncol=2)

    ax = axes[2]
    rolling = df[EQUITY_EXCESS].rolling(ROLLING_CORRELATION_MONTHS).corr(df[BOND_EXCESS])
    ax.plot(dates, rolling, color=CALM_COLOR, label=f"rolling {ROLLING_CORRELATION_MONTHS}-month correlation")
    for k, (name, color) in enumerate(zip(REGIME_NAMES, [IID_COLOR, TURBULENT_COLOR])):
        c = monthly_hmm.covariances[k]
        correlation = c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])
        ax.axhline(correlation, color=color, linestyle="--", label=f"HMM, {name} regime: {correlation:.2f}")
    ax.axhline(0, color="#898781", linewidth=0.8)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("correlation")
    ax.set_title("Correlation between monthly stock and bond excess returns", loc="left")
    ax.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(get_plot_path(outfile))
    plt.close(fig)


def main(seed=0, n_years=N_SIMULATED_YEARS):

    plt.rcParams.update(PLOT_STYLE)
    pd.set_option("display.width", 200)
    returns = load_monthly_returns()

    print("Number of regimes (monthly HMMs of stock and bond excess returns):")
    print(compare_number_of_regimes(returns, seed).round(4).to_string())

    fitted = fit_markets(returns, seed, n_years)
    save_fitted_markets(fitted)
    for name, spec in fitted.items():
        columns = [COLUMNS[asset] for asset in spec["assets"]]
        print(f"\n{name} ({spec['first_month']} to {spec['last_month']}): monthly HMM, annualized")
        print(regime_table(hmm_from_dict(spec["monthly"]), columns, MONTHS_PER_YEAR).round(3).to_string())
        print(f"\n{name}: annual HMM (converted from the monthly HMM)")
        print(regime_table(hmm_from_dict(spec["annual"]), columns).round(3).to_string())
        print(f"Real T-bill rate (the bank account's interest rate, as a log return): {spec['real_bill_rate']:.4f}")

    # Cross-check: an HMM fit directly to calendar-year returns
    start = FITTED_MARKETS[STOCKS_AND_BONDS_SINCE_1962][1]
    annual = annual_log_returns(sample(returns, STOCKS_AND_BONDS, start))
    direct = fit(annual, len(REGIME_NAMES), seed, n_random_starts=20)
    print(f"\nCross-check: annual HMM fit directly to {len(annual)} calendar years ({annual.index[0]} to {annual.index[-1]})")
    print(regime_table(direct, STOCKS_AND_BONDS).round(3).to_string())

    # Do the regimes (and the stock-bond correlation) look the same before and after 2000?
    for first, last in [(start, "1999-12"), (TEST_START, None)]:
        df = sample(returns, STOCKS_AND_BONDS, first, last)
        print(f"\nMonthly HMM fit to {df.index[0]} to {df.index[-1]} only, annualized")
        print(regime_table(fit(df, len(REGIME_NAMES), seed), STOCKS_AND_BONDS, MONTHS_PER_YEAR).round(3).to_string())

    save_history_plot(returns, hmm_from_dict(fitted[STOCKS_AND_BONDS_SINCE_1962]["monthly"]))
    print(f"\nSaved {FITTED_MARKETS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-simulated-years", type=int, default=N_SIMULATED_YEARS)
    args = parser.parse_args()
    main(seed=args.seed, n_years=args.n_simulated_years)
