"""How do the lifecycle model's conclusions change when its HMM of returns is fit to US data, rather than made up?

Solves the lifecycle consumption + portfolio model in consumption_portfolio_hmm.py with:

* the made-up HMM in consumption_portfolio_hmm.py
* the HMM fit to monthly US stock and bond returns since 1962, converted to an annual HMM (see fit_market.py)
* (bank market only) the HMM fit to monthly US stock returns alone since 1926, which includes the Great Depression

and, for each, an i.i.d. version with the same long run mean and covariance of returns. The fitted HMMs are read from
data/fitted_markets.json: run fit_market.py first to refit them.
"""

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from consumption_portfolio_hmm import (
    AGE_GRID,
    BELIEF_COLORS,
    CALM_COLOR,
    IID_COLOR,
    MAX_AGE,
    MIN_AGE,
    RETIREMENT_AGE,
    TURBULENT_COLOR,
    LifecycleModel,
    Market,
    bank_and_equity_market,
    belief_vector,
    bond_and_equity_market,
    iid_version,
    median_savings_ratio_by_age,
    risky_share_by_age,
    simulate_lifecycles,
)
from consumption_portfolio_unemployment import AGE_GROUPS, glide_path_start
from consumption_savings import PLOT_STYLE, get_plot_path, shade_retirement
from fit_market import STOCKS_AND_BONDS_SINCE_1962, STOCKS_SINCE_1926, load_fitted_market
from hmm import stationary_distribution

# Beliefs (Pr(turbulent)) for the glide path table, and for the lines in the equity share plot
PROBABILITY_TURBULENT = [0.1, 0.5, 0.9]
PLOT_PROBABILITY_TURBULENT = [0.02, 0.25, 0.5, 0.75, 0.98]


@dataclass
class Calibration:

    name: str
    market: Market
    color: str
    linestyle: str


def get_calibrations(safer_asset):

    made_up = bank_and_equity_market() if safer_asset == "bank" else bond_and_equity_market()
    calibrations = [
        Calibration("made up", made_up, IID_COLOR, "--"),
        Calibration("fitted since 1962", load_fitted_market(STOCKS_AND_BONDS_SINCE_1962, safer_asset), CALM_COLOR, "-"),
    ]
    if safer_asset == "bank":
        calibrations.append(Calibration("fitted since 1926, stocks only", load_fitted_market(STOCKS_SINCE_1926, safer_asset), TURBULENT_COLOR, "-"))

    return calibrations


def long_run_moments(market):

    # Long run mean and volatility of each asset's annual log return (the moments of the i.i.d. version)
    iid = iid_version(market).hmm
    return iid.means[0], np.sqrt(np.diag(iid.covariances[0]))


def summarize(safer_asset, results):

    rows = []
    for calibration, model, iid_model, df, iid_df in results:
        hmm = model.hmm
        P = hmm.transition_matrix
        means, vols = long_run_moments(calibration.market)
        savings_ratio = median_savings_ratio_by_age(df)
        shares = risky_share_by_age(model, savings_ratio, belief_vector(PROBABILITY_TURBULENT))
        not_dead, iid_not_dead = df[df["age"] < MAX_AGE], iid_df[iid_df["age"] < MAX_AGE]

        row = {"calibration": calibration.name}
        row["Pr(calm next year | calm)"] = P[0, 0]
        row["Pr(turbulent next year | turbulent)"] = P[1, 1]
        row["long run share of turbulent years"] = stationary_distribution(P)[1]
        row["equities: long run mean log return"] = means[1]
        row["equities: long run volatility"] = vols[1]
        row[f"{safer_asset}: mean log return"] = means[0]
        row[f"{safer_asset}: volatility"] = vols[0]
        row["equities: mean log return, calm / turbulent"] = f"{hmm.means[0, 1]:.3f} / {hmm.means[1, 1]:.3f}"
        for p, start in zip(PROBABILITY_TURBULENT, glide_path_start(shares)):
            row[f"glide path starts, Pr(turb) = {p}"] = start
        retirement_age_idx = RETIREMENT_AGE - MIN_AGE
        for p, share in zip(PROBABILITY_TURBULENT, shares[:, retirement_age_idx]):
            row[f"equity share at {RETIREMENT_AGE}, Pr(turb) = {p}"] = share
        iid_share = risky_share_by_age(iid_model, savings_ratio, np.ones((1, 1)))[0]
        row[f"equity share at {RETIREMENT_AGE}, i.i.d."] = iid_share[retirement_age_idx]
        for age in [40, 64]:
            row[f"median wealth / initial income, {age}"] = df.loc[df["age"] == age, "wealth"].median()
        for frame, label in [(not_dead, "HMM"), (iid_not_dead, "i.i.d.")]:
            groups = pd.cut(frame["age"], bins=AGE_GROUPS[0], labels=AGE_GROUPS[1])
            for group, share in frame["risky_share"].groupby(groups, observed=False).mean().items():
                if group in ("25-34", "45-54", "65-84"):
                    row[f"mean equity share, {group} ({label})"] = share
        row["Pr(turbulent) along lifecycles: mean"] = not_dead["belief_turbulent"].mean()
        row["Pr(turbulent) along lifecycles: std"] = not_dead["belief_turbulent"].std()
        rows.append(row)

    table = pd.DataFrame(rows).set_index("calibration").T
    print(f"\n{safer_asset} and equities")
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))

    return table


def save_risky_share_by_age_plot(all_results, outfile="portfolio_fitted_risky_share_by_age.png"):

    # Rows: markets. Columns: calibrations. Lines: beliefs, plus the i.i.d. version. Savings at the simulated median
    # for each age, under each calibration
    n_columns = max(len(results) for _, results in all_results)
    fig, axes = plt.subplots(len(all_results), n_columns, figsize=(6 * n_columns, 4.8 * len(all_results)), sharey=True, squeeze=False)
    ages = AGE_GRID[:-1]

    for row, (safer_asset, results) in zip(axes, all_results):
        for ax, (calibration, model, iid_model, df, _) in zip(row, results):
            savings_ratio = median_savings_ratio_by_age(df)
            shares = risky_share_by_age(model, savings_ratio, belief_vector(PLOT_PROBABILITY_TURBULENT))
            shade_retirement(ax)
            for p, color, share in zip(PLOT_PROBABILITY_TURBULENT, BELIEF_COLORS, shares):
                ax.plot(ages, share, color=color, label=f"Pr(turbulent) = {p:.2f}")
            iid_share = risky_share_by_age(iid_model, savings_ratio, np.ones((1, 1)))[0]
            ax.plot(ages, iid_share, color=IID_COLOR, linestyle="--", label="i.i.d. returns (same long run moments)")
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlabel("age")
            ax.set_title(f"{safer_asset.capitalize()} and equities, {calibration.name}", loc="left")
        for ax in row[len(results) :]:
            ax.axis("off")
            ax.text(0.5, 0.5, "No monthly bond returns before 1962", ha="center", va="center", transform=ax.transAxes, color="#52514e")
        row[0].set_ylabel("equity share")

    axes[0][0].legend(loc="lower left")
    fig.suptitle("Optimal share of savings in equities by age and belief (savings at the simulated median for each age)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(get_plot_path(outfile))
    plt.close(fig)


def save_lifecycle_plot(all_results, outfile="portfolio_fitted_lifecycle.png"):

    # Rows: markets. Columns: median wealth and mean equity share by age, and the distribution of beliefs (pooled over
    # agents and ages) along simulated lifecycles
    fig, axes = plt.subplots(len(all_results), 3, figsize=(17, 4.8 * len(all_results)), squeeze=False)
    belief_bins = np.linspace(0, 1, 21)

    for row, (safer_asset, results) in zip(axes, all_results):
        for calibration, _, _, df, iid_df in results:
            not_dead = df[df["age"] < MAX_AGE]
            by_age = not_dead.groupby("age")
            iid_by_age = iid_df[iid_df["age"] < MAX_AGE].groupby("age")
            style = {"color": calibration.color, "linestyle": calibration.linestyle}
            row[0].plot(by_age["wealth"].median(), label=calibration.name, **style)
            row[1].plot(by_age["risky_share"].mean(), label=f"{calibration.name} (HMM)", **style)
            row[1].plot(iid_by_age["risky_share"].mean(), color=calibration.color, linestyle=":", label=f"{calibration.name} (i.i.d.)")
            weights = np.full(len(not_dead), 1 / len(not_dead))
            row[2].hist(not_dead["belief_turbulent"], bins=belief_bins, weights=weights, histtype="step", linewidth=2, label=calibration.name, **style)

        name = f"{safer_asset.capitalize()} and equities"
        row[0].set_title(f"{name}: median wealth", loc="left")
        row[0].set_ylim(bottom=0)
        row[0].legend(loc="upper left")
        row[1].set_title(f"{name}: mean equity share", loc="left")
        row[1].set_ylim(-0.02, 1.02)
        row[1].legend(loc="lower left")
        for ax in row[:2]:
            shade_retirement(ax)
            ax.set_xlabel("age")
        row[2].set_title(f"{name}: beliefs along lifecycles", loc="left")
        row[2].set_xlabel("Pr(turbulent)")
        row[2].set_ylabel("share of agent-years")
        row[2].legend(loc="upper right")

    fig.suptitle("Simulated lifecycles: made-up vs fitted HMMs", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(get_plot_path(outfile))
    plt.close(fig)


def main(n_agents=2000, seed=0, markets=("bank", "bonds")):

    plt.rcParams.update(PLOT_STYLE)
    all_results = []

    for safer_asset in markets:
        results = []
        for calibration in get_calibrations(safer_asset):
            print(f"Solving: {calibration.market.name} ({calibration.name})", flush=True)
            model = LifecycleModel(calibration.market).solve(verbose=False)
            iid_model = LifecycleModel(iid_version(calibration.market)).solve(verbose=False)
            df = simulate_lifecycles(model, n_agents, seed)
            iid_df = simulate_lifecycles(iid_model, n_agents, seed)
            results.append((calibration, model, iid_model, df, iid_df))

        summarize(safer_asset, results)
        all_results.append((safer_asset, results))

    save_risky_share_by_age_plot(all_results)
    save_lifecycle_plot(all_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-agents", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--markets", nargs="+", default=["bank", "bonds"], choices=["bank", "bonds"])
    args = parser.parse_args()
    main(n_agents=args.n_agents, seed=args.seed, markets=args.markets)
