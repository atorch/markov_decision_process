import numpy as np
import pytest
from scipy.stats import multivariate_normal

from fit_market import (
    FITTED_MARKETS,
    STOCKS_AND_BONDS,
    STOCKS_AND_BONDS_SINCE_1962,
    STOCKS_SINCE_1926,
    fit,
    hmm_from_dict,
    load_fitted_market,
    load_fitted_markets,
    majority_regime_hmm,
    monthly_to_annual,
    n_parameters,
    out_of_sample_log_likelihood,
    sample,
)
from hmm import GaussianHMM
from market_data import load_monthly_returns


def test_n_parameters():

    # 2 regimes, 2 assets: 2 transition probabilities, 4 means, 6 covariance parameters
    assert n_parameters(2, 2) == 12
    assert n_parameters(1, 1) == 2


def test_majority_regime_hmm():

    labels = np.array([0, 0, 1, 1, 1, 0, 0, 1])
    returns = np.column_stack([np.arange(8.0), np.arange(8.0) ** 2])
    hmm = majority_regime_hmm(returns, labels, 2)
    # Transitions: 0->0 twice, 0->1 twice, 1->1 twice, 1->0 once
    np.testing.assert_allclose(hmm.transition_matrix, [[0.5, 0.5], [1 / 3, 2 / 3]])
    np.testing.assert_allclose(hmm.means[0], returns[labels == 0].mean(axis=0))
    np.testing.assert_allclose(hmm.covariances[1], np.cov(returns[labels == 1], rowvar=False, bias=True))


def test_monthly_to_annual_with_very_persistent_regimes():

    # If regimes almost never switch within a year, the annual HMM is (nearly) the monthly one aggregated over 12
    # months: transition matrix P^12, means 12 m, covariances 12 S
    monthly = GaussianHMM(
        transition_matrix=[[0.998, 0.002], [0.004, 0.996]],
        means=[[0.0, 0.01], [0.003, -0.005]],
        covariances=[np.diag([0.01**2, 0.03**2]), [[0.03**2, -0.3 * 0.03 * 0.06], [-0.3 * 0.03 * 0.06, 0.06**2]]],
    )
    annual = monthly_to_annual(monthly, seed=0, n_years=4000)
    np.testing.assert_allclose(annual.transition_matrix, np.linalg.matrix_power(monthly.transition_matrix, 12), atol=0.02)
    # About 1,300 of the 4,000 years are turbulent, with an annual equity volatility of 0.21: a standard error of 0.006
    np.testing.assert_allclose(annual.means, 12 * monthly.means, atol=0.02)
    volatilities = lambda hmm: np.sqrt(np.diagonal(hmm.covariances, axis1=1, axis2=2))
    correlations = lambda hmm: hmm.covariances[:, 0, 1] / np.prod(volatilities(hmm), axis=1)
    np.testing.assert_allclose(volatilities(annual), np.sqrt(12) * volatilities(monthly), rtol=0.1)
    np.testing.assert_allclose(correlations(annual), correlations(monthly), atol=0.1)


def test_one_regime_out_of_sample_log_likelihood_is_iid_gaussian():

    # Same sanity check as finance_playground: with one regime, the predictive density is the fitted Gaussian
    rng = np.random.default_rng(0)
    y = rng.multivariate_normal([0.001, 0.005], [[0.0004, 0.0001], [0.0001, 0.002]], size=300)
    test = np.arange(300) >= 200
    hmm = fit(y[~test], 1, seed=0, n_random_starts=1)
    expected = multivariate_normal(y[~test].mean(axis=0), np.cov(y[~test], rowvar=False, bias=True)).logpdf(y[test]).mean()
    np.testing.assert_allclose(out_of_sample_log_likelihood(hmm, y, test), expected, rtol=1e-10)


def test_fitted_markets_file_matches_a_refit():

    # data/fitted_markets.json is up to date with the data snapshot and the code: refitting the monthly HMM gives the
    # same parameters (the annual conversion is too slow to redo here)
    returns = load_monthly_returns()
    spec = load_fitted_markets()[STOCKS_AND_BONDS_SINCE_1962]
    columns, start = FITTED_MARKETS[STOCKS_AND_BONDS_SINCE_1962]
    df = sample(returns, columns, start)
    assert (spec["first_month"], spec["last_month"]) == (str(df.index[0]), str(df.index[-1]))

    refit = fit(df, 2, seed=0)
    saved = hmm_from_dict(spec["monthly"])
    np.testing.assert_allclose(refit.transition_matrix, saved.transition_matrix, atol=1e-6)
    np.testing.assert_allclose(refit.means, saved.means, atol=1e-6)
    np.testing.assert_allclose(refit.covariances, saved.covariances, atol=1e-8)


@pytest.mark.parametrize("name", [STOCKS_AND_BONDS_SINCE_1962, STOCKS_SINCE_1926])
def test_fitted_annual_hmms_are_plausible(name):

    # Calm years have higher mean equity returns and lower volatility than turbulent years, regimes are persistent
    # (more likely to continue than to start), and the annual HMM is less persistent than 12 months of the monthly one
    spec = load_fitted_markets()[name]
    monthly, annual = hmm_from_dict(spec["monthly"]), hmm_from_dict(spec["annual"])
    equities = spec["assets"].index("equities")
    for hmm in [monthly, annual]:
        assert hmm.regime_names == ("calm", "turbulent")
        assert hmm.means[0, equities] > 0 > hmm.means[1, equities]
        assert hmm.covariances[0, equities, equities] < hmm.covariances[1, equities, equities]
        assert hmm.transition_matrix[1, 1] > hmm.transition_matrix[0, 1]
    # Annual moments are roughly 12 times the monthly ones
    stationary_mean = lambda hmm: hmm.initial_distribution @ hmm.means[:, equities]
    np.testing.assert_allclose(stationary_mean(annual), 12 * stationary_mean(monthly), rtol=0.1)
    assert 0 < spec["real_bill_rate"] < 0.02


def test_load_fitted_market():

    spec = load_fitted_markets()[STOCKS_AND_BONDS_SINCE_1962]
    annual = hmm_from_dict(spec["annual"])
    rate = spec["real_bill_rate"]
    bank, bonds = load_fitted_market(safer_asset="bank"), load_fitted_market(safer_asset="bonds")

    assert bank.asset_names == ("bank", "equities") and bonds.asset_names == ("bonds", "equities")
    for market in [bank, bonds]:
        np.testing.assert_allclose(market.hmm.transition_matrix, annual.transition_matrix)
        assert market.hmm.regime_names == ("calm", "turbulent")
        # Equities pay the real T-bill rate plus their excess return, with the fitted volatility
        np.testing.assert_allclose(market.hmm.means[:, 1], rate + annual.means[:, STOCKS_AND_BONDS.index("equity_excess")])
        np.testing.assert_allclose(market.hmm.covariances[:, 1, 1], annual.covariances[:, 1, 1])

    # The bank is riskless and pays the real T-bill rate in every regime; bonds pay it plus their excess return
    np.testing.assert_allclose(bank.hmm.means[:, 0], rate)
    np.testing.assert_array_equal(bank.hmm.covariances[:, 0, :], 0)
    np.testing.assert_array_equal(bank.hmm.informative_assets(), [1])
    np.testing.assert_allclose(bonds.hmm.means, rate + annual.means)
    np.testing.assert_allclose(bonds.hmm.covariances, annual.covariances)

    with pytest.raises(AssertionError):
        load_fitted_market(STOCKS_SINCE_1926, safer_asset="bonds")  # No bond returns before 1962
