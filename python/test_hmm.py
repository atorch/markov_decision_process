import itertools

import numpy as np
import pytest

from hmm import GaussianHMM, em_step, fit_gaussian_hmm, forward_backward, log_likelihood, stationary_distribution


def two_asset_hmm():

    # Bonds and equities, calm and turbulent regimes (the same shape as the lifecycle model's calibration)
    return GaussianHMM(
        transition_matrix=[[0.95, 0.05], [0.15, 0.85]],
        means=[[0.02, 0.08], [0.03, -0.02]],
        covariances=[
            [[0.05**2, 0.2 * 0.05 * 0.12], [0.2 * 0.05 * 0.12, 0.12**2]],
            [[0.07**2, -0.3 * 0.07 * 0.30], [-0.3 * 0.07 * 0.30, 0.30**2]],
        ],
    )


def test_stationary_distribution():

    P = np.array([[0.9, 0.1], [0.3, 0.7]])
    pi = stationary_distribution(P)
    np.testing.assert_allclose(pi @ P, pi)
    np.testing.assert_allclose(pi, [0.75, 0.25])


def test_forward_backward_matches_brute_force_enumeration():

    # On a short series, enumerate every regime path to get exact filtered and smoothed probabilities
    hmm = two_asset_hmm()
    _, y = hmm.simulate(5, np.random.default_rng(1))
    densities = np.exp(hmm.log_densities(y))

    joint = {}
    for path in itertools.product(range(hmm.n_regimes), repeat=len(y)):
        probability = hmm.initial_distribution[path[0]] * densities[0, path[0]]
        for k in range(1, len(y)):
            probability *= hmm.transition_matrix[path[k - 1], path[k]] * densities[k, path[k]]
        joint[path] = probability

    likelihood = sum(joint.values())
    smoothed = np.array([[sum(p for path, p in joint.items() if path[k] == i) for i in range(2)] for k in range(len(y))])
    smoothed /= likelihood

    fb = forward_backward(hmm, y)
    np.testing.assert_allclose(fb["smoothed"], smoothed, rtol=1e-10)
    np.testing.assert_allclose(fb["predictive_log_density"].sum(), np.log(likelihood), rtol=1e-10)

    # The last filtered belief is the last smoothed belief
    np.testing.assert_allclose(fb["filtered"][-1], smoothed[-1], rtol=1e-10)


def test_sequential_update_matches_forward_pass():

    # The agent's one-step-at-a-time belief update is the forward pass of the forward-backward algorithm
    hmm = two_asset_hmm()
    _, y = hmm.simulate(50, np.random.default_rng(2))
    fb = forward_backward(hmm, y)

    belief = fb["filtered"][0]
    for k in range(1, len(y)):
        belief, log_density = hmm.update(belief, y[k])
        np.testing.assert_allclose(belief, fb["filtered"][k], rtol=1e-10)
        np.testing.assert_allclose(log_density, fb["predictive_log_density"][k], rtol=1e-10)


def unreachable_regime_hmm():

    # Regime 1 can never happen: the chain starts in regime 0 and stays there. An observation of 1 is extremely
    # unlikely in regime 0 (100 standard deviations from the mean) but likely in regime 1, so the largest density
    # belongs to a regime with probability zero
    return GaussianHMM(np.eye(2), means=[[0.0], [1.0]], covariances=[[[0.01**2]], [[0.01**2]]], initial_distribution=[1.0, 0.0])


def regime_0_log_density(y):
    return -0.5 * (y / 0.01) ** 2 - np.log(0.01) - 0.5 * np.log(2 * np.pi)


def test_update_with_an_unreachable_regime():

    hmm = unreachable_regime_hmm()
    belief, log_density = hmm.update(np.array([1.0, 0.0]), np.array([1.0]))
    np.testing.assert_array_equal(belief, [1.0, 0.0])
    np.testing.assert_allclose(log_density, regime_0_log_density(1.0))


def test_forward_backward_with_an_unreachable_regime():

    hmm = unreachable_regime_hmm()
    y = np.array([[1.0], [0.02], [1.0]])
    fb = forward_backward(hmm, y)
    for key in ["filtered", "smoothed"]:
        np.testing.assert_array_equal(fb[key], np.tile([1.0, 0.0], (3, 1)), err_msg=key)
    np.testing.assert_allclose(fb["predictive_log_density"], regime_0_log_density(y[:, 0]))
    np.testing.assert_array_equal(fb["pairwise"], np.tile([[1.0, 0.0], [0.0, 0.0]], (2, 1, 1)))


def test_riskless_asset_is_ignored_by_the_filter():

    # A bank account with a fixed interest rate says nothing about the regime: the filter should give the same
    # beliefs as a model of equities alone
    equity_only = GaussianHMM([[0.9, 0.1], [0.2, 0.8]], means=[[0.08], [-0.02]], covariances=[[[0.12**2]], [[0.3**2]]])
    with_bank = GaussianHMM(
        [[0.9, 0.1], [0.2, 0.8]],
        means=[[0.01, 0.08], [0.01, -0.02]],
        covariances=[np.diag([0.0, 0.12**2]), np.diag([0.0, 0.3**2])],
    )
    _, y = with_bank.simulate(30, np.random.default_rng(3))
    assert np.all(y[:, 0] == 0.01)
    np.testing.assert_allclose(forward_backward(with_bank, y)["filtered"], forward_backward(equity_only, y[:, 1:])["filtered"])


def test_one_regime_hmm_is_iid_gaussian_mle():

    # Same sanity check as the R code: with a single regime there are no regime dynamics,
    # so EM recovers the i.i.d. Gaussian MLE (sample mean and covariance with an n, not n - 1, denominator)
    y = np.random.default_rng(4).multivariate_normal([0.02, 0.07], [[0.003, 0.001], [0.001, 0.03]], size=500)
    fit = fit_gaussian_hmm(y, n_regimes=1, rng=np.random.default_rng(5), n_random_starts=1)
    np.testing.assert_allclose(fit.means[0], y.mean(axis=0))
    np.testing.assert_allclose(fit.covariances[0], np.cov(y, rowvar=False, bias=True))


@pytest.mark.parametrize("seed", [6])
def test_em_recovers_simulated_parameters(seed):

    hmm = two_asset_hmm()
    _, y = hmm.simulate(20_000, np.random.default_rng(seed))
    fit = fit_gaussian_hmm(y, n_regimes=2, rng=np.random.default_rng(seed + 1), n_random_starts=3)

    # The log likelihood never decreases during EM, and the last entry is the log likelihood of the returned fit
    assert np.all(np.diff(fit.loglik_path) > -1e-6)
    np.testing.assert_allclose(fit.loglik_path[-1], log_likelihood(fit, y))

    np.testing.assert_allclose(fit.transition_matrix, hmm.transition_matrix, atol=0.02)
    np.testing.assert_allclose(fit.means, hmm.means, atol=0.01)
    np.testing.assert_allclose(np.sqrt(np.diagonal(fit.covariances, axis1=1, axis2=2)),
                               np.sqrt(np.diagonal(hmm.covariances, axis1=1, axis2=2)), atol=0.01)


def test_em_initial_distribution():

    # By default, EM ties the initial distribution to the stationary distribution of the updated transition matrix
    # (as in finance_playground#2); with initial="em" it's Baum-Welch's update, the smoothed probabilities of the first period
    hmm = two_asset_hmm()
    _, y = hmm.simulate(200, np.random.default_rng(8))
    updated, _ = em_step(hmm, y)
    np.testing.assert_allclose(updated.initial_distribution, stationary_distribution(updated.transition_matrix))
    updated_em, _ = em_step(hmm, y, initial="em")
    np.testing.assert_allclose(updated_em.initial_distribution, forward_backward(hmm, y)["smoothed"][0])
    np.testing.assert_allclose(updated_em.transition_matrix, updated.transition_matrix)


def test_fit_from_given_starting_points():

    # EM can start from given HMMs instead of (or as well as) random ones
    hmm = two_asset_hmm()
    _, y = hmm.simulate(2000, np.random.default_rng(9))
    fit = fit_gaussian_hmm(y, n_regimes=2, rng=np.random.default_rng(10), n_random_starts=0, initial_hmms=[hmm])
    np.testing.assert_allclose(fit.transition_matrix, hmm.transition_matrix, atol=0.05)
    np.testing.assert_allclose(fit.initial_distribution, stationary_distribution(fit.transition_matrix))
    with pytest.raises(AssertionError):
        fit_gaussian_hmm(y, n_regimes=2, rng=np.random.default_rng(10), n_random_starts=0)
