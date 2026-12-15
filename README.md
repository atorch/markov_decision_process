# markov_decision_process

Examples of Markov Decision Processes (MDPs)

## Running the Python code

The Python code uses [uv](https://docs.astral.sh/uv/) to manage dependencies
(pinned in [python/uv.lock](python/uv.lock)). From the `python` directory:

```bash
uv run python cake_eating.py
uv run python consumption_savings.py
uv run python consumption_portfolio_hmm.py
uv run python consumption_portfolio_unemployment.py
uv run python fit_market.py
uv run python consumption_portfolio_fitted.py
uv run python windy_gridworld.py
```

The first `uv run` creates a virtual environment and installs the locked dependencies.
The scripts save their plots to [python/plots](python/plots). To run the tests:

```bash
uv run pytest
```

# Cake Eating Problem

The agent's state is their wealth (amount of cake), and their action is how much to consume in the current period.
Time is discrete and infinite (the problem goes on forever), and state transitions are deterministic (there is no randomness).

The state space and action space are each infinite (which tends to make a problem difficult)
but only one dimensional (which makes a problem simple: there is no curse of dimensionality).
Interestingly, the cake eating problem can be solved (exactly) by hand, with pen and paper, and
this means we can compare approximate numerical solutions to the true solution and see how our MDP solver performed.

Related PDFs:

* http://users.ox.ac.uk/~exet2581/recursive/dp_mat.pdf describes a similar problem (a cake eating problem with a _finite_ time horizon), and
* http://www2.econ.iastate.edu/tesfatsi/dpintro.cooper.pdf describes this exact problem (the infinite-horizon cake eating problem).

Solutions:

* [cake_eating.py](python/cake_eating.py)

![Value Function](python/plots/cake_eating_problem_value_function.png)

# Lifecycle Consumption and Savings

This is an extension of the cake eating problem in which the cake grows while the agent works.
The agent lives from age 25 to 85. Until they retire at 65, they earn an income that grows at random:
each year there's a 50% chance of a raise, uniformly distributed between 0% and 5%.
After they retire, their income is zero. Income at age 25 is 1, so all amounts are in units of starting salary.
Savings earn 1% interest, the agent can't borrow, and the discount factor is 0.95.

The agent's state is (wealth, income, age), and their action is the fraction of wealth + income to consume in the current period.
The reward is ln(consumption), exactly as in the cake eating problem. Compared to the cake eating problem:

* Time is finite (the problem ends when the agent dies at 85), so the value function and policy depend on age.
* State transitions are random (the agent doesn't know when they'll get a raise, or how big it will be).
* The state is three dimensional.
* Once the agent retires, this _is_ a cake eating problem (with a finite horizon, and interest on the cake).

Solutions:

* [consumption_savings.py](python/consumption_savings.py)

![Lifecycle](python/plots/consumption_savings_lifecycle.png)

The agent spends all of their income, and holds no wealth, until their late 40s. They're impatient relative to the
interest rate (β(1 + r) = 0.95 × 1.01 ≈ 0.96 < 1) and they expect their income to grow, so they'd like to borrow
against their future income, but they can't. Once they start saving for retirement, their consumption declines smoothly,
with no drop at retirement: without news about their income, the Euler equation for log utility says that consumption
shrinks by a factor of β(1 + r) ≈ 0.96 every year.

The model is solved in two ways:

* **Approximate policy iteration**: evaluate the current policy by Monte Carlo simulation and fit a linear
  approximate value function, then update the policy by acting greedily with respect to that value function
  (the transition model is known, so the agent can calculate expected continuation values).
  Starting from a terrible initial policy (consume 1% of wealth + income every year), this converges within a couple of iterations.
* **Backward induction** on a grid of wealth and income, starting from age 85. This makes no assumptions about the shape
  of the value function, so we can use it as a benchmark, like the exact solution to the cake eating problem.

![Policy Iteration](python/plots/consumption_savings_policy_iteration.png)

![Policy](python/plots/consumption_savings_policy.png)

The approximate value function has a constant and a coefficient on ln(total wealth) at every age, where total wealth
is wealth + income + human wealth (the expected present value of future income).
If the agent faced no income risk and could borrow against their future income, this functional form would be exact,
and the coefficients would have a closed form: it's a finite horizon cake eating problem in which the cake is total wealth.
The closed form is exact for retired agents, and very close for working agents from their mid 30s on (their raises are small).
For younger agents, the borrowing constraint matters, the value function isn't linear in ln(total wealth),
and the estimated coefficients move away from the closed form:

![Value Function Coefficients](python/plots/consumption_savings_value_fn_coefficients.png)

This is the weak point of the approximate solution. Along the simulated lifecycles, the two solutions agree closely,
but for young agents with more wealth than they would ever have in a simulation (see age 25 in the policy plot above),
approximate policy iteration's policy is noticeably different from the benchmark.

Things that turned out to matter for approximate policy iteration (without them, the agent consumed 99% of their
resources while working, and then saved most of their income in the year before retiring):

* **Features**: ln(wealth + income) leaves out future income. A 55 year old with no savings and ten more years of
  salary ahead of them is much richer than ln(wealth + income) suggests.
* **Exploring starts** (Sutton and Barto 5.3): when every episode starts from the same state and the policy is deterministic,
  there is almost no variation in wealth at any given age, so the slope of the value function with respect to wealth
  (exactly what the policy update needs) isn't identified. Each episode now starts at a random age, wealth and income.
* **Least squares instead of stochastic gradient descent**: gradient Monte Carlo (Sutton and Barto 9.3, one small step per visited state)
  barely moves the ln(wealth) coefficients, even after thousands of episodes, because the features are nearly collinear within an age.
  A least squares fit on a batch of episodes recovers the known coefficients.
* **E[V(next state)] instead of V(E[next state])**: the continuation value averages over the possible raises.

## Connections to Carroll's lecture notes on consumption

Christopher Carroll's [lecture notes on consumption](https://www.econ2.jhu.edu/people/ccarroll/public/lecturenotes/Consumption/)
cover this kind of model and many extensions. The most closely related notes:

* [Consumption Under Perfect Foresight and CRRA Utility](https://www.econ2.jhu.edu/people/ccarroll/public/LectureNotes/Consumption/PerfForesightCRRA):
  human wealth, total wealth, and consumption as a fraction of total wealth. This is where the feature ln(total wealth)
  and the closed form value function coefficients come from (log utility is CRRA utility with a coefficient of relative risk aversion of 1).
* [The Envelope Theorem and the Euler Equation](https://www.econ2.jhu.edu/people/ccarroll/public/LectureNotes/Consumption/Envelope):
  the Euler equation u'(c<sub>t</sub>) = Rβ u'(c<sub>t+1</sub>), which for log utility means c<sub>t+1</sub> = Rβ c<sub>t</sub>:
  the steady decline in consumption in the plot above.
* [The Fisher Two-Period Optimal Consumption Problem](https://www.econ2.jhu.edu/people/ccarroll/public/LectureNotes/Consumption/2PeriodLCModel):
  the two-period version of a lifecycle model.
* [Precautionary Saving and Precautionary Wealth](http://www.econ2.jhu.edu/people/ccarroll/papers/PalgravePrecautionary/)
  and [Risk Premia and Precautionary Premia](https://www.econ2.jhu.edu/people/ccarroll/public/LectureNotes/Consumption/RiskAndPSPremia):
  for a prudent consumer (log utility is prudent), income uncertainty increases saving. In this model the effect is tiny:
  precautionary saving lowers consumption by at most about 0.15% (around age 50) compared to an agent who is certain
  to get the average raise every year, because the raises are small (mean 1.25%, standard deviation 1.6% per year)
  and income never falls before retirement.
* [A Tractable Model of Buffer Stock Saving](https://www.econ2.jhu.edu/people/ccarroll/public/LectureNotes/Consumption/TractableBufferStock)
  and [Age Consumption/Income Profiles In Data and Theory](https://www.econ2.jhu.edu/people/ccarroll/public/LectureNotes/Consumption/BufferStockAgeProfiles):
  impatient consumers who face real downside risk, like unemployment, hold a buffer stock of wealth, and only start
  saving for retirement 10-15 years before they retire, so their consumption tracks their income for much of their working life.
  Consumption tracks income early in life in this model too, but without downside risk there's no reason to hold a buffer stock,
  so the agent holds no wealth at all. Adding a probability of unemployment is a natural next step for this model.
* [Solution Methods for Microeconomic Dynamic Stochastic Optimization Problems](https://llorracc.github.io/SolvingMicroDSOPs):
  numerical methods for lifecycle models like this one. The backward induction benchmark uses its trick of interpolating
  an "inverted" value function, which is close to linear, instead of the value function itself.

# Lifecycle Consumption, Savings and Portfolio Choice with Regime-Switching Returns

This extends the lifecycle model above: same lifespan, retirement age, income process, discount factor and borrowing
constraint, but each year the agent also splits their savings between a safer asset and equities. Equities pay
more on average, but returns depend on a hidden **regime** that follows a Markov chain. This is the Gaussian
regime-switching hidden Markov model (HMM) from [finance_playground#1](https://github.com/atorch/finance_playground/pull/1),
extended to a vector of returns (sec. 6.3 of [van Handel's HMM notes](https://www.princeton.edu/~rvan/orf557/hmm080728.pdf)):

* The regime X<sub>t</sub> ∈ {calm, turbulent} is a Markov chain. A calm year is followed by another calm year with probability 0.9,
  and a turbulent year is followed by another turbulent year with probability 0.75 (about 29% of years are turbulent in the long run).
* Given the regime, the vector of annual log returns (safer asset, equities) is normally distributed, with a mean vector and covariance matrix that depend on the regime.

| | calm | turbulent |
|---|---|---|
| equities: mean log return, volatility | 9%, 13% | -2%, 28% |
| bonds: mean log return, volatility | 2%, 6% | 3%, 8% |
| correlation between bond and equity returns | 0.2 | -0.4 (flight to quality) |

There are two versions of the safer asset: a **bank** account that pays 1% in every regime (as in the model above), or
**bonds**, which are risky but much less risky than equities, and hedge equities in turbulent years.

The agent never sees the regime. They know the HMM's parameters, observe realized returns, and update their **belief**
(a probability vector over regimes) with Bayes' rule, which is exactly the forward algorithm of the HMM.
A partially observed MDP like this one becomes an ordinary MDP if the belief is part of the state, so the state is
(wealth, income, age, belief) and the action is (consumption, share of savings in equities). No shorting, no leverage.

The reward is CRRA utility with a coefficient of relative risk aversion of 5. With log utility (the model above),
the agent would hold 100% equities in calm times at every age, and their portfolio choice would be myopic
(Samuelson 1969, Merton 1969: a log utility investor ignores what this year's returns say about future returns).

Solutions:

* [consumption_portfolio_hmm.py](python/consumption_portfolio_hmm.py): the lifecycle model, solved by backward induction
* [hmm.py](python/hmm.py): a Gaussian HMM with vector-valued returns (filtering, forward-backward, Baum-Welch EM), a Python port of the R code in finance_playground
* Tests: [test_consumption_portfolio_hmm.py](python/test_consumption_portfolio_hmm.py), [test_hmm.py](python/test_hmm.py)

## How do beliefs about risk change the lifecycle portfolio?

![Equity share by age](python/plots/portfolio_hmm_risky_share_by_age.png)

Each line is the optimal equity share at every age for an agent with a fixed belief about the current regime (holding
savings at the simulated median for each age). The dashed line is an agent who believes returns are i.i.d., with
the same long run mean and covariance as the HMM.

* **Young workers hold 100% equities, whatever they believe.** Their future income is a large, bond-like asset,
  so equities are only a small share of their total (financial + human) wealth. They'd like to hold more than
  100% of their savings in equities, but they can't borrow.
* **The glide path from equities to the safer asset starts when human wealth runs out, and it starts much earlier when the agent thinks the market is turbulent.**
  With a bank account, an agent who's sure that the market is calm stays 100% in equities until 57; an agent who's
  sure it's turbulent starts moving to the bank at 42. So yes: in periods of higher (perceived) risk, older workers
  move to bonds sooner and further. The belief matters more for older agents, because the borrowing constraint pins young
  agents at 100% equities.
* **Retirees' portfolios depend on their belief, not their wealth.** With CRRA utility and no income, the portfolio
  doesn't depend on wealth, so in retirement the lines are flat in age, apart from the next point. A retiree who thinks
  the market is calm holds 55% equities; one who thinks it's turbulent holds 9% (bank) or 17% (bonds).
* **Hedging demand.** The retirees' lines slope up slightly with age. A bad year for equities is also news that the
  regime is probably turbulent, so equities lose value exactly when future investment opportunities get worse. An agent
  with risk aversion above 1 dislikes that, and holds less equity than the one-year-ahead (myopic) optimum:
  about 4 percentage points less at 65. The hedging motive shrinks as the horizon shrinks, and at 84 (one year
  before the agent dies) the portfolio is myopic. With log utility the hedging demand is exactly zero (there's a test for that).
* **Bonds vs a bank account.** With bonds, the turbulent-regime glide path is less extreme (17% rather than 9% equities
  in retirement), because bonds pay more than the bank and hedge equities in turbulent years.

![Lifecycle](python/plots/portfolio_hmm_lifecycle.png)

Along simulated lifecycles, beliefs are usually calm-ish (the median Pr(turbulent) is about 0.15), so the median agent
under the HMM holds slightly more equities in retirement than the i.i.d. agent. Wealth and consumption are nearly the same
under the two models: regime switching changes the _portfolio_ much more than it changes _how much_ the agent saves.

![Sample path](python/plots/portfolio_hmm_sample_path_bank.png)

One simulated agent (bank and equities). The belief jumps after bad equity years, and the agent's equity share
responds once human wealth no longer pins it at 100%. The belief is a noisy signal of the regime: it spikes in some
calm years (a bad year can happen in a calm regime too), and it hovers around 0.5 for part of a long turbulent spell.

## Solution method

Backward induction on a grid, with the belief as a state variable. Three tricks keep it fast (about 20 seconds with
the bank and 2 minutes with bonds):

* **Homotheticity.** With CRRA utility, and income that only ever gets multiplied by (1 + raise), scaling wealth and income
  by the same factor scales all future consumption by that factor. So V(wealth, income, age, belief) =
  income<sup>1-γ</sup> v(wealth / income, age, belief), and the working-age state is two dimensional: (wealth / income, belief).
  Retirees have no income, so their value is wealth<sup>1-γ</sup> u(age, belief), and their consumption rate and portfolio only depend on their belief.
* **Post-decision states** (Sutton and Barto's _afterstates_, sec. 6.8). The best portfolio only depends on how much
  the agent saves, so we first solve for the best portfolio and the expected continuation value on a grid of
  (savings / income, belief), and then choose consumption with a one dimensional search.
* **Interpolating the inverted value function**, ((1 - γ) v)<sup>1/(1-γ)</sup>, which is close to linear in wealth, as in the benchmark above.

Expectations are over next year's regime (given the current belief), returns given the regime (Gauss-Hermite quadrature),
and raises. Next year's belief is the filter applied to the quadrature returns, so the agent anticipates how they'll learn.

Checks (`uv run pytest`):

* With log utility and only a bank account, the solution matches the backward induction benchmark in
  [consumption_savings.py](python/consumption_savings.py) (consumption within about 1% everywhere), even though it's solved on a different state space.
* With log utility, retirees' portfolios are myopic (they maximize E[ln(portfolio return)] over next year), and they consume 1 / (1 + β + β<sup>2</sup> + ...) of their wealth.
* One year before death, retirees' portfolios are myopic for any risk aversion.
* Unemployment risk: employment transition matrices are valid, and the regime-independent version has the same long run unemployment
  rate; the joint stationary distribution of (regime, employment) matches a long simulation; the filter with employment is Bayes' rule on
  the joint likelihood, and a job loss raises Pr(turbulent); unemployment risk lowers values (unemployed < employed < no risk) and
  makes employed workers save more; and simulated transitions, incomes and wages match the model.
* The HMM's forward-backward algorithm matches brute force enumeration of every regime path, a riskless asset doesn't
  change the filter, EM recovers the parameters of simulated data, and a 1-regime HMM is the i.i.d. Gaussian MLE (the same sanity check as in finance_playground).

## Unemployment risk, and job losses that cluster in turbulent markets

So far, young workers hold 100% equities because their future income is a big, safe, bond-like asset.
What if it isn't safe? [consumption_portfolio_unemployment.py](python/consumption_portfolio_unemployment.py) adds unemployment risk
(it solves 10 models and takes about 40 minutes; `--markets bank` takes about 3):

* **Employment is a Markov chain.** Every year an employed worker loses their job with a separation probability, and an
  unemployed worker finds one with a job finding probability. Both can depend on the hidden regime of the year in which
  the transition happens, the same regime that drives that year's returns. So job losses can cluster in turbulent markets.
* **Which wage when the worker finds a new job?** The worker's wage is frozen while they're unemployed (no raises), they
  receive 40% of it in benefits, and when they find a job they get it back minus a 10% "scar" (25% in the severe
  scenario), as in the displaced worker literature (Jacobson, LaLonde and Sullivan 1993; Davis and von Wachter 2011).
  Every change in income is a multiplication, so homotheticity survives, and the working-age state is just (wealth / wage,
  employment status, belief). Going back to the initial career wage would break that (the wage level would be a state variable).
* **A job loss is news.** The agent observes their own employment status, and when job losses are more likely in
  turbulent years, losing a job is evidence that the market is turbulent. The filter uses it: Bayes' rule on the joint
  likelihood of returns and the employment transition. In the severe scenario, a job loss multiplies the odds that the
  current year is turbulent by 0.12 / 0.02 = 6.

Five scenarios, for each market:

| scenario | unemployment rate, calm years | unemployment rate, turbulent years | scar |
|---|---|---|---|
| no unemployment risk | 0 | 0 | |
| moderate, higher when turbulent | 4.9% | 8.5% | 10% |
| moderate, independent of regime | 6.0% | 5.9% | 10% |
| severe, higher when turbulent | 3.9% | 19.6% | 25% |
| severe, independent of regime | 8.3% | 8.1% | 25% |

(simulated unemployment rates of workers). The "independent of regime" versions use the same transition probabilities
in every regime, calibrated so that the long run unemployment rate and the frequency of job losses are exactly the same
as in the "higher when turbulent" version (6.1% and 8.7%). Comparing the two isolates the effect of _when_ job losses happen.

![Equity share by age with unemployment risk](python/plots/portfolio_unemployment_risky_share_by_age.png)

The optimal equity share of an employed worker, with savings held at the same level (the no-unemployment-risk median
for each age) in every scenario, so the lines only differ because the policy differs.

![Lifecycles with unemployment risk](python/plots/portfolio_unemployment_lifecycle.png)

| | no risk | moderate, independent | moderate, higher when turbulent | severe, independent | severe, higher when turbulent |
|---|---|---|---|---|---|
| **Bank and equities** | | | | | |
| glide path starts, Pr(turbulent) = 0.1 | 56 | 56 | 56 | 55 | 53 |
| glide path starts, Pr(turbulent) = 0.5 | 51 | 50 | 49 | 48 | 45 |
| glide path starts, Pr(turbulent) = 0.9 | 45 | 44 | 43 | 42 | 39 |
| median wealth at 40 (initial incomes) | 1.3 | 3.0 | 3.0 | 5.1 | 5.6 |
| mean equity share, ages 25-34 | 1.00 | 0.99 | 0.99 | 0.99 | 0.97 |
| mean equity share, ages 45-54 | 0.94 | 0.87 | 0.86 | 0.73 | 0.63 |
| mean Pr(turbulent): employed / unemployed workers | 0.29 / - | 0.28 / 0.29 | 0.28 / 0.42 | 0.28 / 0.29 | 0.25 / 0.68 |
| mean equity share: employed / unemployed workers | 0.87 / - | 0.84 / 0.80 | 0.84 / 0.72 | 0.78 / 0.74 | 0.74 / 0.48 |
| **Bonds and equities** | | | | | |
| glide path starts, Pr(turbulent) = 0.1 | 55 | 55 | 54 | 54 | 51 |
| glide path starts, Pr(turbulent) = 0.5 | 48 | 47 | 46 | 45 | 40 |
| glide path starts, Pr(turbulent) = 0.9 | 39 | never 100% | never 100% | 36 | never 100% |
| mean equity share, ages 25-34 | 1.00 | 0.95 | 0.94 | 0.94 | 0.89 |
| mean equity share, ages 45-54 | 0.88 | 0.80 | 0.78 | 0.66 | 0.58 |
| mean equity share: employed / unemployed workers | 0.85 / - | 0.79 / 0.75 | 0.79 / 0.65 | 0.73 / 0.70 | 0.69 / 0.39 |

The glide path starts at the age after the last working age with 100% equities (for an employed worker, with savings at the
no-risk median). Retirees are the same in every scenario: once retired, employment risk is gone, and their portfolio only depends on their belief.

* **The biggest effect is on saving, not on the portfolio.** Unemployment risk is what drives precautionary saving
  (as in Carroll's buffer stock model): with the bank, median wealth at 40 is 2.4 times higher with moderate risk and 4 to 4.5
  times higher with severe risk (2.7 and 4.6 to 5 times with bonds). By retirement, wealth is about the same; workers just save earlier.
* **Young workers still hold (nearly) 100% equities.** Even severe unemployment risk only takes a modest bite out of
  lifetime income, so human wealth is still mostly bond-like, and the borrowing constraint still binds. The exception is
  the bonds market when the worker is nearly sure that the market is turbulent: their small savings are mostly a
  precautionary buffer that they may need next year, so they invest it like a short horizon investor, and in turbulent
  years bonds pay more than equities and hedge them. (The stakes are tiny, and the share is sensitive to the exact
  level of savings, which is why those lines are jagged. They don't change with a finer belief grid or finer wealth and savings grids.)
* **The glide path starts earlier, and more so when job losses cluster in turbulent markets.** Holding the amount of unemployment
  risk fixed, making it higher in turbulent years moves the start of the glide path 1 year earlier with moderate risk, and
  3 years (bank) to 5 years (bonds) earlier with severe risk. Human wealth is then lower exactly when equities do badly, so
  it's more equity-like, and the worker holds fewer equities to compensate. Along simulated lifecycles, the mean equity share at
  45-54 falls from 0.94 to 0.86 (moderate) or 0.63 (severe); about 1.5 (moderate) and 10 (severe) percentage points of that is
  due to the timing of job losses, and the rest to the amount of risk (including the extra savings it causes).
* **Beliefs matter more, not less.** The gap between the glide paths of an agent who thinks the market is calm and one who
  thinks it's turbulent widens: with the bank, from 11 years (56 vs 45) without unemployment risk to 14 years (53 vs 39)
  with severe risk that's higher when turbulent. A turbulent market now means both bad expected returns and a higher chance
  of losing your job next year.
* **Unemployed workers are pessimists, and hold fewer equities.** When unemployment is higher in turbulent years, a job
  loss is news that the market is probably turbulent: the unemployed believe Pr(turbulent) = 0.42 (moderate) or 0.68
  (severe) on average, against 0.25 to 0.28 for the employed, and they hold far fewer equities (0.48 vs 0.74 in the
  severe scenario with the bank). When unemployment risk is independent of the regime, the unemployed hold only slightly fewer equities than the employed.

## Fitting the HMM to US stock and bond returns

So far the HMM's parameters were made up. [fit_market.py](python/fit_market.py) fits them to US data:

```bash
uv run python market_data.py                   # optional: re-download the data (the snapshot is committed)
uv run python fit_market.py                    # about 3 minutes; writes data/fitted_markets.json
uv run python consumption_portfolio_fitted.py  # about 9 minutes (`--markets bank`: about 3)
```

**Data** ([market_data.py](python/market_data.py), snapshot in [python/data/monthly_returns.csv](python/data/monthly_returns.csv)):

| | source | months |
|---|---|---|
| equities (CRSP value-weighted, with dividends) and 1-month T-bills | [Ken French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | July 1926 onward |
| 10-year Treasury yield, last trading day of the month | [FRED](https://fred.stlouisfed.org/series/DGS10) DGS10 | 1962 onward |
| CPI | [FRED](https://fred.stlouisfed.org/series/CPIAUCNS) CPIAUCNS | 1913 onward |

There's no free source of monthly Treasury returns, so bond returns are computed from yields: buy a 10-year par bond, and reprice it
at next month's yield. Earlier monthly yields are either interpolated from annual data or for a different maturity (and FRED's monthly GS10
from 1953 is an average over the month, which blurs its timing relative to equity returns), so **the joint stock and bond sample starts in 1962**.

**Method.**

1. Fit a 2-regime HMM to **monthly** log excess returns over T-bills (bonds, equities), Feb 1962 to Oct 2026: 777 months.
2. **Convert it to an annual HMM**, since the lifecycle model makes one decision a year: simulate 50,000 years of monthly returns
   from the fitted HMM, add up each year's 12 monthly log returns, and fit a 2-regime HMM to the simulated annual returns.
   (An HMM fit directly to the 63 calendar years of data barely has any information about how persistent the regimes are.)
3. The bank account pays the **average real T-bill rate** over the same months (0.6% a year) in every regime, without risk.
   Equities and bonds pay that rate plus their excess returns, so the bank market and the bonds market share one HMM, with the same regimes.

As a robustness check, an HMM fit to equities alone from July 1926 includes the Great Depression (used with the bank only, since
there are no bond returns that early).

![History](python/plots/market_hmm_history.png)

The annual HMMs, against the made-up one (log returns; fitted equity and bond returns are the real T-bill rate plus the excess return):

| | made up | fitted since 1962 | fitted since 1926, stocks only |
|---|---|---|---|
| Pr(calm next year \| calm), Pr(turbulent next year \| turbulent) | 0.90, 0.75 | 0.74, 0.55 | 0.85, 0.45 |
| long run share of turbulent years | 29% | 37% | 21% |
| equities, calm: mean log return, volatility | 9%, 13% | 11.4%, 12% | 12.3%, 13% |
| equities, turbulent: mean log return, volatility | -2%, 28% | -2.3%, 20% | -13.3%, 29% |
| bonds, calm: mean log return, volatility | 2%, 6% | 0.7%, 6% | |
| bonds, turbulent: mean log return, volatility | 3%, 8% | 3.8%, 10% | |
| stock-bond correlation, calm / turbulent | 0.2 / -0.4 | 0.14 / 0.08 | |
| bank (real T-bill rate) | 1% | 0.6% | 0.3% |

* **Regimes are much less persistent than the made-up ones, at an annual frequency.** Monthly calm spells last about 19 months on average,
  and turbulent spells about 10 months, so a year often contains both. Next year is turbulent with probability 0.55 after a
  turbulent year and 0.26 after a calm one (made up: 0.75 and 0.10), so this year's regime says much less about next year's.
* **The equity returns in each regime are close to the made-up guesses**, but turbulent years are less volatile (20% rather than 28%),
  unless the sample includes the Great Depression, which makes the turbulent regime much worse (-13% a year, 29% volatility), rarer and shorter.
* **Bonds pay more in turbulent years** (a flight to quality in mean returns), but **the stock-bond correlation is positive in both regimes**,
  not negative in turbulent years. The bottom panel shows why: the correlation changes with the decade, not the regime. It was positive from the
  late 1960s to 1999, negative from 2000 to 2021, and positive again since 2022. Fit separately, the 1962-1999 regimes have correlations
  of 0.33 (calm) and 0.25 (turbulent), and the 2000-2026 regimes -0.27 and -0.12. A 2-regime HMM driven by volatility can't capture eras
  that last decades, and with 64 years of data there are only about three of them.
* **Two regimes beat one, and a third doesn't buy much.** Out of sample (fit before 2000, forward algorithm over the whole sample,
  score 2000 onward, as in finance_playground), the average log likelihood per month is 4.00 with 1 regime, 4.10 with 2 and 4.10 with 3.
  BIC prefers 3, but the third regime is the unusually quiet bond market of 1963-65 (bond volatility of 1% a year), not a correlation regime.
* **The annual conversion is approximate.** The likelihood is flat in the direction of more or less persistent regimes, so the
  annual transition probabilities move by about 0.01-0.02 with the simulation's seed. An HMM fit directly to the 63 calendar years
  finds no persistence at all (Pr(turbulent next year | turbulent) = 0.32, less than the long run share), but 63 observations can't
  pin that down.

### What changes in the lifecycle model?

[consumption_portfolio_fitted.py](python/consumption_portfolio_fitted.py) solves the lifecycle model (no unemployment risk) with each HMM,
and with an i.i.d. version of each (the same long run mean and covariance).

![Equity share by age, made-up vs fitted](python/plots/portfolio_fitted_risky_share_by_age.png)

![Lifecycles, made-up vs fitted](python/plots/portfolio_fitted_lifecycle.png)

| | made up | fitted since 1962 | fitted since 1926, stocks only |
|---|---|---|---|
| **Bank and equities** | | | |
| glide path starts, Pr(turbulent) = 0.1 / 0.5 / 0.9 | 56 / 51 / 45 | 58 / 56 / 53 | 55 / 51 / 46 |
| equity share at 65, Pr(turbulent) = 0.1 / 0.5 / 0.9 | 0.46 / 0.22 / 0.11 | 0.56 / 0.43 / 0.31 | 0.41 / 0.24 / 0.13 |
| equity share at 65, i.i.d. returns | 0.36 | 0.52 | 0.41 |
| mean equity share, ages 45-54: HMM / i.i.d. | 0.94 / 0.98 | 1.00 / 1.00 | 0.96 / 0.99 |
| mean equity share, ages 65-84: HMM / i.i.d. | 0.36 / 0.36 | 0.48 / 0.52 | 0.38 / 0.41 |
| median wealth at 64 (initial incomes) | 17.9 | 18.7 | 19.9 |
| **Bonds and equities** | | | |
| glide path starts, Pr(turbulent) = 0.1 / 0.5 / 0.9 | 55 / 48 / 39 | 57 / 54 / 49 | |
| equity share at 65, Pr(turbulent) = 0.1 / 0.5 / 0.9 | 0.47 / 0.27 / 0.18 | 0.57 / 0.44 / 0.33 | |
| equity share at 65, i.i.d. returns | 0.37 | 0.51 | |
| mean equity share, ages 45-54: HMM / i.i.d. | 0.88 / 0.95 | 0.98 / 1.00 | |
| mean equity share, ages 65-84: HMM / i.i.d. | 0.40 / 0.37 | 0.49 / 0.51 | |
| median wealth at 64 (initial incomes) | 17.1 | 18.1 | |

(The glide path starts at the age after the last working age with 100% equities, with savings at the simulated median for each age.)

* **Beliefs matter about half as much.** The gap between the glide paths of an agent who's fairly sure the market is calm
  (Pr(turbulent) = 0.1) and one who's fairly sure it's turbulent (0.9) shrinks from 11 to 5 years with the bank, and from 16 to 8
  years with bonds. With less persistent regimes, this year's regime says less about next year's returns, and the agent is rarely
  confident about the regime anyway, because one year of returns doesn't separate a calm year from a turbulent one very well.
  With the fitted bank market, Pr(turbulent) can't fall below about 0.13: even after a calm year, next year is turbulent with
  probability 0.26, and the most calm-looking return only cuts the odds of turbulence by a factor of 0.42 (with bonds, their returns
  are extra evidence, and beliefs can go a bit lower). Along simulated lifecycles the fitted beliefs are mostly between 0.1 and 0.4
  (right panels), while the made-up HMM's are often below 0.1. In retirement, beliefs
  still matter: 0.56 vs 0.31 equities with the bank (made up: 0.46 vs 0.11).
* **More equities overall.** Fitted turbulent years are less volatile (20% rather than 28%) and the bank pays less (0.6% rather than 1%),
  so the glide path starts later (56 rather than 51 with the bank, at Pr(turbulent) = 0.5), and retirees hold about half their savings
  in equities rather than about a third.
* **Unless the sample includes the Great Depression.** Fit to equities since 1926, the turbulent regime is rarer, but much worse, and
  the lifecycle portfolio looks a lot like the made-up one: the glide paths at different beliefs are 9 years apart, and retirees
  hold 0.38 equities. The answer depends on whether a 1930s-style crash is in the sample, which is one reason to take parameter
  uncertainty seriously (see the next steps).
* **Bonds or the bank barely matters with fitted parameters.** Fitted bonds pay more in turbulent years, but don't hedge
  equities (the correlation is positive in both regimes), and the bonds and bank portfolios are within 0.02 of each other at 65.
  With the made-up parameters, bonds hedged equities in turbulent years, and an agent who's fairly sure that the market is
  turbulent held 0.18 rather than 0.11 equities.
* **Regime switching still changes the portfolio more than saving.** Median wealth at 64 is 4% to 11% higher than with the made-up
  HMM (fitted equities pay a bit more on average, and the agent holds more of them). Along
  simulated lifecycles, the fitted HMM's agent holds slightly fewer equities in retirement than an agent who believes returns are
  i.i.d. (0.48 vs 0.52), because their beliefs are rarely confidently calm; with the made-up HMM the two were about the same.

**Caveats.** The agent knows the fitted parameters exactly; in reality they're uncertain (especially the persistence, see above), and an
agent who learns them too is a harder problem. Bond returns are computed from yields. The bank's real rate is constant, while real T-bill returns
varied with inflation. Unemployment risk (previous section) still uses the made-up HMM.

Checks (`uv run pytest`): bond returns from yields (a par bond at an unchanged yield earns its coupon, and small yield changes match
its duration), parsing the Ken French and FRED files, calendar-year returns only from complete years, the committed snapshot's
coverage and moments; converting a monthly HMM whose regimes almost never switch within a year gives P<sup>12</sup>, 12 times the
means and covariances; with one regime the out-of-sample log likelihood is the i.i.d. Gaussian's (as in finance_playground); the
committed fitted parameters match a refit of the snapshot; and the fitted markets pay the real T-bill rate plus the fitted excess returns.

## Next steps

* **Parameter uncertainty.** The fitted HMM's persistence is uncertain, and including the Great Depression changes the answer.
  A next step: refit the HMM to data simulated from the fitted one (a parametric bootstrap), re-solve the lifecycle model at a few
  of the refits, and see how much the glide paths move. An agent who also learns the parameters is a harder problem.
* **A stock-bond correlation regime.** In the data, the sign of the stock-bond correlation changes with the decade, not with the
  volatility regime. Capturing that needs either more regimes (e.g. 4: calm or turbulent, times positive or negative correlation)
  or a second, slower Markov chain for the correlation, and in both cases a belief over more than 2 regimes (see K > 2 regimes below).
* **Calibrate unemployment risk to data.** For example, the unemployment rate (FRED's UNRATE, from 1948) in calm and turbulent
  years, weighting each year by the fitted HMM's smoothed probability that it was turbulent. The annual time step makes unemployment
  spells last at least a year, much longer than typical US spells, so the income lost per job loss is a better target than the duration.
* **K > 2 regimes.** The code is written for K regimes (the belief grid has K - 1 dimensions), but has only been run with K ≤ 2.
  For K ≥ 3 the product grid over beliefs includes points off the simplex, and the grid grows quickly.
* **Approximate policy iteration**, as in the model above, with the belief as a feature. Grid-based backward induction won't scale to many regimes or assets.
* **Richer unemployment risk.** Unemployment insurance that runs out, a scar that depends on the regime (displaced workers lose more in recessions),
  or a signal of the aggregate unemployment rate, which would tell the agent much more about the regime than their own employment status does.
* The consumption-fraction-by-belief table that the script prints is confounded by wealth (agents who believe the market is turbulent have usually just had bad returns), so it's not a clean measure of how beliefs change saving.

# Windy Gridworld

Solutions:

* [WindyGridWorld.elm](elm/src/WindyGridWorld.elm)
* [WindyGridWorld.jl](julia/WindyGridWorld.jl)
* [windy_gridworld.py](python/windy_gridworld.py)

This problem is loosely based on Figure 4.2 and on Example 6.5 in
[Reinforcement Learning](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)
by Sutton and Barto.

![Value and Policy Functions](python/plots/value_and_policy_functions_solved_by_policy_iteration_with_wind.png)

![Value and Policy Functions](python/plots/value_and_policy_functions_solved_by_policy_iteration_without_wind.png)

The agent's state is their (x, y) location on a grid,
and the actions are {stay, left, right, down, up}.
The problem is episodic, and ends when the agent reaches
the target location (the X in the image above). The
[reward is -1](python/windy_gridworld.py#L15)
in every period, so the agent's goal is to reach the
target in as few moves as possible.

There are two complications that make the problem interesting:

* Certain positions are "passable obstacles" (denoted by
red circles in the image above), and these are very costly (the
[reward is -10](python/windy_gridworld.py#L19)
; you can imagine the agent getting "stuck" for
10 moves if they walk into one of these locations).
* There is random "wind" in the up-down direction (y axis),
which sometimes pushes the agent [either up or down](python/windy_gridworld.py#L32)
beyond their intended move. This means the agent might be pushed into a
costly obstacle if they are either directly above or beneath it.
Notice that the optimal policy (black arrows in the figure above)
involves circumventing the obstacles by a wide margin in the
y direction.

The addition of randomness (the wind) changes the solution in
subtle ways:

* In the non-stochastic version of the problem (i.e. without wind),
there are many more ties in the policy function
(i.e. points in the state space at which there are multiple optimal actions).
There exist multiple paths of equal length that avoid the obstacles and reach the
target point in an optimal number of steps, and the agent has no reason to prefer
one such path above another. Adding wind breaks _most_ (but not all) ties:
with wind, the agent generally prefers to remain far from the obstacles (to reduce the
probability of being blown into one), but also has the possibility of using the wind
advantageously (by moving horizontally and letting the wind move the agent vertically).

* The value function is _generally_ lower with wind (because the agent now faces
the risk that they will hit an obstacle, even when they act optimally), but at
certain values of the wind probabilities and at certain points in the state space,
the reverse can be true.

* It is sometimes optimal for the agent to walk straight towards the obstacle!

![Simulation](python/plots/simulated_paths_starting_from_0_0.png)

![Simulation](python/plots/simulated_paths_starting_from_0_7.png)

![Simulation](python/plots/simulated_paths_starting_from_7_1.png)

![Simulation](python/plots/simulated_paths_starting_from_9_10.png)