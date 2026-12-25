# SPY vs. RSP: Does Divergence Warn of Weaker Returns?

Does a week when SPY (cap-weighted S&P 500) rises while RSP (equal-weight S&P 500) falls
predict a lower SPY return the following week?

**Short answer:** I found no statistically significant evidence that it does.

## Data and method
- Weekly adjusted prices from [Alpha Vantage](https://www.alphavantage.co/documentation/#weeklyadj)
- 1,230 weeks, May 23, 2003 to December 11, 2026
- Warning indicator, lagged variables, two-sample t-test and two OLS regressions
- Python: pandas, NumPy, Matplotlib, SciPy, statsmodels

## Results
| Test | Estimate | p-value |
|---|---|---|
| Mean return after warning vs. other weeks (t-test) | -0.087 pp | 0.787 |
| OLS: previous week's SPY return | -0.0957 | 0.0008 |
| OLS: warning, controlling for previous return | -0.0587 | 0.854 |

The lagged return is significant but explains only about 0.92% of weekly variation.

![Distribution of weekly SPY returns](images/histogram.png)
![SPY returns across consecutive weeks](images/scatter.png)

## Limitations
- Only 58 weeks follow a warning.
- The t-test assumes equal variances, and OLS uses conventional standard errors.
- The analysis is in-sample. It does not show causation or a working trading strategy.

## How to run
1. Get weekly adjusted data for SPY and RSP from Alpha Vantage (CSV format).
2. Save the files as `data/weekly_adjusted_SPY.csv` and `data/weekly_adjusted_RSP.csv`.
3. Run `pip install -r requirements.txt`
4. Run `python spy_rsp_analysis.py`

Newer downloads include more weeks, so results may differ slightly.
