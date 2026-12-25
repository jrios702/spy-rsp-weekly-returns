"""Do weeks when SPY rises while RSP falls precede weaker SPY returns?"""
#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm

#%%
#Importing weekly SPY and RSP prices
#Run from the project folder. See README for how to get the data files.
#Used index_col=0 to identify observations by date.
data1 = pd.read_csv("data/weekly_adjusted_SPY.csv", index_col=0, parse_dates=True).sort_index()
data2 = pd.read_csv("data/weekly_adjusted_RSP.csv", index_col=0, parse_dates=True).sort_index()

#Combining both sets and adjusted to closing prices
data = {}
data['SPY_price'] = data1['adjusted close']
data['RSP_price'] = data2['adjusted close']

df = pd.DataFrame(data)

#Removing dates that do not have prices for both funds
df = df.dropna()

print(df.head())
print(df.tail())

#%%
#Calculating weekly percentage returns
#Using the percentage return formula: r = 100 * (FV / PV - 1)
df['SPY_return'] = 100 * (df['SPY_price'] / df['SPY_price'].shift(1) - 1)

df['RSP_return'] = 100 * (df['RSP_price'] / df['RSP_price'].shift(1) - 1)

df = df.dropna()

#%%
#Made a "warning" indicator using .astype(int), which converts True to 1 and False to 0

#SPY_up equals 1 for positive SPY returns and 0 otherwise.
#RSP_down equals 1 for negative RSP returns and 0 otherwise
df['SPY_up'] = (df['SPY_return'] > 0).astype(int)
df['RSP_down'] = (df['RSP_return'] < 0).astype(int)

#Multiply the indicators so warning equals 1 only when SPY rises while RSP falls
df['warning'] = df['SPY_up'] * df['RSP_down']

#Created lags for comparison of previous week
df['SPY_l1'] = df['SPY_return'].shift(1)
df['warning_l1'] = df['warning'].shift(1)

#Removing observations without previous week predictors
df = df.dropna()

#%%
#Descriptive tables
print(df[['SPY_return', 'RSP_return','SPY_l1', 'warning_l1']].describe())

#The final sample has 1230 weeks, running from May 23, 2003 to December 11, 2026.
#Mean weekly SPY return is about 0.227%, versus about 0.232% for RSP.
#Their standard deviations are 2.383 and 2.617 percentage points.
#RSP returns show greater dispersion in this sample.

#%%
#Comparing warning and other weeks returns
warning_returns = df['SPY_return'][df['warning_l1'] == 1]
other_returns = df['SPY_return'][df['warning_l1'] == 0]

#These tables show how average returns and their distributions differ between the groups.
print("SPY returns after warning weeks:")
print(warning_returns.describe())
print()
print("SPY returns after other weeks")
print(other_returns.describe())

#There are 58 weeks after warnings and 1,172 after other weeks.
#Mean SPY return is 0.144% after warnings and 0.231% after other weeks.
#The difference is approximately -0.087 percentage points.
#A difference in sample means alone doesn't establish any significance.

#%%
#Histogram that shows the distribution of weekly SPY returns, including their spread and extreme observations.
plt.hist(df['SPY_return'])
plt.xlabel("Weekly SPY return (%)")
plt.ylabel("Number of weeks")
plt.title("Distribution of Weekly SPY Returns")

plt.show()

#Returns range from -19.793% to 13.292%, showing extreme weekly outcomes relative to the mean weekly return of 0.227%.

#%%
#Plotted the current-week SPY returns against previous-week returns.
#The fitted trend line summarizes their linear relationship.
x = df['SPY_l1']
y = df['SPY_return']

plt.scatter(x, y)

z = np.polyfit(x, y, 1)
p = np.poly1d(z)

plt.plot(x, p(x), "r--", label="trend line")
plt.xlabel("Previous week's SPY return (%)")
plt.ylabel("Current week's SPY return (%)")
plt.title("SPY Returns Across Consecutive Weeks")
plt.legend()
plt.show()

#The fitted slope is negative.

#%% 
#Tested whether average SPY returns differ after warning weeks compared with other weeks.
#The null hypothesis is that the two population means are equal.
#The alternative hypothesis is that they differ.
t_statistic, p_value = stats.ttest_ind(warning_returns, other_returns)

print("T-statistic:", t_statistic)
print("P-value:", p_value)
#The t-statistic is -0.271 and the p-value is 0.787.
#At 5%, I fail to reject equal population means. 
#The observed lower return after warnings is not statistically significant by this test.
#Failing to reject does not prove that the population means are equal.

#%% 
#Dependent variable is the current week's SPY return, independent variable is the previous week's SPY return.
#This regression determines whether consecutive weekly returns have a linear relationship.

y = df['SPY_return']
x = df['SPY_l1']

X = sm.add_constant(x)
reg = sm.OLS(y, X)
results = reg.fit()

print(results.summary())

#The lagged-return coefficient is -0.0957, with p approximately 0.0008.
#A previous-week return one percentage point higher is associated with a current-week return approximately 0.0957 percentage points lower.
#This relationship is significant at 5% using the reported standard errors.
#R-squared is approximately 0.0092, explaining only 0.92% of variation.
#Statistical significance therefore does not imply strong prediction.

#%%
#Adding the previous week's warning, controlling for its SPY return.
y = df['SPY_return']
x = df[['SPY_l1', 'warning_l1']]

X = sm.add_constant(x)
reg = sm.OLS(y, X)
results = reg.fit()

print(results.summary())

#The warning coefficient is -0.0587, with p = 0.854.
#Holding previous-week SPY return constant, estimated SPY return after a warning is 0.0587 percentage points lower than after other weeks.
#The predicted direction is negative, but the result is not significant.
#The 95% interval is approximately -0.685 to +0.568 percentage points.
#R-squared remains about 0.0092 and adjusted R-squared falls slightly.
#Adding the warning provides almost no improvement in historical fit.

#%%
#Conclusion + Limitations
"""
Neither test provides statistically significant evidence for the proposed warning 
of lower SPY returns after SPY rises while RSP falls. But this also does not prove no 
relationship exists. Only 58 weeks follow warnings. The t-test assumes equal 
variances, and OLS uses conventional standard errors. These assumptions affect 
the validity of the reported inference. This is historical in-sample analysis, 
not an out-of-sample forecasting test, evidence of causation, or proof of a 
working trading strategy. 
"""
#%%