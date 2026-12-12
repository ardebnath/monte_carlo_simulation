from ast import Import

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
import yfinance as yf
import yfinance as yf

# Monte Carlo Simulation for Stock Price Forecasting
# Fetch data
def get_data(stock_symbol, start_date, end_date):
    stock_data = yf.download(stock_symbol, start=start_date, end=end_date, progress=False)
    stock_data = stock_data['Close']
    returns = stock_data.pct_change()
    mean_return = returns.mean()   
    covmatrix = returns.cov()
    return stock_data, mean_return, covmatrix

#list of stokks to be used in the simulation 
stock_list = input("Enter the stock symbols ( 'CBA','BHP', 'TLS','NAD','WBC', 'STO') separated by commas: ").split(',')  #['TLS'] #, 'CBA','BHP', 'TLS','NAD','WBC', 'STO'
stocks = [stock + '.AX' for stock in stock_list]

# Set the start and end dates for the data
end_date = dt.datetime.now()
start_date = end_date - dt.timedelta(days=300)  # Use the last 300 days of data

stock_data, mean_return, cov_matrix = get_data(stocks[0], start_date, end_date)
# tast 1
#print(mean_return)

weights = np.random.random(len(mean_return))
weights = weights / np.sum(weights)

# tast 2
#print("Weights:", weights)

# monte carlo simulation function
    #number of simulations
monte_carlo_simulations = 10000
time_horizon =  365 # days time frem

#take array of mean return and fill it with the mean return value for each stock
mean_model = np.full(shape=(time_horizon, len(weights)), fill_value=mean_return)
mean_model = mean_model.T
portfolio_sims = np.full(shape=(time_horizon, monte_carlo_simulations), fill_value=0.0)
initial_portfolio_value = 1000

for a in range(0, monte_carlo_simulations):
    z = np.random.normal(size=(time_horizon, len(weights)))
    l = np.linalg.cholesky(cov_matrix)
    daily_returns = mean_model + np.inner(l, z)
    portfolio_sims[:, a] = np.cumprod(np.inner(weights, daily_returns.T) + 1)*initial_portfolio_value

plt.plot(portfolio_sims)
plt.title(f'Monte Carlo Simulation of Portfolio Value Over Time of {stocks[0]}')
plt.xlabel('Days')
plt.ylabel('Portfolio Value ($)')
#plt.savefig(f'monte_carlo_simulation_{stocks[0]}.jpg', dpi=300, bbox_inches='tight')
plt.show()