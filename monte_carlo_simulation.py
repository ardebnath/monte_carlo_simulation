import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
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
stock_list = ['AAPL', 'MSFT', 'GOOGL']
stocks = [stock + '.AX' for stock in stock_list]

# Set the start and end dates for the data
end_date = dt.datetime.now()
start_date = end_date - dt.timedelta(days=300)  # Use the last 300 days of data

# tast 1
stock_data, mean_return, cov_matrix = get_data(stocks[0], start_date, end_date)
print(mean_return)
