import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

stock_symbol = input("Enter company stock symbol: ")
start_date = input("Enter start date (YYYY-MM-DD): ")
end_date = input("Enter end date (YYYY-MM-DD): ")

print(f"\nDownloading {stock_symbol} stock data...")
data = yf.download(stock_symbol, start=start_date, end=end_date)

if data.empty:
    print("No data found")
    exit()

data = data[['Close']]

data['Days'] = np.arange(len(data))

X = data[['Days']]    
y = data['Close']    

model = LinearRegression()
model.fit(X, y)

future_days = np.arange(len(data), len(data) + 30).reshape(-1, 1)
future_prices = model.predict(future_days)

print(f"\nPredicted {stock_symbol} Stock Prices for Next 30 Days:")
for i, price in enumerate(future_prices, start=1):
    print(f"Day {i}: ${float(price):.2f}")


plt.figure(figsize=(10, 5))
plt.plot(data['Days'], y, label="Actual Stock Price")
plt.plot(future_days, future_prices, color='red', label="Predicted Stock Price")

plt.xlabel("Days")
plt.ylabel("Stock Price ($)")
plt.title(f"{stock_symbol} Stock Price Prediction using Linear Regression")
plt.legend()
plt.grid(True)
plt.show()
