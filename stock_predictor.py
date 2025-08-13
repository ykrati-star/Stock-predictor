# stock_predictor

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from datetime import timedelta

def fetch_stock_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end)
    return df

def prepare_data(df, future_days):
    df = df[['Close']] 
    df['Prediction'] = df[['Close']].shift(-future_days)
    X = np.array(df.drop(['Prediction'], axis=1))[:-future_days]
    y = np.array(df['Prediction'])[:-future_days]
    return X, y, df

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = LinearRegression()
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    return model, accuracy

def predict_future(model, df, future_days):
    X_future = np.array(df.drop(['Prediction'], axis=1))[-future_days:]
    predictions = model.predict(X_future)

    last_date = df.index[-1]
    future_dates = [last_date + timedelta(days=i+1) for i in range(future_days)]
    return pd.DataFrame({'Date': future_dates, 'Predicted Price': predictions})

def plot_predictions(df, forecast_df):
    plt.figure(figsize=(10, 6))
    plt.plot(df.index, df['Close'], label="Actual Price", color='blue')
    plt.plot(forecast_df['Date'], forecast_df['Predicted Price'], label="Predicted Price", color='red', linestyle='--')
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.title("Stock Price Prediction")
    plt.legend()
    plt.grid(True)
    plt.savefig("prediction_chart.png")
    plt.show()

def main():
    print("📈 Stock Price Predictor")
    ticker = input("Enter Stock Symbol (e.g., AAPL, TSLA): ").upper()
    
    df = fetch_stock_data(ticker, start="2020-01-01", end="2024-12-31")
    df.to_csv(f"{ticker}_historical.csv")

    future_days = 25
    X, y, df = prepare_data(df, future_days)

    model, accuracy = train_model(X, y)
    print(f"\n✅ Model Trained with Accuracy: {accuracy:.2%}")

    forecast_df = predict_future(model, df, future_days)
    forecast_df.to_csv(f"{ticker}_predictions.csv", index=False)
    print("\n📊 Next 25 Days Predictions saved to CSV.")

    plot_predictions(df, forecast_df)

if __name__ == "__main__":
    main()
