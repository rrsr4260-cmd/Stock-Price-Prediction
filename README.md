📈 Stock Price Prediction System
Machine Learning + Streamlit Interactive Dashboard


🚀 Overview

The Stock Price Prediction System is a Machine Learning-based application that predicts future stock prices using historical market data.

It integrates multiple ML models with an interactive Streamlit dashboard, enabling users to input stock values, visualize trends, and receive intelligent recommendations such as BUY, SELL, or HOLD.

🎯 Key Features

✔ Predict next-day stock closing price
✔ Interactive UI with Streamlit (Dark Theme)
✔ Model comparison (Random Forest, Decision Tree, Linear Regression)
✔ Real-time user input prediction
✔ 7-day future stock forecast
✔ Recommendation system (BUY / SELL / HOLD)
✔ Confidence score based on model performance
✔ Historical data visualization
✔ Actual vs Predicted graph
✔ Downloadable CSV reports
✔ Prediction history tracking

🛠️ Tech Stack
Category	Tools
Programming Language	Python
Machine Learning	Scikit-learn
UI Framework	Streamlit
Data Source	yFinance API
Data Processing	Pandas, NumPy
Visualization	Matplotlib


📂 Project Structure
stock_app/
│
├── app.py                     # Main Streamlit application
├── prediction_history.csv     # Stores user predictions
├── README.md
└── .streamlit/
    └── config.toml           # Dark theme configuration
⚙️ Installation

Clone the repository:

git clone https://github.com/rrsr4260-cmd/stock-price-prediction.git
cd stock-price-prediction

Install dependencies:

pip install streamlit pandas numpy matplotlib scikit-learn yfinance
▶️ Run the Application
streamlit run app.py

Then open:
http://localhost:8501

📊 How It Works
Fetch historical stock data using yFinance API
Apply feature engineering:
Moving averages (SMA, EMA)
RSI, MACD
Lag features
Train multiple ML models
Select the best-performing model
Predict next-day stock price


📈 Example Output
Predicted Price: 226.45
Recommendation: BUY
Confidence Score: 82%
Expected Change: +3.45%

⚠️ Limitations
Based only on historical data
Does not consider external factors (news, economy, global events)
Not suitable for real-world financial investment decisions

🔮 Future Enhancements
Deep Learning models (LSTM, RNN)
News sentiment analysis
Real-time trading integration
Mobile application
Multi-stock comparison

👨‍💻 Author
Ritu Raj,Sakshi Ray
MCA (AI/ML)
Chandigarh University

📌 Disclaimer
This project is developed for academic and educational purposes only.
It should not be used for real financial decision-making.

⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub!
