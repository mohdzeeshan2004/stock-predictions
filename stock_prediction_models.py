"""
Stock Price Prediction using LSTM-like Neural Networks and Support Vector Regression
This module implements and compares machine learning models for stock price forecasting
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from datetime import datetime, timedelta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)


class StockDataManager:
    """Manages stock data download and preprocessing"""
    
    def __init__(self, ticker, start_date, end_date):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
    def download_data(self):
        """Download stock data from Yahoo Finance"""
        print(f"\n[*] Downloading {self.ticker} data from {self.start_date} to {self.end_date}...")
        self.data = yf.download(self.ticker, start=self.start_date, end=self.end_date, progress=False)
        print(f"[+] Data downloaded successfully! Shape: {self.data.shape}")
        return self.data
    
    def prepare_data(self, lookback=60):
        """
        Prepare data for modeling
        lookback: number of previous days to use for prediction
        """
        print(f"\n[*] Preparing data with lookback period: {lookback} days...")
        
        # Use closing prices
        data = self.data['Close'].values.reshape(-1, 1)
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(data)
        
        # Create sequences
        X, y = [], []
        for i in range(lookback, len(scaled_data)):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        
        print(f"[+] Data prepared! X shape: {X.shape}, y shape: {y.shape}")
        
        return X, y, scaled_data
    
    def train_test_split(self, X, y, test_size=0.2):
        """Split data into training and testing sets"""
        split_idx = int(len(X) * (1 - test_size))
        
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"\n[*] Train-Test Split: {len(X_train)} train, {len(X_test)} test")
        
        return X_train, X_test, y_train, y_test


class LSTMPredictor:
    """LSTM-like Neural Network (using MLPRegressor) for stock price prediction"""
    
    def __init__(self, lookback=60):
        self.lookback = lookback
        self.model = None
        self.scaler = MinMaxScaler()
        
    def build_model(self):
        """Build MLP model with LSTM-like architecture"""
        print("\n[*] Building LSTM-like Neural Network model...")
        
        # Using MLPRegressor with architecture similar to LSTM
        self.model = MLPRegressor(
            hidden_layer_sizes=(100, 100, 50, 25),  # Deep network
            activation='relu',
            solver='adam',
            learning_rate='adaptive',
            max_iter=500,
            batch_size=32,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            verbose=0
        )
        
        print("[+] LSTM-like model built successfully!")
        return self.model
    
    def train(self, X_train, y_train):
        """Train the neural network model"""
        print(f"\n[*] Training LSTM-like model ({len(X_train)} samples)...")
        
        # Scale features for neural network
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        self.model.fit(X_train_scaled, y_train)
        
        train_score = self.model.score(X_train_scaled, y_train)
        print(f"[+] Training completed! R² score: {train_score:.6f}")
        print(f"[+] Number of iterations: {self.model.n_iter_}")
        
        return self.model
    
    def predict(self, X_test):
        """Make predictions on test data"""
        print("\n[*] Making LSTM-like predictions...")
        X_test_scaled = self.scaler.transform(X_test)
        predictions = self.model.predict(X_test_scaled)
        print("[+] LSTM-like predictions completed!")
        return predictions


class SVRPredictor:
    """Support Vector Regression for stock price prediction"""
    
    def __init__(self):
        self.model = None
        
    def build_model(self, kernel='rbf', C=100, epsilon=0.01, gamma='scale'):
        """Build SVR model"""
        print("\n[*] Building SVR model...")
        self.model = SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma)
        print(f"[+] SVR model built! Kernel: {kernel}, C: {C}, Epsilon: {epsilon}")
        return self.model
    
    def train(self, X_train, y_train):
        """Train the SVR model"""
        print(f"\n[*] Training SVR model ({len(X_train)} samples)...")
        self.model.fit(X_train, y_train)
        train_score = self.model.score(X_train, y_train)
        print(f"[+] Training completed! R² score: {train_score:.6f}")
        return self.model
    
    def predict(self, X_test):
        """Make predictions on test data"""
        print("\n[*] Making SVR predictions...")
        predictions = self.model.predict(X_test)
        print("[+] SVR predictions completed!")
        return predictions


class ModelEvaluator:
    """Evaluate and compare model performance"""
    
    @staticmethod
    def inverse_transform(predictions, scaler):
        """Convert scaled predictions back to original scale"""
        return scaler.inverse_transform(predictions.reshape(-1, 1))
    
    @staticmethod
    def calculate_metrics(y_true, y_pred):
        """Calculate evaluation metrics"""
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        # Direction Accuracy (% of time model predicts correct direction)
        direction_accuracy = np.mean(np.sign(y_true[1:] - y_true[:-1]) == 
                                     np.sign(y_pred[1:] - y_pred[:-1])) * 100
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2,
            'MAPE': mape,
            'Direction Accuracy': direction_accuracy
        }
    
    @staticmethod
    def print_metrics(model_name, metrics):
        """Print evaluation metrics"""
        print(f"\n{'='*55}")
        print(f"{model_name} - Performance Metrics")
        print(f"{'='*55}")
        print(f"Mean Squared Error (MSE):        ${metrics['MSE']:.6f}")
        print(f"Root Mean Squared Error (RMSE):  ${metrics['RMSE']:.4f}")
        print(f"Mean Absolute Error (MAE):       ${metrics['MAE']:.4f}")
        print(f"R² Score:                        {metrics['R²']:.4f}")
        print(f"Mean Absolute Percentage Error:  {metrics['MAPE']:.2f}%")
        print(f"Direction Accuracy:              {metrics['Direction Accuracy']:.2f}%")
        print(f"{'='*55}")


class VisualizationManager:
    """Create visualizations for predictions and analysis"""
    
    @staticmethod
    def plot_comparison(dates, actual, lstm_pred, svr_pred, ticker, 
                       title="Stock Price Prediction Comparison"):
        """Plot actual vs predicted prices"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle(f'{ticker} - {title}', fontsize=14, fontweight='bold', y=0.995)
        
        # Actual vs LSTM
        axes[0, 0].plot(dates, actual, label='Actual Price', color='black', linewidth=2.5)
        axes[0, 0].plot(dates, lstm_pred, label='LSTM-like Prediction', color='#1f77b4', alpha=0.8, linewidth=2)
        axes[0, 0].fill_between(range(len(dates)), actual.flatten(), lstm_pred.flatten(), 
                               alpha=0.2, color='blue')
        axes[0, 0].set_title('LSTM-like Neural Network Performance', fontsize=11, fontweight='bold')
        axes[0, 0].set_xlabel('Date', fontsize=10)
        axes[0, 0].set_ylabel('Stock Price ($)', fontsize=10)
        axes[0, 0].legend(loc='best', fontsize=9)
        axes[0, 0].grid(alpha=0.3)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Actual vs SVR
        axes[0, 1].plot(dates, actual, label='Actual Price', color='black', linewidth=2.5)
        axes[0, 1].plot(dates, svr_pred, label='SVR Prediction', color='#ff7f0e', alpha=0.8, linewidth=2)
        axes[0, 1].fill_between(range(len(dates)), actual.flatten(), svr_pred.flatten(), 
                               alpha=0.2, color='orange')
        axes[0, 1].set_title('Support Vector Regression Performance', fontsize=11, fontweight='bold')
        axes[0, 1].set_xlabel('Date', fontsize=10)
        axes[0, 1].set_ylabel('Stock Price ($)', fontsize=10)
        axes[0, 1].legend(loc='best', fontsize=9)
        axes[0, 1].grid(alpha=0.3)
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Both models combined
        axes[1, 0].plot(dates, actual, label='Actual Price', color='black', linewidth=2.5, marker='o', 
                       markersize=3, markerfacecolor='black', markeredgewidth=0.5)
        axes[1, 0].plot(dates, lstm_pred, label='LSTM-like', color='#1f77b4', alpha=0.7, linewidth=1.5)
        axes[1, 0].plot(dates, svr_pred, label='SVR', color='#ff7f0e', alpha=0.7, linewidth=1.5)
        axes[1, 0].set_title('Model Comparison', fontsize=11, fontweight='bold')
        axes[1, 0].set_xlabel('Date', fontsize=10)
        axes[1, 0].set_ylabel('Stock Price ($)', fontsize=10)
        axes[1, 0].legend(loc='best', fontsize=9)
        axes[1, 0].grid(alpha=0.3)
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Residuals
        lstm_residuals = actual - lstm_pred
        svr_residuals = actual - svr_pred
        axes[1, 1].plot(dates, lstm_residuals, label='LSTM-like Residuals', color='#1f77b4', 
                       alpha=0.7, linewidth=1.5)
        axes[1, 1].plot(dates, svr_residuals, label='SVR Residuals', color='#ff7f0e', 
                       alpha=0.7, linewidth=1.5)
        axes[1, 1].axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
        axes[1, 1].fill_between(range(len(dates)), lstm_residuals.flatten(), 0, alpha=0.1, color='blue')
        axes[1, 1].fill_between(range(len(dates)), svr_residuals.flatten(), 0, alpha=0.1, color='orange')
        axes[1, 1].set_title('Prediction Residuals (Errors)', fontsize=11, fontweight='bold')
        axes[1, 1].set_xlabel('Date', fontsize=10)
        axes[1, 1].set_ylabel('Residual ($)', fontsize=10)
        axes[1, 1].legend(loc='best', fontsize=9)
        axes[1, 1].grid(alpha=0.3)
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/stock_prediction_comparison.png', dpi=300, bbox_inches='tight')
        print("\n[+] Saved: stock_prediction_comparison.png")
        return fig
    
    @staticmethod
    def plot_metrics_comparison(metrics_lstm, metrics_svr, ticker):
        """Plot metrics comparison between models"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'{ticker} - Models Performance Metrics Comparison', fontsize=12, fontweight='bold')
        
        metrics_names = ['RMSE', 'MAE', 'MAPE']
        lstm_values = [metrics_lstm['RMSE'], metrics_lstm['MAE'], metrics_lstm['MAPE']]
        svr_values = [metrics_svr['RMSE'], metrics_svr['MAE'], metrics_svr['MAPE']]
        
        x = np.arange(len(metrics_names))
        width = 0.35
        
        axes[0].bar(x - width/2, lstm_values, width, label='LSTM-like', color='#1f77b4', alpha=0.8)
        axes[0].bar(x + width/2, svr_values, width, label='SVR', color='#ff7f0e', alpha=0.8)
        axes[0].set_ylabel('Error Value', fontsize=10)
        axes[0].set_title('Error Metrics Comparison', fontsize=11, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(metrics_names)
        axes[0].legend(fontsize=9)
        axes[0].grid(axis='y', alpha=0.3)
        
        # R² and Direction Accuracy
        comparison_names = ['R² Score', 'Direction Accuracy (%)']
        lstm_values_2 = [metrics_lstm['R²'], metrics_lstm['Direction Accuracy']]
        svr_values_2 = [metrics_svr['R²'], metrics_svr['Direction Accuracy']]
        
        x2 = np.arange(len(comparison_names))
        axes[1].bar(x2 - width/2, lstm_values_2, width, label='LSTM-like', color='#1f77b4', alpha=0.8)
        axes[1].bar(x2 + width/2, svr_values_2, width, label='SVR', color='#ff7f0e', alpha=0.8)
        axes[1].set_ylabel('Score', fontsize=10)
        axes[1].set_title('Accuracy Metrics Comparison', fontsize=11, fontweight='bold')
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(comparison_names)
        axes[1].legend(fontsize=9)
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/metrics_comparison.png', dpi=300, bbox_inches='tight')
        print("[+] Saved: metrics_comparison.png")
        return fig


def run_full_pipeline(ticker='AAPL', lookback=60, test_size=0.2):
    """Run the complete stock prediction pipeline"""
    
    print("\n" + "="*75)
    print(f"{'STOCK PRICE PREDICTION - ' + ticker:^75}")
    print("LSTM-like Neural Networks vs Support Vector Regression".center(75))
    print("="*75)
    
    # Set date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*2)  # 2 years of data
    
    # ========== DATA PREPARATION ==========
    print("\n[PHASE 1] DATA PREPARATION")
    print("-" * 75)
    
    data_manager = StockDataManager(ticker, start_date.strftime('%Y-%m-%d'), 
                                    end_date.strftime('%Y-%m-%d'))
    data_manager.download_data()
    
    X, y, scaled_data = data_manager.prepare_data(lookback=lookback)
    X_train, X_test, y_train, y_test = data_manager.train_test_split(X, y, test_size=test_size)
    
    # ========== LSTM MODEL ==========
    print("\n[PHASE 2] LSTM-LIKE NEURAL NETWORK")
    print("-" * 75)
    
    lstm_model = LSTMPredictor(lookback=lookback)
    lstm_model.build_model()
    lstm_model.train(X_train, y_train)
    lstm_predictions = lstm_model.predict(X_test)
    
    # Inverse transform
    y_test_original = data_manager.scaler.inverse_transform(y_test.reshape(-1, 1))
    lstm_pred_original = data_manager.scaler.inverse_transform(lstm_predictions.reshape(-1, 1))
    
    lstm_metrics = ModelEvaluator.calculate_metrics(y_test_original, lstm_pred_original)
    ModelEvaluator.print_metrics("LSTM-LIKE NEURAL NETWORK", lstm_metrics)
    
    # ========== SVR MODEL ==========
    print("\n[PHASE 3] SUPPORT VECTOR REGRESSION")
    print("-" * 75)
    
    svr_model = SVRPredictor()
    svr_model.build_model(kernel='rbf', C=100, epsilon=0.01)
    svr_model.train(X_train, y_train)
    svr_predictions = svr_model.predict(X_test)
    
    # Inverse transform
    svr_pred_original = data_manager.scaler.inverse_transform(svr_predictions.reshape(-1, 1))
    
    svr_metrics = ModelEvaluator.calculate_metrics(y_test_original, svr_pred_original)
    ModelEvaluator.print_metrics("SUPPORT VECTOR REGRESSION", svr_metrics)
    
    # ========== MODEL COMPARISON ==========
    print("\n[PHASE 4] MODEL COMPARISON")
    print("-" * 75)
    
    comparison_df = pd.DataFrame({
        'LSTM-like NN': lstm_metrics,
        'SVR': svr_metrics
    })
    print("\n", comparison_df.to_string())
    
    # Determine best model
    best_model = 'LSTM-like NN' if lstm_metrics['RMSE'] < svr_metrics['RMSE'] else 'SVR'
    best_model_rmse = lstm_metrics['RMSE'] if best_model == 'LSTM-like NN' else svr_metrics['RMSE']
    rmse_difference = abs(lstm_metrics['RMSE'] - svr_metrics['RMSE'])
    rmse_improvement = (rmse_difference / max(lstm_metrics['RMSE'], svr_metrics['RMSE'])) * 100
    
    print(f"\n[+] Best Model: {best_model}")
    print(f"[+] RMSE Difference: ${rmse_difference:.4f} ({rmse_improvement:.2f}% improvement)")
    
    # ========== VISUALIZATIONS ==========
    print("\n[PHASE 5] GENERATING VISUALIZATIONS")
    print("-" * 75)
    
    test_dates = data_manager.data.index[-len(X_test):]
    VisualizationManager.plot_comparison(test_dates, y_test_original, 
                                        lstm_pred_original, svr_pred_original, ticker)
    VisualizationManager.plot_metrics_comparison(lstm_metrics, svr_metrics, ticker)
    
    # ========== SUMMARY STATISTICS ==========
    print("\n[PHASE 6] SUMMARY STATISTICS")
    print("="*75)
    print(f"\nDataset Information:")
    print(f"  Stock Ticker:        {ticker}")
    print(f"  Date Range:          {start_date.date()} to {end_date.date()}")
    print(f"  Total Data Points:   {len(data_manager.data)}")
    print(f"  Training Samples:    {len(X_train)}")
    print(f"  Testing Samples:     {len(X_test)}")
    print(f"  Lookback Period:     {lookback} days")
    print(f"  Train/Test Split:    {int((1-test_size)*100)}% / {int(test_size*100)}%")
    
    print(f"\nPrice Statistics:")
    actual_prices = data_manager.data['Close'].values
    print(f"  Minimum Price:       ${actual_prices.min():.2f}")
    print(f"  Maximum Price:       ${actual_prices.max():.2f}")
    print(f"  Average Price:       ${actual_prices.mean():.2f}")
    print(f"  Price Range:         ${actual_prices.max() - actual_prices.min():.2f}")
    
    print(f"\nModel Performance Summary:")
    print(f"  {best_model:15} RMSE: ${best_model_rmse:.4f} (Best)")
    other_model = 'SVR' if best_model == 'LSTM-like NN' else 'LSTM-like NN'
    other_rmse = svr_metrics['RMSE'] if best_model == 'LSTM-like NN' else lstm_metrics['RMSE']
    print(f"  {other_model:15} RMSE: ${other_rmse:.4f}")
    
    print("\n" + "="*75)
    print("Pipeline execution completed successfully!".center(75))
    print("="*75)
    
    return {
        'data_manager': data_manager,
        'lstm': {'model': lstm_model, 'metrics': lstm_metrics, 'predictions': lstm_pred_original},
        'svr': {'model': svr_model, 'metrics': svr_metrics, 'predictions': svr_pred_original},
        'comparison': comparison_df,
        'test_dates': test_dates,
        'actual_prices': y_test_original
    }


if __name__ == "__main__":
    # Run prediction for Apple stock
    results = run_full_pipeline(ticker='AAPL', lookback=60, test_size=0.2)
