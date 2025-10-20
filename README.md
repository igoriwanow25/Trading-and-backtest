# MT5 Trading System 🤖📈

An automated trading system for MetaTrader 5 that implements technical analysis strategies with backtesting and parameter optimization capabilities.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Trading Strategy](#trading-strategy)
- [Configuration](#configuration)
- [Results Analysis](#results-analysis)
- [Disclaimer](#disclaimer)
- [License](#license)

## 🎯 Overview

This project provides a complete trading system for MetaTrader 5 (MT5) that combines:

- **Live Trading**: Automated execution of trades based on technical indicators
- **Backtesting**: Historical performance testing of trading strategies
- **Parameter Optimization**: Finding optimal strategy parameters through grid search
- **Performance Analysis**: Jupyter Notebook for visualizing and analyzing results

The system trades on major forex pairs (EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD) using a combination of technical indicators including Simple Moving Averages (SMA), Relative Strength Index (RSI), Bollinger Bands (BB), and Average True Range (ATR).

## ✨ Features

- 📊 **Multi-Symbol Trading**: Supports trading on 5 major forex pairs simultaneously
- 🔄 **Automated Execution**: Real-time monitoring and trade execution
- 📈 **Technical Indicators**: SMA, RSI, Bollinger Bands, ATR implementation
- 🧪 **Fast Backtesting**: Optimized backtesting engine for quick strategy validation
- 🔍 **Parameter Optimization**: Grid search with parallel processing for finding optimal parameters
- 📉 **Risk Management**: Configurable stop-loss and take-profit levels using ATR
- 📊 **Performance Metrics**: Comprehensive analysis of strategy performance
- 🔔 **Progress Tracking**: Real-time progress bars during optimization

## 📁 Project Structure

```
MT5-Trading-System/
├── QUANTREO/
│   └── MetaTrader_script.py      # MT5 connection management utilities
├── main.py                        # Live trading execution script
├── new_strategy_testing.py        # Fast backtesting implementation
├── Testing-parameters.py          # Parameter testing with specific configurations
├── Finding_parameters_all.py      # Grid search parameter optimization
├── Strategy_testing.py            # Single strategy backtesting
├── intepreting-results.ipynb     # Results visualization and analysis
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

### File Descriptions

| File | Purpose | Key Features |
|------|---------|--------------|
| `main.py` | Live trading engine | Real-time execution, position management, multi-symbol support |
| `new_strategy_testing.py` | Fast backtester | Historical data retrieval, indicator calculation, trade simulation |
| `Testing-parameters.py` | Parameter testing | Backtesting.py integration, multiprocessing, custom parameters |
| `Finding_parameters_all.py` | Advanced optimization | Grid search, parallel processing, best results export |
| `Strategy_testing.py` | Strategy validation | Single configuration testing, performance verification |
| `MetaTrader_script.py` | MT5 utilities | Connection management, timeframe mapping, data retrieval |

## 🔧 Prerequisites

Before running this project, ensure you have:

1. **MetaTrader 5 Terminal** installed and running on Windows
2. **Python 3.8 - 3.11** (MT5 API doesn't support Python 4.0+)
3. **Active MT5 account** (demo or live)
4. **Algo Trading enabled** in MT5 Terminal settings (Tools → Options → Expert Advisors → "Allow automated trading")

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/MT5-Trading-System.git
cd MT5-Trading-System
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Optional: Jupyter Notebook Setup

If you want to use the analysis notebook:

```bash
pip install jupyter matplotlib seaborn
```

## 🚀 Usage

### Live Trading

Start the automated trading system:

```bash
python main.py
```

**Parameters to configure in `main.py`:**
- `SYMBOLS`: List of trading pairs
- `BASE_PARAMS`: Strategy parameters (lot size, timeframes, indicator settings)
- `RUN_DURATION_HOURS`: How long the bot should run
- `INITIAL_BALANCE`: Starting balance for tracking

### Backtesting

Run a backtest on historical data:

```bash
python new_strategy_testing.py
```

**Key parameters:**
- `START_DATE`: Beginning of backtesting period
- `END_DATE`: End of backtesting period
- `INITIAL_BALANCE`: Starting capital
- `LOT_SIZE`: Position size

### Parameter Optimization

Find optimal parameters using grid search:

```bash
python Finding_parameters_all.py
```

This will:
- Test multiple parameter combinations
- Use parallel processing for speed
- Export best-performing configurations
- Display progress bars during optimization

### Single Strategy Testing

Test a specific strategy configuration:

```bash
python Strategy_testing.py
```

Configure:
- `SLcoef`: Stop-loss coefficient
- `TPSLratio`: Take-profit to stop-loss ratio
- `position_size`: Trade size
- `leverage`: Account leverage

### Results Analysis

Analyze backtesting results in Jupyter Notebook:

```bash
jupyter notebook intepreting-results.ipynb
```

## 📊 Trading Strategy

The system implements a multi-indicator technical analysis strategy:

### Entry Signals

**Long Position:**
- Short SMA crosses above Medium SMA
- Price above Long SMA (trend confirmation)
- RSI between oversold and neutral zones (30-50)
- Price near or below lower Bollinger Band

**Short Position:**
- Short SMA crosses below Medium SMA
- Price below Long SMA (trend confirmation)
- RSI between neutral and overbought zones (50-70)
- Price near or above upper Bollinger Band

### Exit Signals

- **Stop Loss**: Based on ATR (Average True Range × multiplier)
- **Take Profit**: Calculated using risk-reward ratio
- **Trailing Stop**: Optional implementation available

### Risk Management

- Fixed lot size or percentage-based position sizing
- ATR-based stop loss for volatility adjustment
- Maximum drawdown monitoring
- Per-symbol position limits

## ⚙️ Configuration

### Default Parameters

```python
BASE_PARAMS = {
    "lot_size": 0.1,              # Position size
    "timeframe": mt5.TIMEFRAME_H1,  # 1-hour candles
    "sma_short": 20,               # Fast moving average
    "sma_medium": 50,              # Medium moving average
    "sma_long": 200,               # Slow moving average
    "rsi_period": 14,              # RSI calculation period
    "rsi_oversold": 30,            # Oversold threshold
    "rsi_overbought": 70,          # Overbought threshold
    "bb_period": 20,               # Bollinger Bands period
    "bb_std_dev": 2,               # Standard deviations
    "atr_period": 14,              # ATR calculation period
    "atr_multiplier_sl": 1.5,      # Stop loss multiplier
    "risk_reward_ratio": 2.0       # Risk-reward ratio
}
```

### Customization

Modify parameters in the respective files:
- `main.py` for live trading
- `new_strategy_testing.py` for backtesting
- `Finding_parameters_all.py` for optimization ranges

## 📈 Results Analysis

The `intepreting-results.ipynb` notebook provides:

- **Performance Metrics**: Win rate, profit factor, Sharpe ratio
- **Equity Curves**: Visual representation of account growth
- **Drawdown Analysis**: Maximum and average drawdowns
- **Trade Distribution**: Win/loss analysis by symbol and timeframe
- **Parameter Sensitivity**: Impact of different parameters on performance

## ⚠️ Disclaimer

**IMPORTANT: This software is for educational purposes only.**

- Trading forex and CFDs involves substantial risk of loss
- Past performance does not guarantee future results
- Never trade with money you cannot afford to lose
- Always test strategies on demo accounts first
- The authors are not responsible for any financial losses
- Use at your own risk

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Happy Trading! 📈🚀**

*Remember: Always backtest thoroughly and start with a demo account!*
