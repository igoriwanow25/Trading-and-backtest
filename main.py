"""
MT5 Live Trading Engine
=======================

Automated trading system for MetaTrader 5 that monitors multiple currency pairs
and executes trades based on technical analysis indicators.

Supported Pairs: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD
Strategy: Multi-indicator approach using SMA, RSI, Bollinger Bands, and ATR
"""

import time
import warnings
from datetime import datetime, timedelta
import pandas as pd
import MetaTrader5 as mt5
from collections import defaultdict
from Functions.MetaTrader_script import *

warnings.filterwarnings("ignore")

# Trading Configuration
SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD"]

BASE_PARAMS = {
    "lot_size": 0.1,              # Position size per trade
    "timeframe": mt5.TIMEFRAME_H1,  # 1-hour candles
    "sma_short": 20,              # Short-term moving average
    "sma_medium": 50,             # Medium-term moving average
    "sma_long": 200,              # Long-term moving average (trend)
    "rsi_period": 14,             # RSI calculation period
    "rsi_oversold": 30,           # Oversold threshold
    "rsi_overbought": 70,         # Overbought threshold
    "bb_period": 20,              # Bollinger Bands period
    "bb_std_dev": 2,              # Standard deviations for BB
    "atr_period": 14,             # ATR period for volatility
    "atr_multiplier_sl": 1.5,     # Stop loss multiplier
    "risk_reward_ratio": 2.0      # Risk/reward ratio for TP
}

# Unique magic numbers for each symbol
MAGIC_NUMBERS = {
    "EURUSD": 17001,
    "GBPUSD": 17002,
    "USDJPY": 17003,
    "AUDUSD": 17004,
    "USDCAD": 17005
}

# Runtime configuration
RUN_DURATION_HOURS = 48      # How long to run the bot
LOOKBACK_PERIODS = 500       # Historical data points to analyze
LOOP_SLEEP_TIME = 10         # Seconds between checks
CHECK_EVERY_MINUTE = True    # Check signals every minute


class TradingEngine:
    """
    Main trading engine for automated MT5 trading.
    
    This class manages:
    - Multiple currency pair monitoring
    - Position tracking and execution
    - Data buffering for analysis
    - Account information caching
    
    Attributes:
        data_buffers (defaultdict): Stores action data for each symbol
        symbol_cache (dict): Caches symbol availability checks
        last_write (dict): Tracks last CSV write timestamp per symbol
        account_cache: Cached account information
        check_count (int): Number of strategy checks performed
    
    Example:
        >>> engine = TradingEngine()
        >>> decision = engine.process_symbol("EURUSD")
        >>> print(decision)
        'EURUSD: Open BUY'
    """
    
    def __init__(self):
        """Initialize trading engine with empty caches and buffers."""
        self.data_buffers = defaultdict(list)
        self.symbol_cache = {}
        self.last_write = {}
        self.last_account = 0
        self.account_cache = None
        self.check_count = 0
    
    def get_params(self, symbol):
        """
        Get trading parameters for a specific symbol.
        
        Args:
            symbol (str): Trading symbol (e.g., 'EURUSD')
        
        Returns:
            dict: Copy of BASE_PARAMS with symbol-specific magic number
        """
        params = BASE_PARAMS.copy()
        params["magic_number"] = MAGIC_NUMBERS[symbol]
        return params
    
    def check_symbol(self, symbol):
        """
        Verify symbol availability in Market Watch.
        
        Uses caching to avoid repeated MT5 API calls.
        
        Args:
            symbol (str): Symbol to check
        
        Returns:
            bool: True if symbol is available, False otherwise
        """
        if symbol not in self.symbol_cache:
            res = mt5.symbol_select(symbol, True)
            info = mt5.symbol_info(symbol)
            self.symbol_cache[symbol] = res
        return self.symbol_cache[symbol]
    
    def buffer_data(self, symbol, data_df):
        """
        Buffer trading action data for later writing to CSV.
        
        Args:
            symbol (str): Trading symbol
            data_df (pd.DataFrame): Action data to buffer
        """
        if not data_df.empty:
            self.data_buffers[symbol].extend(data_df.to_dict('records'))
    
    def write_data(self, symbol=None, force=False):
        """
        Write buffered data to CSV files.
        
        Writes data every 60 seconds or when forced. Creates or appends to
        symbol-specific CSV files with format: action_results_{SYMBOL}_{DATE}.csv
        
        Args:
            symbol (str, optional): Specific symbol to write. If None, writes all.
            force (bool): Force write regardless of time interval
        """
        current_time = time.time()
        symbols = [symbol] if symbol else self.data_buffers.keys()
        
        for sym in symbols:
            if sym in self.data_buffers and self.data_buffers[sym]:
                if force or current_time - self.last_write.get(sym, 0) > 60:
                    df = pd.DataFrame(self.data_buffers[sym])
                    filename = f'action_results_{sym}_{datetime.now().strftime("%Y%m%d")}.csv'
                    try:
                        existing = pd.read_csv(filename)
                        df = pd.concat([existing, df], ignore_index=True)
                    except FileNotFoundError:
                        pass
                    df.to_csv(filename, index=False)
                    self.data_buffers[sym].clear()
                    self.last_write[sym] = current_time
    
    def get_account_info(self):
        """
        Get MT5 account information with caching.
        
        Caches account info for 5 minutes to reduce API calls.
        
        Returns:
            AccountInfo: MT5 account information object
        """
        current_time = time.time()
        if current_time - self.last_account > 300:
            self.account_cache = mt5.account_info()
            self.last_account = current_time
        return self.account_cache
    
    def process_symbol(self, symbol):
        """
        Process trading signals and execute strategy for a symbol.
        
        This is the main logic that:
        1. Checks symbol availability
        2. Runs the improved_strategy function
        3. Buffers action data
        4. Checks current positions
        5. Executes trades based on signals
        
        Args:
            symbol (str): Trading symbol to process
        
        Returns:
            str: Status message indicating action taken
        
        Raises:
            Exception: If strategy calculation fails
        """
        if not self.check_symbol(symbol):
            return f"{symbol}: Unavailable"
        
        params = self.get_params(symbol)
        
        try:
            # Run trading strategy
            buy, sell, sl, tp, action_df = improved_strategy(
                symbol=symbol,
                timeframe=params['timeframe'],
                lookback=LOOKBACK_PERIODS,
                sma_short_period=params['sma_short'],
                sma_medium_period=params['sma_medium'],
                sma_long_period=params['sma_long'],
                rsi_period=params['rsi_period'],
                rsi_oversold=params['rsi_oversold'],
                rsi_overbought=params['rsi_overbought'],
                bb_period=params['bb_period'],
                bb_std_dev=params['bb_std_dev'],
                atr_period=params['atr_period'],
                atr_multiplier_sl=params['atr_multiplier_sl'],
                risk_reward_ratio=params['risk_reward_ratio']
            )
            
            # Buffer the action data
            self.buffer_data(symbol, action_df)
            
            # Check for existing positions
            orders = resume()
            position = None
            if not orders.empty:
                pos_df = orders[(orders["symbol"] == symbol) & (orders["magic"] == params['magic_number'])]
                if len(pos_df) > 0:
                    position = pos_df["position"].iloc[0]
            
            return self.execute_trade(symbol, params, buy, sell, sl, tp, position)
            
        except Exception as e:
            return f"{symbol}: Error ({str(e)[:20]})"
    
    def execute_trade(self, symbol, params, buy, sell, sl, tp, position):
        """
        Execute trade based on signals and current position.
        
        Logic:
        - If position exists and signal is opposite: close position
        - If no position and signal exists: open new position
        - Otherwise: hold or do nothing
        
        Args:
            symbol (str): Trading symbol
            params (dict): Strategy parameters including magic number
            buy (bool): Buy signal
            sell (bool): Sell signal
            sl (float): Stop loss price
            tp (float): Take profit price
            position (int): Current position type (0=buy, 1=sell, None=no position)
        
        Returns:
            str: Action description message
        """
        if position is not None:
            # Close opposite positions
            if (position == 0 and not buy) or (position == 1 and not sell):
                run(symbol, position==0, position==1, params['lot_size'],
                    sl=sl, tp=tp, comment=f"Close-{symbol}", magic=params['magic_number'])
                return f"{symbol}: Close {'BUY' if position==0 else 'SELL'}"
            else:
                return f"{symbol}: Hold {'BUY' if position==0 else 'SELL'}"
        elif buy or sell:
            # Open new position
            run(symbol, buy, sell, params['lot_size'], sl=sl, tp=tp,
                comment=f"Open-{symbol}", magic=params['magic_number'])
            return f"{symbol}: Open {'BUY' if buy else 'SELL'}"
        else:
            return f"{symbol}: No signal"


def main():
    """
    Main function to run the automated trading bot.
    
    Execution flow:
    1. Initialize MT5 connection
    2. Display terminal and account information
    3. Run main loop for specified duration
    4. Check signals at regular intervals
    5. Process each symbol and execute trades
    6. Write data to CSV every 10 checks
    7. Clean shutdown and save final data
    """
    print("=" * 65)
    print(f"Strategy for {len(SYMBOLS)} currency pairs")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)
    
    # Initialize MT5
    if not mt5.initialize():
        print("MT5 initialization failed:", mt5.last_error())
        return
    
    # Display terminal info
    info = mt5.terminal_info()
    available = [s.name for s in mt5.symbols_get()]
    for symbol in SYMBOLS:
        if symbol not in available:
            print(f"DEBUG: {symbol} NOT in Market Watch!")
    
    # Create trading engine
    engine = TradingEngine()
    
    # Display account info
    account_info = engine.get_account_info()
    if account_info:
        print(f"Login: {account_info.login}, Server: {account_info.server}")
        print(f"Balance: {account_info.balance} USD, Equity: {account_info.equity} USD")
    print("-" * 66)
    
    # Main trading loop
    end_time = datetime.now() + timedelta(hours=RUN_DURATION_HOURS)
    last_status = datetime.now()
    
    while datetime.now() < end_time:
        try:
            current_time = datetime.now()
            
            # Status update every 5 minutes
            if (current_time - last_status).total_seconds() >= 300:
                print(f"[{current_time.strftime('%H:%M:%S')}] Strategy running...")
                last_status = current_time
            
            # Check if we should process signals
            should_check = current_time.second < 10 if CHECK_EVERY_MINUTE else \
                          (current_time.minute == 0 and current_time.second < 10)
            
            if should_check:
                engine.check_count += 1
                print(f"\n[{current_time.strftime('%H:%M:%S')}] Check #{engine.check_count}:")
                
                # Process all symbols
                for symbol in SYMBOLS:
                    decision = engine.process_symbol(symbol)
                    print(f"- {decision}")
                
                # Write data every 10 checks
                if engine.check_count % 10 == 0:
                    for symbol in SYMBOLS:
                        engine.write_data(symbol)
                    
                    # Update account info
                    account_info = engine.get_account_info()
                    if account_info:
                        print(f"Balance: {account_info.balance} USD, Equity: {account_info.equity} USD")
            
            time.sleep(LOOP_SLEEP_TIME)
            
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Error: {e}")
            time.sleep(LOOP_SLEEP_TIME)
    
    # Shutdown
    print("=" * 65)
    print(f"End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    for symbol in SYMBOLS:
        engine.write_data(symbol, force=True)
    mt5.shutdown()
    print("=" * 65)


if __name__ == "__main__":
    main()
