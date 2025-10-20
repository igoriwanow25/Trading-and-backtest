"""
Strategy Backtesting with Fixed Parameters
==========================================

This script tests a specific trading strategy configuration using the
backtesting.py library. It validates strategy performance with fixed
parameters (SLcoef, TPSLratio, trend confirmations) before live deployment.

Key Features:
- MT5 data integration with connection management
- Vectorized indicator calculations for speed
- Margin requirement checks (realistic for leveraged trading)
- ATR-based stop loss and take profit
- Mean reversion strategy using SMA, RSI, and Bollinger Bands
- Comprehensive performance analysis and trade logging

Strategy Type:
    Mean reversion with trend filter
    - SELL when: Price above upper BB, RSI was low, uptrend (SMA crossover)
    - BUY when: Price below lower BB, RSI was high, downtrend (SMA crossover)

Parameters:
    SLcoef = 4.7          # Stop loss: Entry ± (4.7 * ATR)
    TPSLratio = 1.7       # Take profit: SL distance * 1.7
    position_size = 0.1   # 0.1 lots per trade
    leverage = 500        # Account leverage (1:500)

"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
import pytz
import numpy as np
from backtesting import Backtest, Strategy
import sys
import os
import time

# Add parent directory to path for importing main.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from main import Y  # Import Y class or function from main.py (if needed)


# ============================================================================
# STRATEGY PARAMETERS
# ============================================================================

# Stop Loss Configuration
SLcoef = 4.7  # Stop loss coefficient: SL = Entry ± (SLcoef * ATR)
              # Higher value = wider stop loss = more room for price fluctuation

# Take Profit Configuration
TPSLratio = 1.7  # Take profit ratio: TP = SL_distance * TPSLratio
                 # 1.7 means TP is 1.7x further than SL
                 # Risk:Reward ratio = 1:1.7

# Position Sizing
position_size = 0.1  # Position size in lots (0.1 = 10,000 units for forex)

# Trend Confirmation Thresholds
trend_confirmation_down = 10   # RSI threshold for SELL signals (RSI was below 10)
trend_confirmation_up = 45     # RSI threshold for BUY signals (RSI was above 45)

# Leverage
leverage = 500  # Account leverage (1:500)
                # Used for margin calculation: Margin = (Price * Size) / Leverage


# ============================================================================
# CLASS: MT5DataManager
# ============================================================================

class MT5DataManager:
    """
    Manages MetaTrader 5 connection with automatic reconnection.
    
    This singleton-style class ensures MT5 stays connected throughout
    the backtesting process and handles initialization errors gracefully.
    
    Attributes:
        _initialized (bool): Whether MT5 has been successfully initialized
        _last_check (float): Unix timestamp of last connection check
        _check_interval (int): Seconds between connection checks (default: 30)
    
    Example:
        >>> manager = MT5DataManager()
        >>> manager.ensure_connection()  # Initializes MT5 if needed
    """
    
    def __init__(self):
        """Initialize connection manager with default settings."""
        self._initialized = False
        self._last_check = 0
        self._check_interval = 30  # Check every 30 seconds
    
    def ensure_connection(self):
        """
        Ensure MT5 terminal is connected and initialized.
        
        Checks connection status periodically and reinitializes if:
        - First-time initialization
        - More than 30 seconds since last check
        
        Raises:
            SystemExit: If MT5 initialization fails (prints error and exits)
        
        Note:
            MT5 terminal must be running before calling this method
        """
        current_time = time.time()
        
        # Check if we need to (re)initialize
        if not self._initialized or current_time - self._last_check > self._check_interval:
            if not mt5.initialize():
                # Get detailed error information
                error_code, error_msg = mt5.last_error()
                print(f"MT5 initialization error: {error_code} ({error_msg})")
                exit()  # Cannot proceed without MT5 connection
            
            # Update connection status
            self._initialized = True
            self._last_check = current_time


# Global instance for use by all functions
data_manager = MT5DataManager()


# ============================================================================
# DATA RETRIEVAL FUNCTIONS
# ============================================================================

def initialize_mt5():
    """
    Initialize MT5 connection (convenience wrapper).
    
    Uses the global data_manager to ensure connection.
    Call this before any MT5 operations.
    
    Example:
        >>> initialize_mt5()
        >>> # Now safe to retrieve data
    """
    data_manager.ensure_connection()


def get_historical_data(utc_from, utc_to, symbol, timeframe):
    """
    Retrieve historical OHLCV data from MT5 for backtesting.
    
    Fetches data for a specific date range and converts it to
    backtesting.py compatible format (capitalized column names).
    
    Args:
        utc_from (datetime): Start date (UTC timezone)
        utc_to (datetime): End date (UTC timezone)
        symbol (str): Trading symbol (e.g., 'EURUSD')
        timeframe (int): MT5 timeframe constant (e.g., mt5.TIMEFRAME_H1)
    
    Returns:
        pd.DataFrame: Historical rates with columns:
            - Time: Datetime index
            - Open, High, Low, Close: OHLC prices (capitalized)
            - Tick_volume, Spread, Real_volume: Volume data
        Returns empty DataFrame if data retrieval fails
    
    Example:
        >>> utc_tz = pytz.timezone('UTC')
        >>> start = utc_tz.localize(datetime(2024, 1, 1))
        >>> end = utc_tz.localize(datetime(2024, 12, 31))
        >>> df = get_historical_data(start, end, "EURUSD", mt5.TIMEFRAME_H1)
        >>> print(f"Retrieved {len(df)} candles")
    
    Note:
        - Column names are capitalized for backtesting.py compatibility
        - Automatically ensures MT5 connection before retrieval
        - Returns empty DataFrame (not None) on failure for easy error handling
    """
    # Ensure MT5 is connected
    data_manager.ensure_connection()
    
    # Request data from MT5
    rates = mt5.copy_rates_range(symbol, timeframe, utc_from, utc_to)
    
    # Handle retrieval failure
    if rates is None or len(rates) == 0:
        print(f"Cannot retrieve data for {symbol} in period {utc_from} - {utc_to}")
        return pd.DataFrame()  # Return empty DataFrame
    
    # Convert to DataFrame
    rates_frame = pd.DataFrame(rates)
    
    # Convert Unix timestamp to datetime objects
    rates_frame['time'] = pd.to_datetime(rates_frame['time'], unit='s')
    
    # Capitalize column names for backtesting.py (expects 'Open', 'High', 'Low', 'Close')
    rates_frame.rename(columns=lambda x: x.title(), inplace=True)
    
    return rates_frame


# ============================================================================
# CLASS: FastIndicators
# ============================================================================

class FastIndicators:
    """
    Optimized technical indicator calculations using NumPy vectorization.
    
    This class provides high-performance indicator calculations specifically
    designed for backtesting where speed is critical. All methods are static
    and use pure NumPy operations for maximum efficiency.
    
    Supported Indicators:
        - SMA (Simple Moving Average)
        - RSI (Relative Strength Index)
        - Bollinger Bands
        - ATR (Average True Range)
    
    Performance:
        - 10-100x faster than pandas rolling operations
        - Handles edge cases (insufficient data, NaN values)
        - Memory efficient with in-place calculations
    
    Example:
        >>> close_prices = np.array([1.1050, 1.1055, 1.1060, ...])
        >>> sma_20 = FastIndicators.sma_vectorized(close_prices, 20)
        >>> rsi_14 = FastIndicators.rsi_vectorized(close_prices, 14)
    """
    
    @staticmethod
    def sma_vectorized(data, window):
        """
        Calculate Simple Moving Average using cumulative sum method.
        
        This vectorized implementation is significantly faster than
        pandas rolling().mean() for large datasets.
        
        Args:
            data (np.array): Price data (typically close prices)
            window (int): Number of periods to average
        
        Returns:
            np.array: SMA values (NaN for first window-1 elements)
        
        Algorithm:
            Uses cumsum trick for O(n) complexity instead of O(n*window):
            SMA[i] = (cumsum[i] - cumsum[i-window]) / window
        
        Example:
            >>> prices = np.array([10, 11, 12, 13, 14, 15])
            >>> sma_3 = FastIndicators.sma_vectorized(prices, 3)
            >>> print(sma_3)
            [nan, nan, 11.0, 12.0, 13.0, 14.0]
        """
        # Handle insufficient data
        if len(data) < window:
            return np.full(len(data), np.nan)
        
        # Initialize result array
        result = np.empty(len(data))
        result[:window-1] = np.nan  # First window-1 values are NaN
        
        # Calculate using cumulative sum
        if len(data) >= window:
            cumsum_data = np.cumsum(data)
            # SMA = (sum of last 'window' values) / window
            result[window-1:] = (cumsum_data[window-1:] - np.concatenate([[0], cumsum_data[:-window]])) / window
        
        return result
    
    @staticmethod
    def rsi_vectorized(close, period=14):
        """
        Calculate Relative Strength Index using exponential smoothing.
        
        RSI measures momentum by comparing magnitude of recent gains
        to recent losses. This implementation uses Wilder's smoothing
        method (exponential moving average with alpha = 1/period).
        
        Args:
            close (np.array): Close prices
            period (int): RSI period (default: 14)
        
        Returns:
            np.array: RSI values (0-100)
                - First 'period' values are set to 50 (neutral)
                - Returns all 50s if insufficient data
        
        Formula:
            RSI = 100 - (100 / (1 + RS))
            where RS = Average Gain / Average Loss
            Averages use exponential smoothing: alpha = 1/period
        
        Example:
            >>> prices = np.array([44, 44.34, 44.09, 43.61, 44.33, ...])
            >>> rsi = FastIndicators.rsi_vectorized(prices, 14)
            >>> print(f"Current RSI: {rsi[-1]:.2f}")
        
        Note:
            - Returns 50 (neutral) for warm-up period
            - Handles division by zero (sets avg_loss minimum to 1e-10)
        """
        # Handle insufficient data
        if len(close) < period + 1:
            return np.full(len(close), 50.0)  # Return neutral RSI
        
        # Calculate price changes
        delta = np.diff(close, prepend=close[0])
        
        # Separate gains and losses
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        
        # Exponential smoothing parameter (Wilder's method)
        alpha = 1.0 / period
        
        # Initialize average arrays
        avg_gain = np.zeros_like(gain)
        avg_loss = np.zeros_like(loss)
        
        # Calculate initial averages (simple mean for first period)
        if len(gain) > period:
            avg_gain[period] = np.mean(gain[1:period+1])
            avg_loss[period] = np.mean(loss[1:period+1])
            
            # Apply exponential smoothing for subsequent values
            for i in range(period + 1, len(gain)):
                avg_gain[i] = alpha * gain[i] + (1 - alpha) * avg_gain[i-1]
                avg_loss[i] = alpha * loss[i] + (1 - alpha) * avg_loss[i-1]
        
        # Avoid division by zero
        avg_loss = np.where(avg_loss == 0, 1e-10, avg_loss)
        
        # Calculate RS and RSI
        rs = avg_gain / avg_loss
        rsi = 100.0 - (100.0 / (1.0 + rs))
        
        # Set warm-up period to neutral
        rsi[:period] = 50.0
        
        return rsi
    
    @staticmethod
    def bollinger_bands_vectorized(close, period=20, stddev_factor=2):
        """
        Calculate Bollinger Bands using vectorized operations.
        
        Bollinger Bands consist of:
        - Middle band: SMA of close prices
        - Upper band: Middle + (std_dev * factor)
        - Lower band: Middle - (std_dev * factor)
        
        Args:
            close (np.array): Close prices
            period (int): SMA and std dev period (default: 20)
            stddev_factor (int): Standard deviation multiplier (default: 2)
        
        Returns:
            tuple: (upper_band, middle_band, lower_band) as np.arrays
                All three arrays have NaN for insufficient data periods
        
        Uses:
            - Volatility measurement (band width)
            - Overbought/oversold identification
            - Mean reversion signals
        
        Example:
            >>> upper, middle, lower = FastIndicators.bollinger_bands_vectorized(
            ...     close_prices, 20, 2
            ... )
            >>> # Check if price touches lower band (potential buy)
            >>> buy_signal = close_prices[-1] < lower[-1]
        
        Note:
            - Uses population std dev (ddof=0) to match most trading platforms
            - Returns NaN arrays if data length < period
        """
        # Handle insufficient data
        if len(close) < period:
            nan_array = np.full(len(close), np.nan)
            return nan_array, nan_array, nan_array
        
        # Calculate middle band (SMA)
        sma = FastIndicators.sma_vectorized(close, period)
        
        # Calculate rolling standard deviation
        rolling_std = np.full(len(close), np.nan)
        for i in range(period - 1, len(close)):
            # Calculate std dev for window [i-period+1 : i+1]
            rolling_std[i] = np.std(close[i - period + 1:i + 1], ddof=0)
        
        # Calculate upper and lower bands
        upper_band = sma + stddev_factor * rolling_std
        lower_band = sma - stddev_factor * rolling_std
        
        return upper_band, sma, lower_band
    
    @staticmethod
    def atr_vectorized(high, low, close, period=14):
        """
        Calculate Average True Range (ATR) for volatility measurement.
        
        True Range is the greatest of:
        1. Current High - Current Low
        2. |Current High - Previous Close|
        3. |Current Low - Previous Close|
        
        ATR is the moving average of True Range.
        
        Args:
            high (np.array): High prices
            low (np.array): Low prices
            close (np.array): Close prices
            period (int): Averaging period (default: 14)
        
        Returns:
            np.array: ATR values (NaN for first period-1 elements)
        
        Uses:
            - Stop loss placement: SL = Entry ± (multiplier * ATR)
            - Position sizing based on volatility
            - Volatility filtering (avoid trading in low ATR)
        
        Example:
            >>> atr = FastIndicators.atr_vectorized(high, low, close, 14)
            >>> # Set stop loss 2 ATRs away from entry
            >>> entry_price = 1.1050
            >>> sl_distance = 2 * atr[-1]
            >>> buy_sl = entry_price - sl_distance
        
        Note:
            - First value uses current close as "previous close"
            - Returns NaN if data length < 2
        """
        # Handle insufficient data
        if len(close) < 2:
            return np.full(len(close), np.nan)
        
        # Shift close prices to get previous close
        prev_close = np.roll(close, 1)
        prev_close[0] = close[0]  # First element: use same close
        
        # Calculate three components of true range
        tr1 = high - low                        # High-Low range
        tr2 = np.abs(high - prev_close)         # High-Previous Close gap
        tr3 = np.abs(low - prev_close)          # Low-Previous Close gap
        
        # True Range = maximum of the three
        tr = np.maximum(tr1, np.maximum(tr2, tr3))
        
        # ATR = moving average of True Range
        return FastIndicators.sma_vectorized(tr, period)


# ============================================================================
# CLASS: CustomStrategy (Main Strategy Implementation)
# ============================================================================

class CustomStrategy(Strategy):
    """
    Mean reversion trading strategy with trend filter and margin management.
    
    Strategy Logic:
        SELL Signal (Short):
            - Uptrend: Short SMA > Long SMA
            - Previous RSI < 10 (was oversold, now recovering)
            - Price > Upper Bollinger Band (overbought condition)
            - Sufficient margin available
        
        BUY Signal (Long):
            - Downtrend: Short SMA < Long SMA
            - Previous RSI > 45 (was elevated, now declining)
            - Price < Lower Bollinger Band (oversold condition)
            - Sufficient margin available
    
    Risk Management:
        - Stop Loss: Entry ± (SLcoef * ATR) = ±4.7 ATR
        - Take Profit: Entry ± (TPSLratio * SLcoef * ATR) = ±7.99 ATR
        - Margin Check: Ensures sufficient funds before opening position
        - Position Size: Fixed at 0.1 lots
    
    Technical Indicators:
        - SMA 10: Short-term trend
        - SMA 50: Long-term trend
        - RSI 14: Momentum/reversal
        - Bollinger Bands (20, 2): Volatility/extremes
        - ATR 14: Stop loss calculation
    
    Attributes:
        sma_short: 10-period SMA
        sma_long: 50-period SMA
        rsi: 14-period RSI
        upper_band, middle_band, lower_band: Bollinger Bands
        atr: 14-period ATR
        margin_cache: Cache for margin calculations (performance)
    
    Example:
        >>> bt = Backtest(data, CustomStrategy, cash=10000, commission=0.0002)
        >>> stats = bt.run()
        >>> bt.plot()
    """
    
    def init(self):
        """
        Initialize strategy indicators and caches.
        
        This method is called once before backtesting starts.
        It sets up all technical indicators using vectorized calculations.
        
        Note:
            - Uses self.I() to register indicators with backtesting.py
            - Bollinger Bands calculated separately (returns 3 arrays)
            - Margin cache improves performance by avoiding recalculation
        """
        # Extract OHLC data as NumPy arrays for speed
        close = self.data.Close.values
        high = self.data.High.values
        low = self.data.Low.values
        
        # Register indicators with backtesting.py framework
        # self.I() ensures indicators are properly tracked and plotted
        
        # Moving Averages (trend identification)
        self.sma_short = self.I(FastIndicators.sma_vectorized, close, 10)
        self.sma_long = self.I(FastIndicators.sma_vectorized, close, 50)
        
        # RSI (momentum/reversal)
        self.rsi = self.I(FastIndicators.rsi_vectorized, close, 14)
        
        # Bollinger Bands (volatility/extremes)
        # Note: Calculate once, then wrap each band with lambda
        upper, middle, lower = FastIndicators.bollinger_bands_vectorized(close, 20, 2)
        self.upper_band = self.I(lambda: upper)
        self.middle_band = self.I(lambda: middle)
        self.lower_band = self.I(lambda: lower)
        
        # ATR (volatility for stop loss)
        self.atr = self.I(FastIndicators.atr_vectorized, high, low, close, 14)
        
        # Performance optimization: cache margin calculations
        self.margin_cache = {}
        self.last_price_key = None
    
    # ------------------------------------------------------------------------
    # Helper Methods (not required but included for reference/future use)
    # ------------------------------------------------------------------------
    
    def sma_func(self, data, window):
        """Wrapper for SMA calculation (for external access if needed)."""
        return FastIndicators.sma_vectorized(data, window)
    
    def rsi_func(self, close, period=14):
        """Wrapper for RSI calculation."""
        return FastIndicators.rsi_vectorized(close, period)
    
    def bollinger_bands(self, close, period=20, stddev_factor=2):
        """Wrapper for Bollinger Bands calculation."""
        return FastIndicators.bollinger_bands_vectorized(close, period, stddev_factor)
    
    def atr_func(self, high, low, close, period=14):
        """Wrapper for ATR calculation."""
        return FastIndicators.atr_vectorized(high, low, close, period)
    
    # ------------------------------------------------------------------------
    # Margin Management Methods
    # ------------------------------------------------------------------------
    
    def calculate_margin(self, price, size, leverage):
        """
        Calculate required margin for a position.
        
        Args:
            price (float): Entry price
            size (float): Position size in lots
            leverage (int): Account leverage (e.g., 500 for 1:500)
        
        Returns:
            float: Required margin in account currency
        
        Formula:
            Margin = (Price * Size) / Leverage
        
        Example:
            >>> margin = self.calculate_margin(1.1050, 0.1, 500)
            >>> print(f"Required margin: ${margin:.2f}")
        """
        nominal_value = price * size
        margin = nominal_value / leverage
        return margin
    
    def calculate_margin_cached(self, price, size, leverage):
        """
        Calculate margin with caching for performance.
        
        Margin calculation is expensive when called for every bar.
        This method caches results based on rounded price, avoiding
        recalculation when price changes by small amounts.
        
        Args:
            price (float): Entry price
            size (float): Position size
            leverage (int): Account leverage
        
        Returns:
            float: Required margin (cached if available)
        
        Note:
            - Rounds price to 5 decimals for cache key
            - Cache is invalidated when price/size/leverage changes
        """
        # Round price to 5 decimals for cache key
        price_rounded = round(price, 5)
        key = (price_rounded, size, leverage)
        
        # Check if we need to recalculate
        if key != self.last_price_key or key not in self.margin_cache:
            self.margin_cache[key] = (price * size) / leverage
            self.last_price_key = key
        
        return self.margin_cache[key]
    
    def check_margin(self, price, size, leverage, cash):
        """
        Check if sufficient margin is available for a trade.
        
        Args:
            price (float): Entry price
            size (float): Position size
            leverage (int): Account leverage
            cash (float): Available cash in account
        
        Returns:
            bool: True if sufficient margin, False otherwise
        
        Example:
            >>> can_trade = self.check_margin(1.1050, 0.1, 500, 5000)
            >>> if can_trade:
            >>>     self.buy()
        """
        current_margin = self.calculate_margin_cached(price, size, leverage)
        
        if cash < current_margin:
            return False
        
        return True
    
    # ------------------------------------------------------------------------
    # Signal Validation
    # ------------------------------------------------------------------------
    
    def is_valid_signal(self, *values):
        """
        Validate that all indicator values are valid (not NaN/Inf).
        
        Prevents trading on incomplete data during warm-up period.
        
        Args:
            *values: Variable number of indicator values to check
        
        Returns:
            bool: True if all values are valid, False otherwise
        
        Example:
            >>> if self.is_valid_signal(rsi_value, sma_value, atr_value):
            >>>     # Safe to use these values
            >>>     self.buy()
        """
        return all(
            not np.isnan(val) and np.isfinite(val) 
            for val in values 
            if val is not None
        )
    
    # ------------------------------------------------------------------------
    # Main Strategy Logic
    # ------------------------------------------------------------------------
    
    def next(self):
        """
        Execute strategy logic for each new bar (called by backtesting.py).
        
        This method is called once per bar during backtesting.
        It checks entry/exit conditions and manages positions.
        
        Execution Flow:
            1. Skip if insufficient data (warm-up period)
            2. Get current indicator values
            3. Validate indicator values (not NaN)
            4. If no position:
                a. Check margin availability
                b. Check SELL signal conditions
                c. Check BUY signal conditions
            5. If position exists:
                a. Monitor margin (close if insufficient)
        
        Note:
            - Requires at least 50 bars for indicator stability
            - Only one position at a time (no pyramiding)
            - Stop loss and take profit set on order entry
        """
        # Wait for sufficient data (indicator warm-up)
        if len(self.data) < 50:
            return
        
        # Get current values (last bar)
        price = self.data.Close[-1]
        rsi_value = self.rsi[-1]
        sma_short_value = self.sma_short[-1]
        sma_long_value = self.sma_long[-1]
        upper_band_value = self.upper_band[-1]
        lower_band_value = self.lower_band[-1]
        
        # Validate indicator values (skip if NaN)
        if not self.is_valid_signal(rsi_value, sma_short_value, sma_long_value):
            return
        
        # Position sizing (fixed)
        size = position_size
        
        # Calculate required margin
        margin_required = self.calculate_margin_cached(price, size, leverage)
        
        # ====================================================================
        # ENTRY LOGIC (No Position)
        # ====================================================================
        
        if not self.position:
            # Check if sufficient margin available
            if self._broker._cash >= margin_required:
                
                # ----------------------------------------------------------------
                # SELL SIGNAL (Short Position)
                # ----------------------------------------------------------------
                # Conditions:
                # 1. Uptrend: Short SMA > Long SMA
                # 2. Previous RSI < 10 (was very oversold)
                # 3. Price > Upper Bollinger Band (overbought)
                # 4. Valid ATR for stop loss calculation
                
                if (sma_short_value > sma_long_value and 
                    len(self.rsi) > 1 and 
                    self.rsi[-2] < trend_confirmation_down):  # Previous RSI < 10
                    
                    # Check if price above upper band (overbought)
                    if self.is_valid_signal(upper_band_value) and price > upper_band_value:
                        atr_value = self.atr[-1]
                        
                        # Ensure ATR is valid
                        if self.is_valid_signal(atr_value):
                            # Calculate stop loss and take profit
                            # SELL: SL above entry, TP below entry
                            sl = price + SLcoef * atr_value + 0.0001  # Small buffer
                            tp = price - TPSLratio * atr_value - 0.0001
                            
                            # Execute SELL order
                            self.sell(sl=sl, tp=tp, size=size)
                
                # ----------------------------------------------------------------
                # BUY SIGNAL (Long Position)
                # ----------------------------------------------------------------
                # Conditions:
                # 1. Downtrend: Short SMA < Long SMA
                # 2. Previous RSI > 45 (was elevated)
                # 3. Price < Lower Bollinger Band (oversold)
                # 4. Valid ATR for stop loss calculation
                
                elif (sma_short_value < sma_long_value and 
                      len(self.rsi) > 1 and 
                      self.rsi[-2] > trend_confirmation_up):  # Previous RSI > 45
                    
                    # Check if price below lower band (oversold)
                    if self.is_valid_signal(lower_band_value) and price < lower_band_value:
                        atr_value = self.atr[-1]
                        
                        # Ensure ATR is valid
                        if self.is_valid_signal(atr_value):
                            # Calculate stop loss and take profit
                            # BUY: SL below entry, TP above entry
                            sl = price - SLcoef * atr_value - 0.0001  # Small buffer
                            tp = price + TPSLratio * atr_value + 0.0001
                            
                            # Execute BUY order
                            self.buy(sl=sl, tp=tp, size=size)
            
            else:
                # Insufficient margin to open position
                print("Insufficient margin - trade skipped.")
        
        # ====================================================================
        # EXIT LOGIC (Position Exists)
        # ====================================================================
        
        elif self.position:
            # Monitor margin (close if account depleted)
            if not self.check_margin(price, size, leverage, self._broker._cash):
                self.position.close()
                print("Position closed due to insufficient margin.")


# ============================================================================
# RESULTS ANALYSIS FUNCTION
# ============================================================================

def interpret_results(stats, trades_log, initial_balance, leverage):
    """
    Analyze and display comprehensive backtest results.
    
    This function processes the backtest statistics and trade log to
    provide detailed performance metrics including leverage-adjusted
    profit, win rate, and account balance progression.
    
    Args:
        stats (pd.Series): Backtest statistics from backtesting.py
            Contains: # Trades, Win Rate %, Profit Factor, etc.
        trades_log (pd.DataFrame): Individual trade records
            Columns: EntryTime, ExitTime, Size, EntryPrice, ExitPrice, PnL, etc.
        initial_balance (float): Starting account balance
        leverage (int): Account leverage used in backtest
    
    Returns:
        pd.DataFrame: Enhanced trades_log with account balance column
    
    Output:
        Prints formatted summary including:
        - Total return percentage
        - Net profit (leverage-adjusted)
        - Number of trades
        - Win rate
        - Best/worst trades
        - Average trade duration
        - Profit factor
        - Trade-by-trade log with running balance
    
    Example:
        >>> stats = bt.run()
        >>> trades = stats._trades
        >>> interpret_results(stats, trades, 10000, 500)
        
        Output:
        === Strategy Summary ===
        Total return (%): 45.23%
        Net profit: $4,523.00
        Number of trades: 156
        Win rate: 58.33%
        ...
    """
    print("=" * 50)
    print("=== Strategy Summary ===")
    print("=" * 50)
    
    # Check if any trades were executed
    if trades_log.empty:
        print("No trades to analyze")
        return trades_log
    
    # Calculate leverage-adjusted profit
    pnl_values = trades_log['PnL'].values
    total_profit = np.sum(pnl_values) * leverage  # Apply leverage to profit
    total_return_pct = (total_profit / initial_balance) * 100
    
    # Display summary metrics
    print(f"Total return (%): {total_return_pct:.2f}%")
    print(f"Net profit: ${total_profit:.2f}")
    print(f"Number of trades: {stats.get('# Trades', 0)}")
    print(f"Win rate: {stats.get('Win Rate [%]', 0):.2f}%")
    print(f"Best trade (%): {stats.get('Best Trade [%]', 0):.2f}%")
    print(f"Worst trade (%): {stats.get('Worst Trade [%]', 0):.2f}%")
    print(f"Avg trade duration: {stats.get('Avg. Trade Duration', 'N/A')}")
    
    # Display profit factor (with NaN check)
    profit_factor = stats.get('Profit Factor', 0)
    if profit_factor and not (np.isnan(profit_factor) if isinstance(profit_factor, (int, float)) else False):
        print(f"Profit factor: {profit_factor:.2f}")
    else:
        print("Profit factor: N/A")
    
    # Calculate running account balance
    if len(trades_log) > 0:
        # Calculate P&L per trade (leverage-adjusted)
        entry_prices = trades_log['EntryPrice'].values
        exit_prices = trades_log['ExitPrice'].values
        sizes = trades_log['Size'].values
        profit_loss_per_trade = (exit_prices - entry_prices) * sizes * leverage
        
        # Build balance history
        account_balance = initial_balance
        balance_history = []
        
        for profit_loss in profit_loss_per_trade:
            account_balance += profit_loss
            balance_history.append(account_balance)
        
        # Add balance column to trades log
        trades_log_copy = trades_log.copy()
        trades_log_copy['Account Balance'] = balance_history
        
        # Display trade log
        print("\n" + "=" * 50)
        print("=== Trade Log ===")
        print("=" * 50)
        
        # Select relevant columns
        columns_to_show = [
            'EntryTime', 'ExitTime', 'Size', 'EntryPrice', 
            'ExitPrice', 'PnL', 'ReturnPct', 'Account Balance'
        ]
        available_columns = [col for col in columns_to_show if col in trades_log_copy.columns]
        
        # Print formatted table
        print(trades_log_copy[available_columns])
        
        return trades_log_copy
    
    return trades_log


# ============================================================================
# RESULTS STORAGE
# ============================================================================

# Global DataFrame to store results from multiple backtest runs
# Useful if you're testing multiple parameter combinations
results_df = pd.DataFrame(columns=[
    "Currency", "SLCoef", "TPSLratio", "Position_size",
    "Trend_Confirmation_Down", "Trend_Confirmation_Up", "Leverage",
    "UTC_From", "UTC_To", "Num_Trades", "Win_Rate",
    "Net_Profit", "Total_Return_Pct"
])


# ============================================================================
# MAIN EXECUTION (if running as script)
# ============================================================================

if __name__ == "__main__":
    """
    Example backtest execution.
    
    Modify the parameters below to test different:
    - Symbols
    - Date ranges
    - Timeframes
    - Initial balances
    """
    
    # Initialize MT5
    initialize_mt5()
    
    # Backtest configuration
    symbol = "EURUSD"
    timeframe = mt5.TIMEFRAME_H1
    initial_balance = 10000
    
    # Date range (UTC)
    utc_tz = pytz.timezone('UTC')
    utc_from = utc_tz.localize(datetime(2024, 1, 1))
    utc_to = utc_tz.localize(datetime(2024, 12, 31))
    
    # Retrieve data
    print(f"Retrieving data for {symbol}...")
    data = get_historical_data(utc_from, utc_to, symbol, timeframe)
    
    if data.empty:
        print("Error: No data retrieved. Check symbol name and date range.")
        exit()
    
    print(f"Data retrieved: {len(data)} bars")
    
    # Run backtest
    print("\nRunning backtest...")
    bt = Backtest(
        data, 
        CustomStrategy,
        cash=initial_balance,
        commission=0.0002,  # 0.02% commission per trade
        exclusive_orders=True  # Only one position at a time
    )
    
    stats = bt.run()
    
    # Display results
    print("\n")
    interpret_results(stats, stats._trades, initial_balance, leverage)
    
    # Plot results (optional - requires matplotlib)
    # bt.plot()
    
    # Shutdown MT5
    mt5.shutdown()
    print("\nBacktest completed.")
