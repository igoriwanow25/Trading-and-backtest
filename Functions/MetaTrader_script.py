"""
MT5 Utility Functions and Connection Management Module
======================================================

This module provides comprehensive utilities for MetaTrader 5 integration including:
- Connection management with automatic reconnection
- Symbol and tick data caching for performance
- Incremental indicator calculations
- Order execution and position management
- Technical indicator calculations (SMA, EMA, RSI, MACD, BB, ATR, Stochastic)
- Multi-indicator trading strategy implementation

Dependencies:
    - MetaTrader5: Official MT5 Python API
    - pandas: Data manipulation and analysis
    - numpy: Numerical computations
"""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
import time


# ============================================================================
# CONFIGURATION - Timeframe Mapping
# ============================================================================

# Maps human-readable timeframe names to MT5 constants and minute values
# Used for strategy timing and data retrieval
timeframes_mapping = {
    "1-minute": [mt5.TIMEFRAME_M1, 1],
    "2-minutes": [mt5.TIMEFRAME_M2, 2],
    "3-minutes": [mt5.TIMEFRAME_M3, 3],
    "4-minutes": [mt5.TIMEFRAME_M4, 4],
    "5-minutes": [mt5.TIMEFRAME_M5, 5],
    "6-minutes": [mt5.TIMEFRAME_M6, 6],
    "10-minutes": [mt5.TIMEFRAME_M10, 10],
    "12-minutes": [mt5.TIMEFRAME_M12, 12],
    "15-minutes": [mt5.TIMEFRAME_M15, 15],
    "30-minutes": [mt5.TIMEFRAME_M30, 30],
    "1-hour": [mt5.TIMEFRAME_H1, 60],
    "2-hours": [mt5.TIMEFRAME_H2, 120],
    "3-hours": [mt5.TIMEFRAME_H3, 180],
    "4-hours": [mt5.TIMEFRAME_H4, 240],
    "6-hours": [mt5.TIMEFRAME_H6, 360],
    "8-hours": [mt5.TIMEFRAME_H8, 420],
    "12-hours": [mt5.TIMEFRAME_H12, 720],
    "1-day": [mt5.TIMEFRAME_D1, 1440]
}


# ============================================================================
# CLASS: MT5ConnectionManager
# ============================================================================

class MT5ConnectionManager:
    """
    Manages MT5 terminal connection with automatic reconnection.
    
    This class ensures MT5 stays connected and handles initialization errors.
    It checks connection status periodically and reinitializes if needed.
    
    Attributes:
        _initialized (bool): Whether MT5 has been initialized
        _last_check (float): Unix timestamp of last connection check
        _check_interval (int): Seconds between connection checks (default: 30)
    
    Example:
        >>> manager = MT5ConnectionManager()
        >>> manager.ensure_connection()
        True
    """
    
    def __init__(self):
        """Initialize connection manager with default settings."""
        self._initialized = False
        self._last_check = 0
        self._check_interval = 30  # Check connection every 30 seconds
    
    def ensure_connection(self):
        """
        Ensure MT5 terminal is connected and initialized.
        
        Checks if initialization is needed based on:
        - First-time initialization (_initialized == False)
        - Time since last check exceeds _check_interval
        
        Returns:
            bool: True if connection is established
        
        Raises:
            Exception: If MT5 initialization fails with error code and message
        
        Note:
            MT5 terminal must be running before calling this method
        """
        current_time = time.time()
        
        # Check if we need to (re)initialize
        if not self._initialized or current_time - self._last_check > self._check_interval:
            if not mt5.initialize():
                error_code, error_msg = mt5.last_error()
                raise Exception(f"MT5 initialization failed: {error_code} ({error_msg})")
            
            # Update connection status
            self._initialized = True
            self._last_check = current_time
        
        return True


# ============================================================================
# CLASS: SymbolCache
# ============================================================================

class SymbolCache:
    """
    Caches symbol information and tick data to reduce MT5 API calls.
    
    This class improves performance by storing frequently accessed data
    and only refreshing it when cache expires.
    
    Attributes:
        _cache (dict): Stores symbol info with timestamps
        _tick_cache (dict): Stores tick data with timestamps
        _cache_timeout (int): Cache expiration time in seconds
    
    Cache Structure:
        _cache[symbol] = {
            'info': mt5.SymbolInfo object,
            'timestamp': unix_timestamp
        }
    
    Example:
        >>> cache = SymbolCache()
        >>> info = cache.get_symbol_info("EURUSD")
        >>> print(info.spread)
    """
    
    def __init__(self):
        """Initialize empty caches with 60-second timeout."""
        self._cache = {}
        self._tick_cache = {}
        self._cache_timeout = 60  # Symbol info cache: 60 seconds
    
    def get_symbol_info(self, symbol):
        """
        Get symbol information with caching.
        
        Returns cached data if available and not expired,
        otherwise fetches fresh data from MT5.
        
        Args:
            symbol (str): Trading symbol (e.g., 'EURUSD')
        
        Returns:
            SymbolInfo: MT5 symbol information object containing:
                - spread, point, digits
                - trade_contract_size, volume_min, volume_max
                - and other symbol properties
        
        Note:
            Cache expires after 60 seconds (_cache_timeout)
        """
        current_time = time.time()
        
        # Check if cache needs refresh
        if (symbol not in self._cache or
            current_time - self._cache[symbol]['timestamp'] > self._cache_timeout):
            
            # Fetch and cache new data
            self._cache[symbol] = {
                'info': mt5.symbol_info(symbol),
                'timestamp': current_time
            }
        
        return self._cache[symbol]['info']
    
    def get_tick_info(self, symbol):
        """
        Get current tick (price quote) data with caching.
        
        Tick data is cached for only 5 seconds due to frequent price changes.
        
        Args:
            symbol (str): Trading symbol (e.g., 'EURUSD')
        
        Returns:
            Tick: MT5 tick object containing:
                - time: Tick timestamp
                - bid: Current bid price
                - ask: Current ask price
                - last: Last trade price
                - volume: Tick volume
        
        Note:
            Cache expires after 5 seconds (shorter than symbol info)
        """
        current_time = time.time()
        
        # Tick cache expires faster (5 seconds) due to price volatility
        if (symbol not in self._tick_cache or
            current_time - self._tick_cache[symbol]['timestamp'] > 5):
            
            self._tick_cache[symbol] = {
                'tick': mt5.symbol_info_tick(symbol),
                'timestamp': current_time
            }
        
        return self._tick_cache[symbol]['tick']


# ============================================================================
# CLASS: IncrementalIndicators
# ============================================================================

class IncrementalIndicators:
    """
    Efficient indicator calculation engine with data buffering.
    
    This class maintains historical data buffers per symbol and calculates
    indicators incrementally, avoiding full recalculation on each update.
    
    Attributes:
        data_buffer (dict): Stores historical OHLC data per symbol
        indicator_cache (dict): Reserved for future caching enhancements
    
    Supported Indicators:
        - SMA (Simple Moving Average)
        - RSI (Relative Strength Index)
        - ATR (Average True Range)
    
    Example:
        >>> engine = IncrementalIndicators()
        >>> periods = {'sma_20': 20, 'rsi': 14, 'atr': 14}
        >>> indicators = engine.get_indicators("EURUSD", new_rates, periods)
    """
    
    def __init__(self):
        """Initialize empty data buffers and caches."""
        self.data_buffer = {}
        self.indicator_cache = {}
    
    def get_indicators(self, symbol, new_rates, periods):
        """
        Calculate indicators for new rate data using buffered history.
        
        Maintains a rolling buffer of historical data (2x longest period)
        to ensure accurate indicator calculations.
        
        Args:
            symbol (str): Trading symbol
            new_rates (list/array): New OHLC rate data from MT5
            periods (dict): Indicator names and their periods
                Example: {'sma_20': 20, 'sma_50': 50, 'rsi': 14}
        
        Returns:
            dict: Calculated indicators as pandas Series
                Keys match period dict keys (e.g., 'sma_20', 'rsi')
        
        Note:
            Buffer size is automatically adjusted to 2x longest period
            to maintain calculation accuracy
        """
        # Initialize buffer for new symbol
        if symbol not in self.data_buffer:
            self.data_buffer[symbol] = pd.DataFrame()
        
        # Append new data to buffer
        new_data = pd.DataFrame(new_rates)
        self.data_buffer[symbol] = pd.concat(
            [self.data_buffer[symbol], new_data]
        ).tail(max(periods.values()) * 2)  # Keep 2x longest period
        
        data = self.data_buffer[symbol]
        return self._calculate_all_indicators(data, periods)
    
    def _calculate_all_indicators(self, data, periods):
        """
        Internal method to calculate all requested indicators.
        
        Routes calculation to appropriate helper methods based on
        indicator name in periods dictionary.
        
        Args:
            data (pd.DataFrame): OHLC data with columns [open, high, low, close]
            periods (dict): Indicator specifications
        
        Returns:
            dict: Calculated indicator values
        """
        indicators = {}
        close_prices = data['close']
        
        # Calculate each requested indicator
        for name, period in periods.items():
            if 'sma' in name:
                # Simple Moving Average
                indicators[name] = close_prices.rolling(
                    window=period, min_periods=1
                ).mean()
            
            elif name == 'rsi':
                # Relative Strength Index
                indicators[name] = self._calculate_rsi_fast(close_prices, period)
            
            elif name == 'atr':
                # Average True Range
                indicators[name] = self._calculate_atr_fast(data, period)
        
        return indicators
    
    def _calculate_rsi_fast(self, prices, period=14):
        """
        Calculate RSI using exponential moving average (faster method).
        
        Uses EWM (Exponential Weighted Moving) for smoothing gains/losses
        instead of simple moving average for better performance.
        
        Args:
            prices (pd.Series): Close prices
            period (int): RSI period (typically 14)
        
        Returns:
            pd.Series: RSI values (0-100)
        
        Formula:
            RSI = 100 - (100 / (1 + RS))
            where RS = Average Gain / Average Loss
        
        Note:
            Uses exponential smoothing with alpha = 1/period
        """
        # Calculate price changes
        delta = prices.diff()
        
        # Separate gains and losses
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        # Exponential smoothing parameter
        alpha = 1.0 / period
        
        # Calculate exponentially weighted averages
        avg_gain = gain.ewm(alpha=alpha, adjust=False).mean()
        avg_loss = loss.ewm(alpha=alpha, adjust=False).mean()
        
        # Calculate relative strength (avoid division by zero)
        rs = avg_gain / avg_loss.replace(0, np.finfo(float).eps)
        
        # Calculate RSI
        return 100 - (100 / (1 + rs))
    
    def _calculate_atr_fast(self, data, period=14):
        """
        Calculate Average True Range (ATR) for volatility measurement.
        
        Args:
            data (pd.DataFrame): OHLC data
            period (int): ATR period (typically 14)
        
        Returns:
            pd.Series: ATR values
        
        Formula:
            True Range = max(high - low, |high - prev_close|, |low - prev_close|)
            ATR = Moving Average of True Range over period
        
        Note:
            ATR is used for stop-loss placement and position sizing
        """
        # Calculate three components of true range
        high_low = data['high'] - data['low']
        high_close = np.abs(data['high'] - data['close'].shift())
        low_close = np.abs(data['low'] - data['close'].shift())
        
        # True range is the maximum of the three
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        
        # ATR is the rolling average of true range
        return true_range.rolling(window=period, min_periods=1).mean()


# ============================================================================
# GLOBAL INSTANCES - Singleton Pattern
# ============================================================================

# These global instances are shared across the module to avoid
# multiple initializations and maintain state

mt5_manager = MT5ConnectionManager()
symbol_cache = SymbolCache()
indicator_engine = IncrementalIndicators()


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_verification_time(timeframe: int):
    """
    Generate list of valid trading times for a given timeframe.
    
    Creates timestamps at regular intervals throughout a trading day
    to verify when strategy should execute.
    
    Args:
        timeframe (int): Timeframe in minutes (e.g., 1, 5, 15, 60)
    
    Returns:
        list: List of time strings in "HH:MM:SS" format
    
    Example:
        >>> times = get_verification_time(60)  # 1-hour timeframe
        >>> print(times)
        ['00:00:00', '01:00:00', '02:00:00', ...]
    
    Note:
        Uses a full day (2021-01-01) as template for time generation
    """
    # Start and end of trading day
    start_time = datetime(year=2021, month=1, day=1, hour=0, minute=0)
    end_time = datetime(year=2021, month=1, day=1, hour=23, minute=59, second=59)
    
    # Initialize with start time
    time_list = [start_time.strftime("%H:%M:%S")]
    current_time = start_time
    
    # Generate times at timeframe intervals
    while current_time <= end_time:
        current_time += timedelta(minutes=timeframe)
        time_list.append(current_time.strftime("%H:%M:%S"))
    
    # Remove last element (exceeds end_time)
    del time_list[-1]
    
    return time_list


def get_rates(symbol, number_of_data=10000, timeframe=mt5.TIMEFRAME_D1):
    """
    Retrieve historical rate data from MT5.
    
    Fetches OHLCV (Open, High, Low, Close, Volume) data for analysis
    and indicator calculations.
    
    Args:
        symbol (str): Trading symbol (e.g., 'EURUSD')
        number_of_data (int): Number of candles to retrieve (default: 10000)
        timeframe (int): MT5 timeframe constant (default: D1)
    
    Returns:
        pd.DataFrame: Historical rates with datetime index
            Columns: [open, high, low, close, tick_volume, spread, real_volume]
    
    Example:
        >>> df = get_rates("EURUSD", 1000, mt5.TIMEFRAME_H1)
        >>> print(df.tail())
    
    Note:
        - Ensures MT5 connection before data retrieval
        - Converts Unix timestamps to datetime objects
        - Sets time column as DataFrame index
    """
    # Ensure MT5 is connected
    mt5_manager.ensure_connection()
    
    # Request data from current time backwards
    from_date = datetime.now()
    rates = mt5.copy_rates_from(symbol, timeframe, from_date, number_of_data)
    
    # Convert to DataFrame
    df_rates = pd.DataFrame(rates)
    
    # Convert Unix timestamp to datetime and set as index
    df_rates["time"] = pd.to_datetime(df_rates["time"], unit="s")
    df_rates = df_rates.set_index("time")
    
    return df_rates


def find_filling_mode(symbol):
    """
    Determine the correct order filling mode for a symbol.
    
    MT5 brokers use different filling modes:
    - FOK (Fill or Kill): 0
    - IOC (Immediate or Cancel): 1
    - Return: 2
    
    This function tests which mode the broker accepts.
    
    Args:
        symbol (str): Trading symbol
    
    Returns:
        int: Filling mode (0, 1, or 2)
    
    Note:
        Uses order_check to test without placing actual orders
    """
    # Get symbol and price information
    symbol_info = symbol_cache.get_symbol_info(symbol)
    tick_info = symbol_cache.get_tick_info(symbol)
    
    # Test filling modes 0 and 1
    for i in range(2):
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": symbol_info.volume_min,
            "type": mt5.ORDER_TYPE_BUY,
            "price": tick_info.ask,
            "type_filling": i,
            "type_time": mt5.ORDER_TIME_GTC
        }
        
        # Check if this filling mode is accepted
        result = mt5.order_check(request)
        if result.comment == "Done":
            break
    
    return i


def try_initialize_mt5(retries=3, pause=2):
    """
    Attempt MT5 initialization with retry logic.
    
    Useful for handling temporary connection issues or
    terminal startup delays.
    
    Args:
        retries (int): Number of initialization attempts (default: 3)
        pause (int): Seconds to wait between retries (default: 2)
    
    Returns:
        bool: True if initialization succeeded, False otherwise
    
    Note:
        Error code -10004 indicates terminal is starting up,
        which is retryable. Other errors abort immediately.
    
    Example:
        >>> if try_initialize_mt5(retries=5, pause=3):
        >>>     print("MT5 connected successfully")
    """
    for i in range(retries):
        if mt5.initialize():
            return True
        else:
            error_code, error_msg = mt5.last_error()
            print(f"Attempt {i+1}/{retries}: MT5 init error -> {error_code} ({error_msg})")
            
            # Error -10004: Terminal is starting, wait and retry
            if error_code == -10004:
                time.sleep(pause)
                continue
            else:
                # Other errors are fatal
                return False
    
    return False


# ============================================================================
# ORDER EXECUTION FUNCTIONS
# ============================================================================

def send_order(symbol, lot, buy, sell, id_position=None, sl=None, tp=None, comment="", magic=0):
    """
    Execute trading orders (open/close positions) on MT5.
    
    This function handles four scenarios:
    1. Open new BUY position (buy=True, id_position=None)
    2. Open new SELL position (sell=True, id_position=None)
    3. Close BUY position (buy=True, id_position=set)
    4. Close SELL position (sell=True, id_position=set)
    
    Args:
        symbol (str): Trading symbol
        lot (float): Position size (e.g., 0.1, 1.0)
        buy (bool): True for buy orders
        sell (bool): True for sell orders
        id_position (int, optional): Position ticket to close. None for new orders.
        sl (float, optional): Stop loss price. Auto-calculated if None.
        tp (float, optional): Take profit price. Auto-calculated if None.
        comment (str): Order comment for identification
        magic (int): Magic number to group orders (default: 0)
    
    Returns:
        OrderSendResult: MT5 order result object with:
            - order: Order ticket number
            - retcode: Return code (0 = success)
            - comment: Result description
            - request: Original request parameters
    
    Example:
        >>> # Open new buy position
        >>> result = send_order("EURUSD", 0.1, buy=True, sell=False, 
        ...                     sl=1.0950, tp=1.1050, magic=12345)
        >>> print(result.comment)
        'Request executed'
        
        >>> # Close position
        >>> result = send_order("EURUSD", 0.1, buy=True, sell=False,
        ...                     id_position=123456789, magic=12345)
    
    Note:
        - Automatically determines correct filling mode
        - Ensures symbol is visible in Market Watch
        - Uses Ask price for BUY, Bid price for SELL
        - Default SL/TP: ±50/100 pips (if not specified)
    """
    # Ensure MT5 connection
    mt5_manager.ensure_connection()
    
    # Get symbol information
    symbol_info = symbol_cache.get_symbol_info(symbol)
    if symbol_info is None:
        print(f"Symbol {symbol} unavailable.")
        return None
    
    # Ensure symbol is visible in Market Watch
    if not symbol_info.visible:
        if not mt5.symbol_select(symbol, True):
            print(f"Symbol {symbol} cannot be selected.")
            return None
    
    # Determine correct filling mode
    filling_type = find_filling_mode(symbol)
    
    # Get current price quotes
    tick_info = symbol_cache.get_tick_info(symbol)
    
    # -----------------------------------------------------------------------
    # SCENARIO 1: Open new BUY position
    # -----------------------------------------------------------------------
    if buy and id_position is None:
        # Set default SL/TP if not provided
        if sl is None:
            sl = tick_info.ask - 0.05  # 50 pips below
        if tp is None:
            tp = tick_info.ask + 0.10  # 100 pips above
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": mt5.ORDER_TYPE_BUY,
            "price": tick_info.ask,
            "sl": sl,
            "tp": tp,
            "deviation": 10,          # Max price deviation in points
            "magic": magic,
            "comment": comment,
            "type_filling": filling_type,
            "type_time": mt5.ORDER_TIME_GTC  # Good Till Cancelled
        }
        
        result = mt5.order_send(request)
        print(f"[OPEN BUY] Ask={tick_info.ask}, SL={sl}, TP={tp}, result={result.comment}")
        return result
    
    # -----------------------------------------------------------------------
    # SCENARIO 2: Open new SELL position
    # -----------------------------------------------------------------------
    if sell and id_position is None:
        # Set default SL/TP if not provided
        if sl is None:
            sl = tick_info.bid + 0.05  # 50 pips above
        if tp is None:
            tp = tick_info.bid - 0.10  # 100 pips below
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": mt5.ORDER_TYPE_SELL,
            "price": tick_info.bid,
            "sl": sl,
            "tp": tp,
            "deviation": 10,
            "magic": magic,
            "comment": comment,
            "type_filling": filling_type,
            "type_time": mt5.ORDER_TIME_GTC
        }
        
        result = mt5.order_send(request)
        print(f"[OPEN SELL] Bid={tick_info.bid}, SL={sl}, TP={tp}, result={result.comment}")
        return result
    
    # -----------------------------------------------------------------------
    # SCENARIO 3: Close existing BUY position (sell to close)
    # -----------------------------------------------------------------------
    if buy and id_position is not None:
        request = {
            "position": id_position,      # Position ticket to close
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": mt5.ORDER_TYPE_SELL,  # Opposite type to close
            "price": tick_info.bid,
            "deviation": 10,
            "magic": magic,
            "comment": comment,
            "type_filling": filling_type,
            "type_time": mt5.ORDER_TIME_GTC
        }
        
        result = mt5.order_send(request)
        print(f"[CLOSE BUY] position={id_position}, result={result.comment}")
        return result
    
    # -----------------------------------------------------------------------
    # SCENARIO 4: Close existing SELL position (buy to close)
    # -----------------------------------------------------------------------
    if sell and id_position is not None:
        request = {
            "position": id_position,
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": mt5.ORDER_TYPE_BUY,   # Opposite type to close
            "price": tick_info.ask,
            "deviation": 10,
            "magic": magic,
            "comment": comment,
            "type_filling": filling_type,
            "type_time": mt5.ORDER_TIME_GTC
        }
        
        result = mt5.order_send(request)
        print(f"[CLOSE SELL] position={id_position}, result={result.comment}")
        return result
    
    # No valid scenario matched
    return None


def resume():
    """
    Get summary of all open positions.
    
    Retrieves and formats all currently open positions with
    calculated profit percentages.
    
    Returns:
        pd.DataFrame: Open positions with columns:
            - ticket: Position ID
            - position: Type (0=BUY, 1=SELL)
            - symbol: Trading symbol
            - volume: Position size
            - magic: Magic number
            - profit: Current profit/loss in account currency
            - price: Entry price
            - tp: Take profit level
            - sl: Stop loss level
            - trade_size: Contract size
            - profit %: Profit as percentage of position value
    
    Example:
        >>> positions = resume()
        >>> if not positions.empty:
        >>>     print(f"Total positions: {len(positions)}")
        >>>     print(f"Total profit: {positions['profit'].sum()}")
    
    Note:
        Returns empty DataFrame if no positions are open
    """
    # Get all open positions from MT5
    positions_list = mt5.positions_get()
    
    if not positions_list:
        return pd.DataFrame()
    
    # Extract position data
    data_rows = [
        {
            'ticket': pos.ticket,
            'position': pos.type,         # 0=BUY, 1=SELL
            'symbol': pos.symbol,
            'volume': pos.volume,
            'magic': pos.magic,
            'profit': pos.profit,
            'price': pos.price_open,
            'tp': pos.tp,
            'sl': pos.sl,
            'trade_size': mt5.symbol_info(pos.symbol).trade_contract_size
        }
        for pos in positions_list
    ]
    
    summary = pd.DataFrame(data_rows)
    
    # Calculate profit percentage (handle division by zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        summary["profit %"] = summary.profit / (
            summary.price * summary.trade_size * summary.volume
        )
        summary["profit %"] = summary["profit %"].fillna(0)
    
    return summary


def run(symbol, buy, sell, lot, sl=None, tp=None, comment="", magic=23400):
    """
    Main trading execution function with position management logic.
    
    This function orchestrates the complete trading workflow:
    1. Check current positions
    2. Determine action based on signals and existing positions
    3. Execute orders (open new, close existing, or hold)
    
    Trading Logic:
        - If position exists and signal is opposite: close position
        - If no position and signal exists: open new position
        - If position matches signal: hold
        - If no signal: do nothing
    
    Args:
        symbol (str): Trading symbol
        buy (bool): Buy signal
        sell (bool): Sell signal
        lot (float): Position size
        sl (float, optional): Stop loss price
        tp (float, optional): Take profit price
        comment (str): Order comment
        magic (int): Magic number (default: 23400)
    
    Example:
        >>> # Buy signal with SL/TP
        >>> run("EURUSD", buy=True, sell=False, lot=0.1,
        ...     sl=1.0950, tp=1.1050, magic=12345)
        
        >>> # Close signal (opposite of current position)
        >>> run("EURUSD", buy=False, sell=False, lot=0.1, magic=12345)
    
    Note:
        - Prints detailed execution logs
        - Checks account balance before/after trades
        - Only trades if signal is present (buy or sell)
    """
    # Ensure MT5 connection
    mt5_manager.ensure_connection()
    
    # Print header
    print("------------------------------------------------------------------")
    print("Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "\tSYMBOL:", symbol)
    
    # Get current positions
    orders = resume()
    print(f"BUY: {buy}\t SELL: {sell}")
    
    # No signal? Do nothing
    if not buy and not sell:
        print("No action signal. Holding.")
        print("------------------------------------------------------------------")
        return
    
    # Check if we have an existing position for this symbol/magic
    try:
        pos_df = orders[(orders["symbol"] == symbol) & (orders["magic"] == magic)]
        if len(pos_df) > 0:
            position = pos_df["position"].iloc[0]  # 0=BUY, 1=SELL
            identifier = pos_df["ticket"].iloc[0]
        else:
            position = None
            identifier = None
    except:
        position = None
        identifier = None
    
    # -----------------------------------------------------------------------
    # Position Management Logic
    # -----------------------------------------------------------------------
    
    if position is not None:
        print(f"POSITION: {position} \tID: {identifier}")
        
        # Existing BUY position
        if buy and position == 0:
            # Buy signal matches existing buy position: hold
            buy = False
        elif not buy and position == 0:
            # No buy signal but have buy position: close it
            before = mt5.account_info().balance
            res = send_order(symbol, lot, buy=True, sell=False, id_position=identifier,
                            tp=tp, sl=sl, comment=comment, magic=magic)
            after = mt5.account_info().balance
            print(f"CLOSE BUY POSITION: {res.comment}")
            if res.comment != "Request executed":
                print("WARNING:", res.comment)
        
        # Existing SELL position
        elif sell and position == 1:
            # Sell signal matches existing sell position: hold
            sell = False
        elif not sell and position == 1:
            # No sell signal but have sell position: close it
            before = mt5.account_info().balance
            res = send_order(symbol, lot, buy=False, sell=True, id_position=identifier,
                            tp=tp, sl=sl, comment=comment, magic=magic)
            after = mt5.account_info().balance
            print(f"CLOSE SELL POSITION: {res.comment}")
            if res.comment != "Request executed":
                print("WARNING:", res.comment)
    
    # -----------------------------------------------------------------------
    # Open New Positions
    # -----------------------------------------------------------------------
    
    if buy:
        print(f"Opening BUY position with SL={sl} and TP={tp}")
        res = send_order(symbol, lot, buy=True, sell=False, id_position=None,
                        tp=tp, sl=sl, comment=comment, magic=magic)
        print(f"OPEN BUY POSITION: {res.comment}")
        if res.comment != "Request executed":
            print("WARNING:", res.comment)
    
    if sell:
        print(f"Opening SELL position with SL={sl} and TP={tp}")
        res = send_order(symbol, lot, buy=False, sell=True, id_position=None,
                        tp=tp, sl=sl, comment=comment, magic=magic)
        print(f"OPEN SELL POSITION: {res.comment}")
        if res.comment != "Request executed":
            print("WARNING:", res.comment)
    
    print("------------------------------------------------------------------")


# ============================================================================
# TECHNICAL INDICATOR FUNCTIONS
# ============================================================================

def calculate_sma(data, period):
    """
    Calculate Simple Moving Average (SMA).
    
    SMA smooths price data by averaging close prices over a period.
    Used for trend identification and support/resistance levels.
    
    Args:
        data (pd.DataFrame): OHLC data with 'close' column
        period (int): Number of periods to average (e.g., 20, 50, 200)
    
    Returns:
        pd.Series: SMA values
    
    Formula:
        SMA = Sum(Close prices over period) / period
    
    Example:
        >>> df = get_rates("EURUSD", 1000)
        >>> sma_20 = calculate_sma(df, 20)
        >>> sma_200 = calculate_sma(df, 200)
    """
    return data['close'].rolling(window=period, min_periods=1).mean()


def calculate_ema(data, period):
    """
    Calculate Exponential Moving Average (EMA).
    
    EMA gives more weight to recent prices, making it more responsive
    to price changes than SMA.
    
    Args:
        data (pd.DataFrame): OHLC data with 'close' column
        period (int): EMA period (e.g., 12, 26, 50)
    
    Returns:
        pd.Series: EMA values
    
    Formula:
        EMA_today = (Price_today * K) + (EMA_yesterday * (1 - K))
        where K = 2 / (period + 1)
    
    Example:
        >>> ema_12 = calculate_ema(df, 12)
        >>> ema_26 = calculate_ema(df, 26)
    """
    return data['close'].ewm(span=period, adjust=False).mean()


def calculate_rsi(data, period=14):
    """
    Calculate Relative Strength Index (RSI).
    
    RSI is a momentum oscillator measuring speed and magnitude of
    price changes. Values range from 0 to 100.
    
    Args:
        data (pd.DataFrame): OHLC data with 'close' column
        period (int): RSI period (default: 14)
    
    Returns:
        pd.Series: RSI values (0-100)
    
    Interpretation:
        - RSI > 70: Overbought (potential sell signal)
        - RSI < 30: Oversold (potential buy signal)
        - RSI = 50: Neutral
    
    Formula:
        RSI = 100 - (100 / (1 + RS))
        where RS = Average Gain / Average Loss over period
    
    Example:
        >>> rsi = calculate_rsi(df, period=14)
        >>> oversold = rsi[rsi < 30]  # Find oversold conditions
    """
    # Calculate price changes
    delta = data['close'].diff()
    
    # Separate gains and losses
    gain = delta.where(delta > 0, 0).rolling(window=period, min_periods=1).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period, min_periods=1).mean()
    
    # Calculate relative strength (avoid division by zero)
    rs = gain / loss.replace(0, np.finfo(float).eps)
    
    # Calculate RSI
    return 100 - (100 / (1 + rs))


def calculate_macd(data, fast_period=12, slow_period=26, signal_period=9):
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    MACD is a trend-following momentum indicator showing the
    relationship between two moving averages.
    
    Args:
        data (pd.DataFrame): OHLC data with 'close' column
        fast_period (int): Fast EMA period (default: 12)
        slow_period (int): Slow EMA period (default: 26)
        signal_period (int): Signal line period (default: 9)
    
    Returns:
        tuple: (macd_line, signal_line, histogram)
            - macd_line: Fast EMA - Slow EMA
            - signal_line: EMA of MACD line
            - histogram: MACD line - Signal line
    
    Signals:
        - MACD crosses above Signal: Bullish (buy)
        - MACD crosses below Signal: Bearish (sell)
        - Histogram > 0: Bullish momentum
        - Histogram < 0: Bearish momentum
    
    Example:
        >>> macd, signal, hist = calculate_macd(df)
        >>> bullish = (macd > signal) & (macd.shift(1) <= signal.shift(1))
    """
    # Calculate fast and slow EMAs
    ema_fast = calculate_ema(data, fast_period)
    ema_slow = calculate_ema(data, slow_period)
    
    # MACD line = Fast EMA - Slow EMA
    macd_line = ema_fast - ema_slow
    
    # Signal line = EMA of MACD line
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    
    # Histogram = MACD - Signal
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram


def calculate_bollinger_bands(data, period=20, num_std_dev=2):
    """
    Calculate Bollinger Bands.
    
    Bollinger Bands consist of:
    - Middle band: SMA
    - Upper band: SMA + (std_dev * multiplier)
    - Lower band: SMA - (std_dev * multiplier)
    
    Args:
        data (pd.DataFrame): OHLC data with 'close' column
        period (int): SMA period (default: 20)
        num_std_dev (int): Standard deviation multiplier (default: 2)
    
    Returns:
        tuple: (upper_band, middle_band, lower_band)
    
    Interpretation:
        - Price at upper band: Potentially overbought
        - Price at lower band: Potentially oversold
        - Band width: Volatility indicator (wide = high volatility)
        - Band squeeze: Low volatility, potential breakout
    
    Trading Signals:
        - Price touches lower band + RSI oversold: Buy
        - Price touches upper band + RSI overbought: Sell
    
    Example:
        >>> upper, middle, lower = calculate_bollinger_bands(df, 20, 2)
        >>> df['bb_upper'] = upper
        >>> df['bb_lower'] = lower
    """
    # Calculate middle band (SMA)
    middle_band = calculate_sma(data, period)
    
    # Calculate standard deviation
    rolling_std = data['close'].rolling(window=period, min_periods=1).std()
    
    # Calculate upper and lower bands
    upper_band = middle_band + (rolling_std * num_std_dev)
    lower_band = middle_band - (rolling_std * num_std_dev)
    
    return upper_band, middle_band, lower_band


def calculate_atr(data, period=14):
    """
    Calculate Average True Range (ATR).
    
    ATR measures market volatility by decomposing the entire range
    of an asset price for a given period.
    
    Args:
        data (pd.DataFrame): OHLC data
        period (int): ATR period (default: 14)
    
    Returns:
        pd.Series: ATR values
    
    Uses:
        - Stop loss placement: SL = Entry ± (ATR * multiplier)
        - Position sizing: Larger positions in low volatility
        - Breakout confirmation: High ATR = strong breakout
    
    Formula:
        True Range = max(High - Low, |High - Prev Close|, |Low - Prev Close|)
        ATR = Moving Average of True Range
    
    Example:
        >>> atr = calculate_atr(df, 14)
        >>> # Set stop loss 2 ATRs away
        >>> current_price = df['close'].iloc[-1]
        >>> sl_buy = current_price - (2 * atr.iloc[-1])
    """
    # Calculate three components of true range
    high_low = data['high'] - data['low']
    high_close = np.abs(data['high'] - data['close'].shift())
    low_close = np.abs(data['low'] - data['close'].shift())
    
    # True range is maximum of the three
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    
    # ATR is moving average of true range
    return true_range.rolling(window=period, min_periods=1).mean()


def calculate_stochastic(data, k_period=14, d_period=3):
    """
    Calculate Stochastic Oscillator.
    
    Stochastic compares closing price to price range over a period,
    showing momentum and potential reversals.
    
    Args:
        data (pd.DataFrame): OHLC data
        k_period (int): %K period (default: 14)
        d_period (int): %D smoothing period (default: 3)
    
    Returns:
        tuple: (k_line, d_line)
            - k_line: %K line (fast stochastic)
            - d_line: %D line (slow stochastic, SMA of %K)
    
    Interpretation:
        - Values > 80: Overbought
        - Values < 20: Oversold
        - %K crosses above %D: Bullish signal
        - %K crosses below %D: Bearish signal
    
    Formula:
        %K = 100 * (Close - Lowest Low) / (Highest High - Lowest Low)
        %D = SMA of %K over d_period
    
    Example:
        >>> k, d = calculate_stochastic(df, 14, 3)
        >>> oversold = (k < 20) & (k > d)  # Oversold with bullish divergence
    """
    # Find lowest low and highest high over period
    low_min = data['low'].rolling(window=k_period, min_periods=1).min()
    high_max = data['high'].rolling(window=k_period, min_periods=1).max()
    
    # Calculate denominator (avoid division by zero)
    denom = high_max - low_min
    denom = denom.replace(0, np.finfo(float).eps)
    
    # Calculate %K line
    k_line = 100 * ((data['close'] - low_min) / denom)
    
    # Calculate %D line (smoothed %K)
    d_line = k_line.rolling(window=d_period, min_periods=1).mean()
    
    return k_line, d_line


# ============================================================================
# STRATEGY IMPLEMENTATION
# ============================================================================

def create_action_reason(signal_type, latest, conditions, enable_detailed_logging=True):
    """
    Generate human-readable explanation for trading signals.
    
    Creates descriptive text explaining why a trade signal was generated,
    including indicator values and which conditions were met.
    
    Args:
        signal_type (str): Type of signal ('KUPNA'/'SPRZEDAŻY'/'BRAK')
        latest (pd.Series): Latest candle data with indicator values
        conditions (dict): Boolean flags for each condition
        enable_detailed_logging (bool): Include detailed info (default: True)
    
    Returns:
        str: Formatted signal explanation
    
    Example:
        >>> conditions = {'rsi_condition': True, 'macd_condition': False}
        >>> reason = create_action_reason("KUPNA", latest, conditions)
        >>> print(reason)
        'Signal KUPNA: RSI=28.5, Price=1.09450. RSI condition, Bollinger condition'
    """
    # Simple mode: just signal type
    if not enable_detailed_logging:
        return f"Signal: {signal_type}"
    
    # Detailed mode: include indicator values
    base_info = f"Signal {signal_type}: RSI={latest['rsi']:.1f}, Price={latest['close']:.5f}"
    
    # List which conditions triggered
    details = []
    if conditions.get('rsi_condition'):
        details.append("RSI condition")
    if conditions.get('macd_condition'):
        details.append("MACD crossover")
    if conditions.get('bb_condition'):
        details.append("Bollinger condition")
    if conditions.get('stoch_condition'):
        details.append("Stochastic condition")
    
    # Combine base info with details
    return f"{base_info}. {', '.join(details)}" if details else base_info


def improved_strategy(symbol, timeframe, lookback, sma_short_period, sma_medium_period, sma_long_period,
                     rsi_period, rsi_oversold, rsi_overbought, bb_period, bb_std_dev,
                     atr_period, atr_multiplier_sl, risk_reward_ratio):
    """
    Multi-indicator trading strategy with trend and momentum confirmation.
    
    This strategy combines multiple technical indicators to generate
    high-probability buy/sell signals with proper risk management.
    
    Strategy Logic:
        BUY Signal Requirements:
            - Uptrend: Short SMA > Medium SMA AND Price > Long SMA
            - At least one of:
                * RSI bounces from oversold
                * MACD bullish crossover
                * Price at lower Bollinger Band
                * Stochastic oversold reversal
        
        SELL Signal Requirements:
            - Downtrend: Short SMA < Medium SMA AND Price < Long SMA
            - At least one of:
                * RSI reverses from overbought
                * MACD bearish crossover
                * Price at upper Bollinger Band
                * Stochastic overbought reversal
    
    Args:
        symbol (str): Trading symbol
        timeframe (int): MT5 timeframe constant
        lookback (int): Number of candles to analyze
        sma_short_period (int): Short SMA period (e.g., 20)
        sma_medium_period (int): Medium SMA period (e.g., 50)
        sma_long_period (int): Long SMA period (e.g., 200)
        rsi_period (int): RSI calculation period (typically 14)
        rsi_oversold (int): RSI oversold threshold (e.g., 30)
        rsi_overbought (int): RSI overbought threshold (e.g., 70)
        bb_period (int): Bollinger Bands period (typically 20)
        bb_std_dev (int): Bollinger Bands std dev multiplier (typically 2)
        atr_period (int): ATR period (typically 14)
        atr_multiplier_sl (float): ATR multiplier for stop loss (e.g., 1.5)
        risk_reward_ratio (float): TP/SL ratio (e.g., 2.0)
    
    Returns:
        tuple: (buy_signal, sell_signal, stop_loss, take_profit, action_df)
            - buy_signal (bool): True if buy conditions met
            - sell_signal (bool): True if sell conditions met
            - stop_loss (float): Calculated SL price (None if no signal)
            - take_profit (float): Calculated TP price (None if no signal)
            - action_df (pd.DataFrame): Single row with all indicator values
    
    Risk Management:
        - Stop Loss: Entry ± (ATR * atr_multiplier_sl)
        - Take Profit: Entry ± (ATR * atr_multiplier_sl * risk_reward_ratio)
    
    Example:
        >>> buy, sell, sl, tp, df = improved_strategy(
        ...     "EURUSD", mt5.TIMEFRAME_H1, 500,
        ...     20, 50, 200, 14, 30, 70, 20, 2, 14, 1.5, 2.0
        ... )
        >>> if buy:
        ...     print(f"BUY signal! SL={sl}, TP={tp}")
    
    Note:
        - Requires at least 100 candles for indicator warm-up
        - Returns False signals if data retrieval fails
        - All indicators calculated on same dataset for consistency
    """
    # Ensure MT5 connection
    mt5_manager.ensure_connection()
    
    # Retrieve historical data
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, lookback)
    
    if rates is None or len(rates) < 100:
        print(f"Error: Cannot retrieve sufficient data for {symbol}")
        return False, False, None, None, pd.DataFrame()
    
    # Convert to DataFrame
    data = pd.DataFrame(rates)
    
    # -----------------------------------------------------------------------
    # Calculate All Technical Indicators
    # -----------------------------------------------------------------------
    
    # Moving Averages (trend identification)
    data['sma_short'] = calculate_sma(data, period=sma_short_period)
    data['sma_medium'] = calculate_sma(data, period=sma_medium_period)
    data['sma_long'] = calculate_sma(data, period=sma_long_period)
    
    # RSI (momentum oscillator)
    data['rsi'] = calculate_rsi(data, period=rsi_period)
    
    # MACD (trend and momentum)
    data['macd_line'], data['signal_line'], data['macd_hist'] = calculate_macd(data)
    
    # Bollinger Bands (volatility and reversal)
    data['upper_band'], data['middle_band'], data['lower_band'] = calculate_bollinger_bands(
        data, period=bb_period, num_std_dev=bb_std_dev)
    
    # ATR (volatility for stop loss)
    data['atr'] = calculate_atr(data, period=atr_period)
    
    # Stochastic (momentum and reversals)
    data['stoch_k'], data['stoch_d'] = calculate_stochastic(data)
    
    # -----------------------------------------------------------------------
    # Determine Market Trend
    # -----------------------------------------------------------------------
    
    # Short-term trend (SMA crossover)
    data['trend'] = 0
    data.loc[data['sma_short'] > data['sma_medium'], 'trend'] = 1   # Uptrend
    data.loc[data['sma_short'] < data['sma_medium'], 'trend'] = -1  # Downtrend
    
    # Long-term trend (price vs long SMA)
    data['long_trend'] = 0
    data.loc[data['close'] > data['sma_long'], 'long_trend'] = 1    # Bullish
    data.loc[data['close'] < data['sma_long'], 'long_trend'] = -1   # Bearish
    
    # -----------------------------------------------------------------------
    # Analyze Latest Two Candles for Signals
    # -----------------------------------------------------------------------
    
    latest = data.iloc[-1]  # Current candle
    prev = data.iloc[-2]    # Previous candle
    
    buy_signal = False
    sell_signal = False
    sl, tp = None, None
    conditions = {}
    
    # -----------------------------------------------------------------------
    # BUY SIGNAL LOGIC
    # -----------------------------------------------------------------------
    
    if latest['trend'] == 1 and latest['long_trend'] == 1:  # Uptrend confirmed
        # Check individual conditions
        conditions['rsi_condition'] = (
            prev['rsi'] < rsi_oversold and latest['rsi'] > rsi_oversold
        )  # RSI bouncing from oversold
        
        conditions['macd_condition'] = (
            prev['macd_line'] < prev['signal_line'] and 
            latest['macd_line'] > latest['signal_line']
        )  # MACD bullish crossover
        
        conditions['bb_condition'] = (
            latest['close'] < latest['lower_band'] * 1.01
        )  # Price near lower BB (within 1%)
        
        conditions['stoch_condition'] = (
            prev['stoch_k'] < 20 and 
            latest['stoch_k'] > prev['stoch_k'] and 
            latest['stoch_k'] > latest['stoch_d']
        )  # Stochastic reversing from oversold
        
        # Generate buy signal if RSI + at least one other condition
        if conditions['rsi_condition'] and (
            conditions['macd_condition'] or 
            conditions['bb_condition'] or 
            conditions['stoch_condition']
        ):
            buy_signal = True
            
            # Calculate risk management levels
            sl = latest['close'] - (latest['atr'] * atr_multiplier_sl)
            tp = latest['close'] + (latest['atr'] * atr_multiplier_sl * risk_reward_ratio)
    
    # -----------------------------------------------------------------------
    # SELL SIGNAL LOGIC
    # -----------------------------------------------------------------------
    
    elif latest['trend'] == -1 and latest['long_trend'] == -1:  # Downtrend confirmed
        # Check individual conditions
        conditions['rsi_condition'] = (
            prev['rsi'] > rsi_overbought and latest['rsi'] < rsi_overbought
        )  # RSI dropping from overbought
        
        conditions['macd_condition'] = (
            prev['macd_line'] > prev['signal_line'] and 
            latest['macd_line'] < latest['signal_line']
        )  # MACD bearish crossover
        
        conditions['bb_condition'] = (
            latest['close'] > latest['upper_band'] * 0.99
        )  # Price near upper BB (within 1%)
        
        conditions['stoch_condition'] = (
            prev['stoch_k'] > 80 and 
            latest['stoch_k'] < prev['stoch_k'] and 
            latest['stoch_k'] < latest['stoch_d']
        )  # Stochastic reversing from overbought
        
        # Generate sell signal if RSI + at least one other condition
        if conditions['rsi_condition'] and (
            conditions['macd_condition'] or 
            conditions['bb_condition'] or 
            conditions['stoch_condition']
        ):
            sell_signal = True
            
            # Calculate risk management levels
            sl = latest['close'] + (latest['atr'] * atr_multiplier_sl)
            tp = latest['close'] - (latest['atr'] * atr_multiplier_sl * risk_reward_ratio)
    
    # -----------------------------------------------------------------------
    # Create Action Summary
    # -----------------------------------------------------------------------
    
    signal_type = "KUPNA" if buy_signal else "SPRZEDAŻY" if sell_signal else "BRAK"
    action_reason = create_action_reason(signal_type, latest, conditions)
    
    # Create summary DataFrame with all relevant data
    action_df = pd.DataFrame([{
        'timestamp': datetime.now(),
        'kupno': buy_signal,
        'sprzedaz': sell_signal,
        'cena': latest['close'],
        'sma_krotka': latest['sma_short'],
        'sma_srednia': latest['sma_medium'],
        'sma_dluga': latest['sma_long'],
        'rsi': latest['rsi'],
        'macd_line': latest['macd_line'],
        'signal_line': latest['signal_line'],
        'gorna_wstega_bollingera': latest['upper_band'],
        'dolna_wstega_bollingera': latest['lower_band'],
        'atr': latest['atr'],
        'stochastic_k': latest['stoch_k'],
        'stochastic_d': latest['stoch_d'],
        'action_reason': action_reason
    }])
    
    return buy_signal, sell_signal, sl, tp, action_df


# ============================================================================
# END OF MODULE
# ============================================================================
