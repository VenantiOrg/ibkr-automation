"""
Options validation module.

Validates trading signals before execution:
- Market hours check
- Expiry date validation
- Liquidity verification
"""
from datetime import datetime, date, time, timedelta
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

from config import get_settings
from models import TradingSignal
from utils.logger import get_logger

logger = get_logger("validator")


# US stock market holidays 2024-2025 (update as needed)
MARKET_HOLIDAYS = {
    # 2024
    date(2024, 1, 1),   # New Year's Day
    date(2024, 1, 15),  # MLK Day
    date(2024, 2, 19),  # Presidents Day
    date(2024, 3, 29),  # Good Friday
    date(2024, 5, 27),  # Memorial Day
    date(2024, 6, 19),  # Juneteenth
    date(2024, 7, 4),   # Independence Day
    date(2024, 9, 2),   # Labor Day
    date(2024, 11, 28), # Thanksgiving
    date(2024, 12, 25), # Christmas
    # 2025
    date(2025, 1, 1),   # New Year's Day
    date(2025, 1, 20),  # MLK Day
    date(2025, 2, 17),  # Presidents Day
    date(2025, 4, 18),  # Good Friday
    date(2025, 5, 26),  # Memorial Day
    date(2025, 6, 19),  # Juneteenth
    date(2025, 7, 4),   # Independence Day
    date(2025, 9, 1),   # Labor Day
    date(2025, 11, 27), # Thanksgiving
    date(2025, 12, 25), # Christmas
}


class OptionsValidator:
    """Validates options signals before execution."""
    
    # US market hours (Eastern Time)
    MARKET_OPEN = time(9, 30)
    MARKET_CLOSE = time(16, 0)
    
    # Extended hours
    PRE_MARKET_OPEN = time(4, 0)
    AFTER_HOURS_CLOSE = time(20, 0)
    
    # Minimum acceptable liquidity
    MIN_VOLUME = 50
    MAX_SPREAD_PCT = 0.20  # 20% max bid-ask spread
    
    def __init__(self):
        self.timezone = ZoneInfo("America/New_York")
    
    def now_eastern(self) -> datetime:
        """Get current time in Eastern timezone."""
        return datetime.now(self.timezone)
    
    def is_market_open(self) -> bool:
        """Check if US stock market is currently open."""
        now = self.now_eastern()
        
        # Check weekend
        if now.weekday() >= 5:
            return False
        
        # Check holidays
        if now.date() in MARKET_HOLIDAYS:
            return False
        
        # Check trading hours
        current_time = now.time()
        return self.MARKET_OPEN <= current_time <= self.MARKET_CLOSE
    
    def is_extended_hours(self) -> bool:
        """Check if in extended trading hours (pre-market or after-hours)."""
        now = self.now_eastern()
        
        if now.weekday() >= 5:
            return False
        
        if now.date() in MARKET_HOLIDAYS:
            return False
        
        current_time = now.time()
        
        # Pre-market
        if self.PRE_MARKET_OPEN <= current_time < self.MARKET_OPEN:
            return True
        
        # After-hours
        if self.MARKET_CLOSE < current_time <= self.AFTER_HOURS_CLOSE:
            return True
        
        return False
    
    def time_until_market_open(self) -> Optional[float]:
        """Get seconds until market opens, or None if open."""
        if self.is_market_open():
            return None
        
        now = self.now_eastern()
        
        # Calculate next market open
        next_open = now.replace(
            hour=self.MARKET_OPEN.hour,
            minute=self.MARKET_OPEN.minute,
            second=0,
            microsecond=0
        )
        
        # If already past today's open, move to next day
        if now.time() > self.MARKET_OPEN:
            next_open = next_open + timedelta(days=1)
        
        # Skip weekends and holidays
        while next_open.weekday() >= 5 or next_open.date() in MARKET_HOLIDAYS:
            next_open = next_open + timedelta(days=1)
        
        return (next_open - now).total_seconds()
    
    def validate_expiry(self, expiry: date) -> Tuple[bool, str]:
        """
        Validate option expiry date.
        
        Returns:
            Tuple of (is_valid, message)
        """
        today = date.today()
        
        if expiry < today:
            return False, f"Option expired on {expiry}"
        
        if expiry == today:
            if not self.is_market_open():
                return False, "0DTE option but market is closed"
            
            # Check if enough time left in trading day
            now = self.now_eastern()
            mins_left = (
                datetime.combine(today, self.MARKET_CLOSE) - 
                datetime.combine(today, now.time())
            ).total_seconds() / 60
            
            if mins_left < 30:
                return False, f"Only {mins_left:.0f} minutes left for 0DTE"
        
        return True, "Valid expiry"
    
    async def check_liquidity(
        self,
        ibkr_client,
        contract
    ) -> Tuple[bool, str]:
        """
        Check option liquidity via IBKR market data.
        
        Returns:
            Tuple of (is_liquid, message)
        """
        try:
            ticker = await ibkr_client.get_market_data(contract)
            
            if not ticker:
                return False, "Could not get market data"
            
            # Check bid-ask spread
            if ticker.bid and ticker.ask and ticker.bid > 0:
                spread = ticker.ask - ticker.bid
                spread_pct = spread / ticker.bid
                
                if spread_pct > self.MAX_SPREAD_PCT:
                    return False, f"Wide spread: {spread_pct:.1%} ({spread:.2f})"
            
            # Check volume
            if hasattr(ticker, 'volume') and ticker.volume is not None:
                if ticker.volume < self.MIN_VOLUME:
                    return False, f"Low volume: {ticker.volume}"
            
            # Check open interest  
            if hasattr(ticker, 'openInterest') and ticker.openInterest is not None:
                if ticker.openInterest < 100:
                    logger.warning(f"Low open interest: {ticker.openInterest}")
            
            return True, "Sufficient liquidity"
            
        except Exception as e:
            logger.error(f"Liquidity check failed: {e}")
            return False, f"Liquidity check error: {e}"
    
    def validate_signal(self, signal: TradingSignal) -> Tuple[bool, str]:
        """
        Perform all validations on a trading signal.
        
        Returns:
            Tuple of (is_valid, message)
        """
        # Check if market is open
        if not self.is_market_open():
            open_in = self.time_until_market_open()
            if open_in:
                hours = open_in / 3600
                return False, f"Market closed. Opens in {hours:.1f} hours"
            return False, "Market is closed"
        
        # Validate expiry for options
        if signal.is_option and signal.expiry_date:
            valid, msg = self.validate_expiry(signal.expiry_date)
            if not valid:
                return False, msg
        
        # Basic sanity checks
        if signal.strike_price and signal.strike_price <= 0:
            return False, f"Invalid strike price: {signal.strike_price}"
        
        if signal.entry_price and signal.entry_price <= 0:
            return False, f"Invalid entry price: {signal.entry_price}"
        
        return True, "Signal validated"


# Global validator instance
_validator: Optional[OptionsValidator] = None


def get_validator() -> OptionsValidator:
    """Get the global validator instance."""
    global _validator
    if _validator is None:
        _validator = OptionsValidator()
    return _validator


async def test_validator():
    """Test the options validator."""
    validator = OptionsValidator()
    
    print(f"Current Eastern time: {validator.now_eastern()}")
    print(f"Market open: {validator.is_market_open()}")
    print(f"Extended hours: {validator.is_extended_hours()}")
    
    open_in = validator.time_until_market_open()
    if open_in:
        print(f"Market opens in: {open_in/3600:.1f} hours")
    
    # Test expiry validation
    from datetime import timedelta
    
    test_dates = [
        date.today() - timedelta(days=1),  # Yesterday
        date.today(),                       # Today
        date.today() + timedelta(days=7),   # Next week
    ]
    
    for d in test_dates:
        valid, msg = validator.validate_expiry(d)
        print(f"Expiry {d}: {valid} - {msg}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(test_validator())
