"""
Risk management for trading.
"""
from datetime import datetime
from typing import Optional

from config import get_settings
from models import TradingSignal, SignalType
from utils.logger import get_logger
from utils import database as db

logger = get_logger("risk")


class RiskManager:
    """Manages trading risk limits and controls."""
    
    def __init__(self):
        settings = get_settings()
        self.max_position_size = settings.risk.max_position_size_usd
        self.daily_loss_limit = settings.risk.daily_loss_limit_usd
        self.max_open_positions = settings.risk.max_open_positions
        self.duplicate_window = settings.risk.duplicate_signal_window_minutes
    
    async def can_trade(self, signal: TradingSignal) -> tuple[bool, str]:
        """
        Check if a trade is allowed based on risk rules.
        
        Args:
            signal: The trading signal to evaluate
            
        Returns:
            Tuple of (allowed, reason)
        """
        # Check if signal is actionable
        if not signal.is_actionable:
            return False, f"Signal type {signal.signal_type.value} is not actionable"
        
        # Check for missing required data
        if not signal.ticker:
            return False, "Missing ticker symbol"
        
        if signal.is_option and not all([signal.strike_price, signal.expiry_date]):
            return False, "Missing option details (strike or expiry)"
        
        # Check open positions limit
        open_count = await db.get_open_positions_count()
        if open_count >= self.max_open_positions:
            return False, f"Max open positions ({self.max_open_positions}) reached"
        
        # Check daily loss limit
        daily_pnl = await db.get_daily_pnl()
        if daily_pnl < -self.daily_loss_limit:
            return False, f"Daily loss limit (${self.daily_loss_limit}) exceeded"
        
        # Check for duplicate signals
        is_duplicate = await db.check_duplicate_signal(
            signal.ticker,
            signal.signal_type.value,
            self.duplicate_window
        )
        if is_duplicate:
            return False, f"Duplicate signal within {self.duplicate_window} minutes"
        
        # All checks passed
        return True, "Trade allowed"
    
    def calculate_position_size(
        self,
        signal: TradingSignal,
        current_price: Optional[float] = None
    ) -> int:
        """
        Calculate the number of contracts to buy.
        
        Args:
            signal: The trading signal
            current_price: Current market price (if available)
            
        Returns:
            Number of contracts
        """
        settings = get_settings()
        
        # Use entry price from signal or current price
        price = current_price or signal.entry_price
        
        if not price or price <= 0:
            logger.warning("No price available, using default quantity")
            return settings.trading.default_quantity
        
        # For options, price is per share and contracts are 100 shares
        if signal.is_option:
            contract_cost = price * 100
        else:
            contract_cost = price
        
        # Calculate quantity based on max position size
        max_contracts = int(self.max_position_size / contract_cost)
        
        # At least 1 contract
        quantity = max(1, max_contracts)
        
        logger.debug(
            f"Position size: {quantity} contracts "
            f"(price={price}, cost={contract_cost}, max={self.max_position_size})"
        )
        
        return quantity
    
    def should_require_approval(self, signal: TradingSignal) -> bool:
        """
        Check if a trade should require manual approval.
        
        Args:
            signal: The trading signal
            
        Returns:
            True if manual approval is required
        """
        settings = get_settings()
        
        # Always require approval if not in auto-execute mode
        if not settings.trading.auto_execute:
            return True
        
        # Require approval for low confidence signals
        if signal.confidence.value == "low":
            return True
        
        # Require approval for large positions
        if signal.entry_price:
            cost = signal.entry_price * 100  # Options are 100 shares
            if cost > self.max_position_size * 0.5:
                return True
        
        return False


async def test_risk_manager():
    """Test risk manager."""
    from models import ConfidenceLevel
    
    rm = RiskManager()
    
    # Test signal
    signal = TradingSignal(
        signal_type=SignalType.OPTIONS_CALL,
        ticker="DJT",
        strike_price=12.0,
        expiry_date=datetime.now().date(),
        option_type="call",
        entry_price=0.09,
        confidence=ConfidenceLevel.HIGH,
        reasoning="Test signal",
        raw_tweet="$DJT 12 Call",
        tweet_id="test123"
    )
    
    allowed, reason = await rm.can_trade(signal)
    print(f"Can trade: {allowed} - {reason}")
    
    quantity = rm.calculate_position_size(signal, 0.09)
    print(f"Position size: {quantity} contracts")
    
    needs_approval = rm.should_require_approval(signal)
    print(f"Requires approval: {needs_approval}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(test_risk_manager())
