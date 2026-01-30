"""
Pydantic data models for the trading agent.
"""
from pydantic import BaseModel, Field
from typing import Optional, Literal
from datetime import datetime, date
from enum import Enum


class SignalType(str, Enum):
    """Type of trading signal extracted from tweet."""
    OPTIONS_CALL = "options_call"
    OPTIONS_PUT = "options_put"
    STOCK_BUY = "stock_buy"
    STOCK_SELL = "stock_sell"
    SENTIMENT = "sentiment"  # General bullish/bearish mention
    IGNORE = "ignore"  # Giveaways, engagement bait, non-actionable


class ConfidenceLevel(str, Enum):
    """Confidence level of the trading signal."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Tweet(BaseModel):
    """Represents a scraped tweet."""
    tweet_id: str
    text: str
    author: str
    timestamp: datetime
    url: str
    quoted_tweet: Optional["Tweet"] = Field(None, description="Quoted tweet if present")
    reply_to_id: Optional[str] = Field(None, description="Tweet ID this is replying to")
    
    @property
    def full_text(self) -> str:
        """Get text including quoted tweet content."""
        if self.quoted_tweet:
            return f"{self.text}\n\n[QUOTED TWEET from @{self.quoted_tweet.author}]:\n{self.quoted_tweet.text}"
        return self.text

# Enable forward reference for nested Tweet
Tweet.model_rebuild()


class TradingSignal(BaseModel):
    """Structured output from Gemini API analysis."""
    signal_type: SignalType
    ticker: Optional[str] = Field(None, description="Stock symbol like DJT, BYND")
    strike_price: Optional[float] = Field(None, description="Option strike price")
    expiry_date: Optional[date] = Field(None, description="Option expiration date")
    option_type: Optional[Literal["call", "put"]] = None
    entry_price: Optional[float] = Field(None, description="Suggested entry price")
    stop_loss: Optional[float] = Field(None, description="Stop loss price")
    take_profit: Optional[float] = Field(None, description="Take profit target price")
    confidence: ConfidenceLevel
    reasoning: str = Field(..., description="Why this signal was extracted")
    raw_tweet: str
    tweet_id: str
    
    @property
    def is_actionable(self) -> bool:
        """Check if this signal can be traded."""
        return self.signal_type in [
            SignalType.OPTIONS_CALL, 
            SignalType.OPTIONS_PUT,
            SignalType.STOCK_BUY
        ]
    
    @property
    def is_option(self) -> bool:
        """Check if this is an options trade."""
        return self.signal_type in [SignalType.OPTIONS_CALL, SignalType.OPTIONS_PUT]


class TradeStatus(str, Enum):
    """Status of a trade."""
    PENDING = "pending"
    SUBMITTED = "submitted"
    FILLED = "filled"
    PARTIAL = "partial"
    CANCELLED = "cancelled"
    CLOSED = "closed"
    REJECTED = "rejected"


class Trade(BaseModel):
    """Record of an executed trade."""
    id: Optional[int] = None
    signal_id: str
    ticker: str
    contract_type: str  # "option" or "stock"
    option_details: Optional[str] = None  # e.g., "12 Call 12/5"
    quantity: int
    entry_price: float
    current_price: Optional[float] = None
    pnl: Optional[float] = None
    status: TradeStatus = TradeStatus.PENDING
    ibkr_order_id: Optional[int] = None
    created_at: datetime = Field(default_factory=datetime.now)
    filled_at: Optional[datetime] = None
    closed_at: Optional[datetime] = None
    notes: Optional[str] = None


class Position(BaseModel):
    """Current open position."""
    ticker: str
    contract_type: str
    option_details: Optional[str] = None
    quantity: int
    avg_cost: float
    current_price: float
    unrealized_pnl: float
    trade_id: int
