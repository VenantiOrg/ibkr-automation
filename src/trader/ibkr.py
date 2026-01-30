"""
Interactive Brokers integration for options trading.
"""
import asyncio
from datetime import datetime
from typing import Optional, List

from ib_insync import IB, Option, Stock, Contract, Order, LimitOrder, MarketOrder, Trade

from config import get_settings
from models import TradingSignal, Trade as TradeRecord, TradeStatus
from utils.logger import get_logger

logger = get_logger("ibkr")


class IBKRClient:
    """Client for Interactive Brokers trading."""
    
    def __init__(self):
        settings = get_settings()
        self.host = settings.ibkr.host
        self.port = settings.ibkr.port
        self.client_id = settings.ibkr.client_id
        self.paper_trading = settings.ibkr.paper_trading
        
        self.ib = IB()
        self._connected = False
    
    async def connect(self, max_retries: int = 3) -> bool:
        """Connect to IB TWS/Gateway with retry logic."""
        if self._connected and self.ib.isConnected():
            return True
        
        for attempt in range(max_retries):
            try:
                logger.info(
                    f"Connecting to IBKR at {self.host}:{self.port} "
                    f"(paper={self.paper_trading}, attempt {attempt + 1}/{max_retries})"
                )
                
                await self.ib.connectAsync(
                    self.host,
                    self.port,
                    clientId=self.client_id
                )
                
                self._connected = True
                
                # Get account info
                accounts = self.ib.managedAccounts()
                logger.info(f"Connected to IBKR. Accounts: {accounts}")
                
                return True
                
            except Exception as e:
                logger.error(f"Failed to connect to IBKR (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1, 2, 4 seconds
                    logger.info(f"Retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
        
        return False
    
    async def disconnect(self):
        """Disconnect from IBKR."""
        if self._connected:
            self.ib.disconnect()
            self._connected = False
            logger.info("Disconnected from IBKR")
    
    def is_connected(self) -> bool:
        """Check if connected to IBKR."""
        return self._connected and self.ib.isConnected()
    
    async def ensure_connected(self) -> bool:
        """Ensure connection is alive, reconnect if needed."""
        if self.is_connected():
            return True
        
        logger.warning("IBKR connection lost, attempting reconnect...")
        self._connected = False
        return await self.connect()
    
    async def find_option_contract(
        self,
        symbol: str,
        strike: float,
        expiry: str,  # YYYYMMDD format
        right: str    # 'C' for call, 'P' for put
    ) -> Optional[Option]:
        """
        Find and qualify an option contract.
        
        Args:
            symbol: Stock symbol (e.g., 'DJT')
            strike: Strike price (e.g., 12.0)
            expiry: Expiration date in YYYYMMDD format
            right: 'C' for call, 'P' for put
            
        Returns:
            Qualified Option contract or None
        """
        if not self.is_connected():
            await self.connect()
        
        try:
            contract = Option(
                symbol=symbol,
                lastTradeDateOrContractMonth=expiry,
                strike=strike,
                right=right,
                exchange='SMART',
                currency='USD'
            )
            
            # Qualify the contract
            qualified = await self.ib.qualifyContractsAsync(contract)
            
            if qualified:
                logger.info(f"Found option contract: {qualified[0]}")
                return qualified[0]
            else:
                logger.warning(f"Could not find option: {symbol} {strike} {right} {expiry}")
                return None
                
        except Exception as e:
            logger.error(f"Error finding option contract: {e}")
            return None
    
    async def get_option_price(self, contract: Contract) -> Optional[float]:
        """Get current market price for a contract."""
        if not self.is_connected():
            await self.connect()
        
        try:
            ticker = self.ib.reqMktData(contract)
            await asyncio.sleep(2)  # Wait for data
            
            # Use midpoint if available, otherwise last or close
            if ticker.midpoint() and ticker.midpoint() > 0:
                price = ticker.midpoint()
            elif ticker.last and ticker.last > 0:
                price = ticker.last
            elif ticker.close and ticker.close > 0:
                price = ticker.close
            else:
                price = None
            
            self.ib.cancelMktData(contract)
            return price
            
        except Exception as e:
            logger.error(f"Error getting price: {e}")
            return None
    
    async def place_stock_order(
        self,
        symbol: str,
        quantity: int,
        action: str = "BUY",
        order_type: str = "MKT",
        limit_price: Optional[float] = None
    ) -> Optional[Trade]:
        """
        Place a stock order.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            quantity: Number of shares
            action: 'BUY' or 'SELL'
            order_type: 'MKT' or 'LMT'
            limit_price: Limit price (required for LMT orders)
            
        Returns:
            Trade object if successful
        """
        if not self.is_connected():
            await self.connect()
        
        # Validate action
        action = action.upper()
        if action not in ("BUY", "SELL"):
            logger.error(f"Invalid action: {action}")
            return None
        
        try:
            # Create stock contract
            contract = Stock(symbol, 'SMART', 'USD')
            
            # Qualify the contract
            qualified = await self.ib.qualifyContractsAsync(contract)
            if not qualified:
                logger.error(f"Could not qualify stock contract: {symbol}")
                return None
            
            contract = qualified[0]
            
            # Create order
            if order_type == "LMT" and limit_price:
                order = LimitOrder(action, quantity, limit_price)
            else:
                order = MarketOrder(action, quantity)
            
            trade = self.ib.placeOrder(contract, order)
            
            logger.info(
                f"Placed stock order: {action} {order_type} {quantity}x {symbol} "
                f"(Order ID: {trade.order.orderId})"
            )
            
            return trade
            
        except Exception as e:
            logger.error(f"Error placing stock order: {e}")
            return None
    
    async def get_stock_price(self, symbol: str, timeout: float = 5.0, retries: int = 2) -> Optional[float]:
        """
        Get current market price for a stock.
        
        Args:
            symbol: Stock symbol
            timeout: Max seconds to wait for price
            retries: Number of retry attempts
        """
        if not self.is_connected():
            await self.connect()
        
        for attempt in range(retries + 1):
            try:
                contract = Stock(symbol, 'SMART', 'USD')
                qualified = await asyncio.wait_for(
                    self.ib.qualifyContractsAsync(contract),
                    timeout=timeout
                )
                if not qualified:
                    return None
                
                ticker = self.ib.reqMktData(qualified[0])
                await asyncio.sleep(2)  # Allow time for data
                
                if ticker.midpoint() and ticker.midpoint() > 0:
                    price = ticker.midpoint()
                elif ticker.last and ticker.last > 0:
                    price = ticker.last
                elif ticker.close and ticker.close > 0:
                    price = ticker.close
                else:
                    price = None
                
                self.ib.cancelMktData(qualified[0])
                return price
                
            except asyncio.TimeoutError:
                logger.warning(f"Timeout getting price for {symbol} (attempt {attempt + 1}/{retries + 1})")
                if attempt < retries:
                    await asyncio.sleep(1)  # Wait before retry
                continue
            except Exception as e:
                logger.error(f"Error getting stock price for {symbol}: {e}")
                return None
        
        return None
    
    async def place_option_order(
        self,
        contract: Contract,
        quantity: int,
        action: str = "BUY",
        order_type: str = "MKT",
        limit_price: Optional[float] = None
    ) -> Optional[Trade]:
        """
        Place an order for an options contract.
        
        Args:
            contract: The qualified option contract
            quantity: Number of contracts
            action: 'BUY' or 'SELL'
            order_type: 'MKT' or 'LMT'
            limit_price: Limit price (required for LMT orders)
            
        Returns:
            Trade object if successful
        """
        if not self.is_connected():
            await self.connect()
        
        # Validate action
        action = action.upper()
        if action not in ("BUY", "SELL"):
            logger.error(f"Invalid action: {action}")
            return None
        
        try:
            if order_type == "LMT" and limit_price:
                order = LimitOrder(action, quantity, limit_price)
            else:
                order = MarketOrder(action, quantity)
            
            trade = self.ib.placeOrder(contract, order)
            
            logger.info(
                f"Placed order: {action} {order_type} {quantity}x {contract.localSymbol} "
                f"(Order ID: {trade.order.orderId})"
            )
            
            return trade
            
        except Exception as e:
            logger.error(f"Error placing order: {e}")
            return None
    
    async def execute_signal(
        self,
        signal: TradingSignal,
        quantity: int = 1
    ) -> Optional[TradeRecord]:
        """
        Execute a trading signal.
        
        Args:
            signal: The trading signal to execute
            quantity: Number of contracts
            
        Returns:
            TradeRecord if successful
        """
        if not signal.is_option:
            logger.warning(f"Signal {signal.tweet_id} is not an options trade")
            return None
        
        if not signal.ticker or not signal.strike_price or not signal.expiry_date:
            logger.error(f"Incomplete signal data for {signal.tweet_id}")
            return None
        
        # Find the option contract
        expiry_str = signal.expiry_date.strftime("%Y%m%d")
        right = "C" if signal.option_type == "call" else "P"
        
        contract = await self.find_option_contract(
            symbol=signal.ticker,
            strike=signal.strike_price,
            expiry=expiry_str,
            right=right
        )
        
        if not contract:
            logger.error(f"Could not find contract for signal {signal.tweet_id}")
            return None
        
        # Get current price
        current_price = await self.get_option_price(contract)
        
        settings = get_settings()
        
        # Place the order
        trade = await self.place_option_order(
            contract=contract,
            quantity=quantity,
            order_type=settings.trading.order_type,
            limit_price=signal.entry_price if settings.trading.order_type == "LMT" else None
        )
        
        if not trade:
            return None
        
        # Create trade record
        option_details = f"{signal.strike_price} {signal.option_type} {signal.expiry_date}"
        
        return TradeRecord(
            signal_id=signal.tweet_id,
            ticker=signal.ticker,
            contract_type="option",
            option_details=option_details,
            quantity=quantity,
            entry_price=current_price or signal.entry_price or 0.0,
            status=TradeStatus.SUBMITTED,
            ibkr_order_id=trade.order.orderId,
            created_at=datetime.now()
        )
    
    async def get_positions(self) -> List[dict]:
        """Get current positions with full contract objects."""
        if not self.is_connected():
            await self.connect()
        
        positions = self.ib.positions()
        return [
            {
                "account": pos.account,
                "symbol": pos.contract.symbol,
                "position": pos.position,
                "avgCost": pos.avgCost,
                "contract": pos.contract,  # Full Contract object for trading
                "localSymbol": pos.contract.localSymbol
            }
            for pos in positions
        ]
    
    async def get_account_summary(self) -> dict:
        """Get account summary."""
        if not self.is_connected():
            await self.connect()
        
        summary = self.ib.accountSummary()
        return {item.tag: item.value for item in summary}
    
    async def get_available_cash(self) -> float:
        """
        Get available cash for trading.
        
        Returns the lesser of:
        - AvailableFunds (cash available for trading)
        - BuyingPower / 4 (for margin safety)
        
        Falls back to TotalCashValue if others unavailable.
        """
        if not self.is_connected():
            await self.connect()
        
        try:
            # Use async-compatible method to avoid event loop conflicts
            # Request account summary update and wait for it
            await self.ib.reqAccountSummaryAsync()
            await asyncio.sleep(0.5)  # Brief wait for data to populate
            
            summary = self.ib.accountSummary()
            values = {item.tag: float(item.value) for item in summary 
                     if item.value and item.tag in ['AvailableFunds', 'TotalCashValue', 'BuyingPower']}
            
            # Prefer AvailableFunds (most conservative)
            if 'AvailableFunds' in values:
                cash = values['AvailableFunds']
            elif 'TotalCashValue' in values:
                cash = values['TotalCashValue']
            elif 'BuyingPower' in values:
                cash = values['BuyingPower'] / 4  # Conservative margin usage
            else:
                logger.warning("Could not determine available cash from IBKR")
                return 0.0
            
            logger.info(f"IBKR available cash: ${cash:.2f}")
            return cash
            
        except Exception as e:
            logger.error(f"Error getting available cash: {e}")
            return 0.0


async def test_ibkr():
    """Test IBKR connection."""
    client = IBKRClient()
    
    try:
        connected = await client.connect()
        if not connected:
            print("Failed to connect to IBKR")
            return
        
        print("Connected to IBKR!")
        
        # Get account info
        summary = await client.get_account_summary()
        print(f"\nAccount Summary:")
        for key in ["NetLiquidation", "AvailableFunds", "BuyingPower"]:
            if key in summary:
                print(f"  {key}: {summary[key]}")
        
        # Get positions
        positions = await client.get_positions()
        print(f"\nPositions: {len(positions)}")
        for pos in positions[:5]:
            print(f"  {pos['symbol']}: {pos['position']} @ {pos['avgCost']}")
        
    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(test_ibkr())
