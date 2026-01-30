"""
SQLite database for state persistence.
"""
import json
import aiosqlite
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict

from models import Tweet, TradingSignal, Trade, TradeStatus

DATABASE_PATH = Path("data/trades.db")


async def init_database():
    """Initialize the database with required tables."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        # Tweets table - track processed tweets
        await db.execute("""
            CREATE TABLE IF NOT EXISTS tweets (
                tweet_id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                author TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                url TEXT NOT NULL,
                processed_at TEXT NOT NULL
            )
        """)
        
        # Signals table - extracted trading signals
        await db.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tweet_id TEXT NOT NULL,
                signal_type TEXT NOT NULL,
                ticker TEXT,
                strike_price REAL,
                expiry_date TEXT,
                option_type TEXT,
                entry_price REAL,
                confidence TEXT NOT NULL,
                reasoning TEXT NOT NULL,
                raw_tweet TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (tweet_id) REFERENCES tweets(tweet_id)
            )
        """)
        
        # Trades table - executed trades
        await db.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_id INTEGER,
                ticker TEXT NOT NULL,
                contract_type TEXT NOT NULL,
                option_details TEXT,
                quantity INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                current_price REAL,
                pnl REAL,
                status TEXT NOT NULL,
                ibkr_order_id INTEGER,
                created_at TEXT NOT NULL,
                filled_at TEXT,
                closed_at TEXT,
                notes TEXT,
                FOREIGN KEY (signal_id) REFERENCES signals(id)
            )
        """)
        
        # Daily PnL table
        await db.execute("""
            CREATE TABLE IF NOT EXISTS daily_pnl (
                date TEXT PRIMARY KEY,
                realized_pnl REAL DEFAULT 0,
                unrealized_pnl REAL DEFAULT 0,
                trades_count INTEGER DEFAULT 0
            )
        """)
        
        # Market context cache table
        await db.execute("""
            CREATE TABLE IF NOT EXISTS market_context_cache (
                cache_date TEXT PRIMARY KEY,
                data_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        
        # AI Stock Trades table - autonomous stock trades
        await db.execute("""
            CREATE TABLE IF NOT EXISTS ai_stock_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                action TEXT NOT NULL,
                shares INTEGER NOT NULL,
                price REAL NOT NULL,
                total_cost REAL NOT NULL,
                confidence INTEGER NOT NULL,
                reasoning TEXT,
                ibkr_order_id INTEGER,
                status TEXT DEFAULT 'PENDING',
                created_at TEXT NOT NULL,
                filled_at TEXT,
                closed_at TEXT,
                exit_price REAL,
                pnl REAL,
                partial_exit_done INTEGER DEFAULT 0,
                partial_shares_sold INTEGER,
                partial_exit_price REAL,
                partial_exit_pnl REAL,
                partial_exit_at TEXT
            )
        """)
        
        # Add new columns if they don't exist (for existing databases)
        try:
            await db.execute("ALTER TABLE ai_stock_trades ADD COLUMN partial_exit_done INTEGER DEFAULT 0")
        except:
            pass  # Column already exists
        try:
            await db.execute("ALTER TABLE ai_stock_trades ADD COLUMN partial_shares_sold INTEGER")
        except:
            pass
        try:
            await db.execute("ALTER TABLE ai_stock_trades ADD COLUMN partial_exit_price REAL")
        except:
            pass
        try:
            await db.execute("ALTER TABLE ai_stock_trades ADD COLUMN partial_exit_pnl REAL")
        except:
            pass
        try:
            await db.execute("ALTER TABLE ai_stock_trades ADD COLUMN partial_exit_at TEXT")
        except:
            pass
        
        await db.commit()


async def tweet_exists(tweet_id: str) -> bool:
    """Check if a tweet has already been processed."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            "SELECT 1 FROM tweets WHERE tweet_id = ?",
            (tweet_id,)
        )
        return await cursor.fetchone() is not None


async def save_tweet(tweet: Tweet):
    """Save a processed tweet."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        await db.execute(
            """INSERT OR IGNORE INTO tweets 
               (tweet_id, text, author, timestamp, url, processed_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                tweet.tweet_id,
                tweet.text,
                tweet.author,
                tweet.timestamp.isoformat(),
                tweet.url,
                datetime.now().isoformat()
            )
        )
        await db.commit()


async def save_signal(signal: TradingSignal) -> int:
    """Save an extracted signal, returning its ID."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            """INSERT INTO signals 
               (tweet_id, signal_type, ticker, strike_price, expiry_date,
                option_type, entry_price, confidence, reasoning, raw_tweet, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                signal.tweet_id,
                signal.signal_type.value,
                signal.ticker,
                signal.strike_price,
                signal.expiry_date.isoformat() if signal.expiry_date else None,
                signal.option_type,
                signal.entry_price,
                signal.confidence.value,
                signal.reasoning,
                signal.raw_tweet,
                datetime.now().isoformat()
            )
        )
        await db.commit()
        return cursor.lastrowid


async def save_trade(trade: Trade) -> int:
    """Save a trade record."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            """INSERT INTO trades
               (signal_id, ticker, contract_type, option_details, quantity,
                entry_price, current_price, pnl, status, ibkr_order_id,
                created_at, filled_at, closed_at, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                trade.signal_id,
                trade.ticker,
                trade.contract_type,
                trade.option_details,
                trade.quantity,
                trade.entry_price,
                trade.current_price,
                trade.pnl,
                trade.status.value,
                trade.ibkr_order_id,
                trade.created_at.isoformat(),
                trade.filled_at.isoformat() if trade.filled_at else None,
                trade.closed_at.isoformat() if trade.closed_at else None,
                trade.notes
            )
        )
        await db.commit()
        return cursor.lastrowid


async def update_trade(trade_id: int, **updates):
    """Update a trade record."""
    if not updates:
        return
    
    # Build SET clause
    set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
    values = list(updates.values()) + [trade_id]
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        await db.execute(
            f"UPDATE trades SET {set_clause} WHERE id = ?",
            values
        )
        await db.commit()


async def get_open_positions_count() -> int:
    """Get count of open positions."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            "SELECT COUNT(*) FROM trades WHERE status IN ('pending', 'submitted', 'filled', 'partial')"
        )
        row = await cursor.fetchone()
        return row[0] if row else 0


async def get_open_positions() -> list:
    """Get list of open positions with details."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            """SELECT ticker, contract_type, option_details, quantity, entry_price, 
                      current_price, pnl, status, created_at
               FROM trades 
               WHERE status IN ('pending', 'submitted', 'filled', 'partial')
               ORDER BY created_at DESC"""
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]


async def sync_ibkr_positions(ibkr_positions: list) -> int:
    """
    Sync live IBKR positions to database.
    
    Creates new entries for positions not in DB, updates existing ones.
    Returns count of positions synced.
    """
    synced = 0
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        for pos in ibkr_positions:
            symbol = pos.get('symbol', '')
            qty = pos.get('position', 0)
            avg_cost = pos.get('avgCost', 0)
            local_symbol = pos.get('localSymbol', symbol)
            
            if qty == 0:
                continue
            
            # Determine contract type
            contract = pos.get('contract')
            if contract and hasattr(contract, 'secType'):
                contract_type = 'option' if contract.secType == 'OPT' else 'stock'
            else:
                contract_type = 'stock'
            
            # Check if position already exists
            cursor = await db.execute(
                """SELECT id FROM trades 
                   WHERE ticker = ? AND status IN ('pending', 'submitted', 'filled', 'partial')
                   AND (ibkr_order_id IS NOT NULL OR notes LIKE '%IBKR sync%')""",
                (symbol,)
            )
            existing = await cursor.fetchone()
            
            if existing:
                # Update existing position
                await db.execute(
                    """UPDATE trades 
                       SET quantity = ?, entry_price = ?, current_price = ?
                       WHERE id = ?""",
                    (abs(int(qty)), avg_cost, avg_cost, existing[0])
                )
            else:
                # Create new position from IBKR
                await db.execute(
                    """INSERT INTO trades
                       (signal_id, ticker, contract_type, option_details, quantity,
                        entry_price, current_price, pnl, status, created_at, notes)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        None,  # No signal
                        symbol,
                        contract_type,
                        local_symbol if contract_type == 'option' else None,
                        abs(int(qty)),
                        avg_cost,
                        avg_cost,
                        0.0,
                        'filled',
                        datetime.now().isoformat(),
                        'IBKR sync - existing position'
                    )
                )
            
            synced += 1
        
        await db.commit()
    
    return synced


async def get_daily_pnl(date: str = None) -> float:
    """Get realized PnL for a date."""
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            "SELECT realized_pnl FROM daily_pnl WHERE date = ?",
            (date,)
        )
        row = await cursor.fetchone()
        return row[0] if row else 0.0


async def update_daily_pnl(pnl_change: float, date: str = None):
    """Update daily PnL."""
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        await db.execute(
            """INSERT INTO daily_pnl (date, realized_pnl, trades_count)
               VALUES (?, ?, 1)
               ON CONFLICT(date) DO UPDATE SET
               realized_pnl = realized_pnl + excluded.realized_pnl,
               trades_count = trades_count + 1""",
            (date, pnl_change)
        )
        await db.commit()


async def check_duplicate_signal(ticker: str, signal_type: str, window_minutes: int) -> bool:
    """Check if a similar signal was processed recently."""
    from datetime import timezone
    
    # Calculate cutoff time in UTC
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            """SELECT 1 FROM signals 
               WHERE ticker = ? AND signal_type = ?
               AND created_at > ?""",
            (ticker, signal_type, cutoff.isoformat())
        )
        return await cursor.fetchone() is not None


async def save_market_context(cache_date: str, data: Dict) -> None:
    """Save market context data to cache."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        await db.execute(
            """INSERT OR REPLACE INTO market_context_cache 
               (cache_date, data_json, created_at)
               VALUES (?, ?, ?)""",
            (cache_date, json.dumps(data), datetime.now().isoformat())
        )
        await db.commit()


async def get_market_context(cache_date: str) -> Optional[Dict]:
    """Get cached market context data for a date."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            "SELECT data_json FROM market_context_cache WHERE cache_date = ?",
            (cache_date,)
        )
        row = await cursor.fetchone()
        if row:
            return json.loads(row[0])
        return None


async def clear_old_market_context(days_to_keep: int = 7) -> int:
    """Clear market context cache older than specified days."""
    cutoff = (datetime.now() - timedelta(days=days_to_keep)).strftime("%Y-%m-%d")
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            "DELETE FROM market_context_cache WHERE cache_date < ?",
            (cutoff,)
        )
        await db.commit()
        return cursor.rowcount


# =============================================================================
# AI Stock Trading Functions
# =============================================================================

async def save_ai_stock_trade(
    ticker: str,
    action: str,
    shares: int,
    price: float,
    confidence: int,
    reasoning: str = None,
    ibkr_order_id: int = None
) -> int:
    """Save an AI stock trade and return its ID."""
    total_cost = shares * price
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            """
            INSERT INTO ai_stock_trades 
            (ticker, action, shares, price, total_cost, confidence, reasoning, 
             ibkr_order_id, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
            """,
            (ticker, action, shares, price, total_cost, confidence, reasoning,
             ibkr_order_id, datetime.now().isoformat())
        )
        await db.commit()
        return cursor.lastrowid


async def update_ai_stock_trade(trade_id: int, **updates):
    """Update an AI stock trade record."""
    valid_fields = ['status', 'ibkr_order_id', 'filled_at', 'closed_at', 
                    'exit_price', 'pnl']
    
    set_clauses = []
    values = []
    for field, value in updates.items():
        if field in valid_fields:
            set_clauses.append(f"{field} = ?")
            values.append(value)
    
    if not set_clauses:
        return
    
    values.append(trade_id)
    async with aiosqlite.connect(DATABASE_PATH) as db:
        await db.execute(
            f"UPDATE ai_stock_trades SET {', '.join(set_clauses)} WHERE id = ?",
            tuple(values)
        )
        await db.commit()


async def get_ai_stock_positions() -> list:
    """Get all open AI stock positions (only FILLED orders, not PENDING)."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            """
            SELECT ticker, SUM(shares) as total_shares, 
                   AVG(price) as avg_price, SUM(total_cost) as total_invested
            FROM ai_stock_trades 
            WHERE action = 'BUY' AND status IN ('FILLED', 'OPEN')
            GROUP BY ticker
            """
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]


async def get_ai_trader_budget_used() -> float:
    """Get total budget currently invested in AI stock trades (only confirmed fills)."""
    async with aiosqlite.connect(DATABASE_PATH) as db:
        cursor = await db.execute(
            """
            SELECT COALESCE(SUM(total_cost), 0) 
            FROM ai_stock_trades 
            WHERE action = 'BUY' AND status IN ('FILLED', 'OPEN')
            """
        )
        row = await cursor.fetchone()
        return row[0] if row else 0.0


async def get_ai_trader_available_budget(total_budget: float = 300.0) -> float:
    """Get available budget for AI stock trading."""
    used = await get_ai_trader_budget_used()
    return max(0, total_budget - used)
