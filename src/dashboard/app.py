"""
FastAPI application for the trading dashboard.
"""
from fastapi import FastAPI, Request, HTTPException
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import logging

from utils import database as db
from config import get_settings

# Global references to agent components (injected from main.py)
agent_ref = None

app = FastAPI(title="IBKR Trading Dashboard")

# Setup templates
templates = Jinja2Templates(directory="src/dashboard/templates")

logger = logging.getLogger("dashboard")

@app.get("/")
async def index(request: Request):
    """Render the main dashboard page."""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "title": "Trading Dashboard"
    })

@app.get("/api/status")
async def get_status():
    """Get current agent status."""
    if not agent_ref:
        return {"status": "starting", "ibkr": False, "scraper": False}
    
    return {
        "running": agent_ref._running,
        "ibkr_connected": agent_ref.ibkr.is_connected() if agent_ref.ibkr else False,
        "market_open": agent_ref.validator.is_market_open() if hasattr(agent_ref, "validator") and agent_ref.validator else False,
        "last_update": agent_ref.last_update_iso if hasattr(agent_ref, "last_update_iso") else None
    }

@app.get("/api/signals")
async def get_signals(limit: int = 20):
    """Get recent trading signals."""
    # This needs a db method. For now we'll mock or implement raw query
    import aiosqlite
    from utils.database import DATABASE_PATH
    
    try:
        async with aiosqlite.connect(DATABASE_PATH) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                "SELECT * FROM signals ORDER BY created_at DESC LIMIT ?", 
                (limit,)
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
    except Exception as e:
        logger.error(f"Error fetching signals: {e}")
        return []

@app.get("/api/trades")
async def get_trades(limit: int = 20):
    """Get recent trades."""
    import aiosqlite
    from utils.database import DATABASE_PATH
    
    try:
        async with aiosqlite.connect(DATABASE_PATH) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                "SELECT * FROM trades ORDER BY created_at DESC LIMIT ?", 
                (limit,)
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
    except Exception as e:
        logger.error(f"Error fetching trades: {e}")
        return []

@app.get("/api/positions")
async def get_positions():
    """Get current open positions from IBKR."""
    if not agent_ref or not agent_ref.ibkr:
        return []
    
    if not agent_ref.ibkr.is_connected():
        return []
        
    try:
        # Assuming IBKR client has this method
        positions = await agent_ref.ibkr.get_positions()
        return positions
    except Exception as e:
        logger.error(f"Error fetching positions: {e}")
        return []


# ============ Finnhub Real-Time Endpoints ============

@app.get("/api/finnhub/symbols")
async def get_watched_symbols():
    """Get currently watched Finnhub symbols."""
    if not agent_ref or not hasattr(agent_ref, "price_monitor"):
        return {"symbols": [], "max": 2}
    
    return {
        "symbols": agent_ref.price_monitor.get_symbols(),
        "max": agent_ref.price_monitor.MAX_SYMBOLS
    }


@app.post("/api/finnhub/symbols")
async def set_watched_symbols(request: Request):
    """Set symbols to watch via Finnhub."""
    data = await request.json()
    symbols = data.get("symbols", [])
    
    if not agent_ref or not hasattr(agent_ref, "price_monitor"):
        raise HTTPException(status_code=503, detail="Price monitor not available")
    
    if len(symbols) > agent_ref.price_monitor.MAX_SYMBOLS:
        raise HTTPException(
            status_code=400, 
            detail=f"Max {agent_ref.price_monitor.MAX_SYMBOLS} symbols allowed"
        )
    
    agent_ref.price_monitor.set_symbols(symbols)
    
    return {"symbols": agent_ref.price_monitor.get_symbols()}


@app.get("/api/finnhub/prices")
async def get_live_prices():
    """Get live prices for watched symbols."""
    if not agent_ref or not hasattr(agent_ref, "price_monitor"):
        return {}
    
    return agent_ref.price_monitor.get_prices()


def set_agent_ref(agent):
    """Set the global agent reference."""
    global agent_ref
    agent_ref = agent
