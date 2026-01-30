# IBKR Trading Agent

Automated trading agent that monitors @vulturetrades Twitter posts, extracts trading signals using Gemini API, and executes options trades via Interactive Brokers.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt
playwright install chromium

# 2. Configure settings
cp config/settings.example.yaml config/settings.yaml
# Edit settings.yaml with your API keys

# 3. Export cookies from browser (see docs/COOKIES.md)

# 4. Start TWS/IB Gateway in paper trading mode

# 5. Run the agent
python run.py
```

## Configuration

1. **Gemini API Key**: Get from [Google AI Studio](https://makersuite.google.com/app/apikey)
2. **IBKR**: Download and configure [Trader Workstation](https://www.interactivebrokers.com/en/trading/tws.php)
3. **Twitter Cookies**: Export from browser (see Cookie Setup section)

## Project Structure

```
src/
├── main.py              # Entry point & orchestration
├── config.py            # Configuration management
├── models.py            # Pydantic data models
├── scraper/             # Twitter scraping
├── analyzer/            # Gemini signal analysis
├── trader/              # IBKR trading engine
└── utils/               # Logging, DB, notifications
```

## Safety Features

- Paper trading mode by default
- Risk limits (max position size, daily loss limit)
- Duplicate signal prevention
- All trades logged to SQLite

## License

MIT
