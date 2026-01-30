#!/usr/bin/env python3
"""
IBKR Trading Agent Launcher
"""
import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from main import main

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[INFO] Shutdown requested. Exiting...")
    except Exception as e:
        print(f"\n[ERROR] Fatal error: {e}")
        sys.exit(1)
