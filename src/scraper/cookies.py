"""
Cookie management for Twitter authentication.
"""
import json
from pathlib import Path
from typing import List, Dict, Any

from utils.logger import get_logger

logger = get_logger("cookies")


def load_cookies(cookies_file: str | Path) -> List[Dict[str, Any]]:
    """
    Load cookies from a JSON file exported from browser.
    
    The cookie file should be an array of cookie objects with at minimum:
    - name: Cookie name
    - value: Cookie value
    - domain: Cookie domain (e.g., ".x.com")
    
    Returns:
        List of cookie dictionaries
    """
    path = Path(cookies_file)
    
    if not path.exists():
        logger.error(f"Cookies file not found: {path}")
        raise FileNotFoundError(f"Cookies file not found: {path}")
    
    with open(path) as f:
        cookies = json.load(f)
    
    # Validate cookies
    if not isinstance(cookies, list):
        raise ValueError("Cookies file must contain an array")
    
    # Check for essential cookies
    essential_cookies = {"auth_token", "ct0"}
    found_cookies = {c.get("name") for c in cookies}
    missing = essential_cookies - found_cookies
    
    if missing:
        logger.warning(f"Missing essential cookies: {missing}")
    
    # Normalize cookie format for Playwright
    normalized = []
    for cookie in cookies:
        # Ensure required fields
        if "name" not in cookie or "value" not in cookie:
            continue
        
        normalized_cookie = {
            "name": cookie["name"],
            "value": cookie["value"],
            "domain": cookie.get("domain", ".x.com"),
            "path": cookie.get("path", "/"),
        }
        
        # Playwright expects 'expires' or 'sameSite' but not 'expirationDate'
        if "expirationDate" in cookie:
            normalized_cookie["expires"] = cookie["expirationDate"]
        elif "expires" in cookie:
            normalized_cookie["expires"] = cookie["expires"]
        
        if "sameSite" in cookie:
            # Playwright expects capitalized values
            same_site = cookie["sameSite"]
            if isinstance(same_site, str):
                normalized_cookie["sameSite"] = same_site.capitalize()
        
        if cookie.get("httpOnly"):
            normalized_cookie["httpOnly"] = True
        
        if cookie.get("secure"):
            normalized_cookie["secure"] = True
        
        normalized.append(normalized_cookie)
    
    logger.info(f"Loaded {len(normalized)} cookies from {path}")
    return normalized


def save_cookies(cookies: List[Dict[str, Any]], cookies_file: str | Path):
    """Save cookies to a JSON file."""
    path = Path(cookies_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w") as f:
        json.dump(cookies, f, indent=2)
    
    logger.info(f"Saved {len(cookies)} cookies to {path}")
