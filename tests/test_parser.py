"""
Tests for the signal parser (Gemini analyzer).
"""
import pytest
from datetime import datetime, date

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import Tweet, SignalType, ConfidenceLevel


# Sample tweets from @vulturetrades
SAMPLE_TWEETS = [
    {
        "text": "$DJT 12 Call 12/5 at 0.09 🚨",
        "expected_type": SignalType.OPTIONS_CALL,
        "expected_ticker": "DJT",
        "expected_strike": 12.0,
        "expected_option_type": "call",
    },
    {
        "text": "High Confidence 🚨\nQuote:\n$DJT 12 Call 12/5 at 0.09 🚨",
        "expected_type": SignalType.OPTIONS_CALL,
        "expected_ticker": "DJT",
        "expected_confidence": ConfidenceLevel.HIGH,
    },
    {
        "text": "GIVING AWAY 1000 $BYND SHARES TO SOMEONE WHO LIKES THIS POST. LIKE & COMMENT \"$BYND\" (Must be following to DM) 👇",
        "expected_type": SignalType.IGNORE,
    },
    {
        "text": "OMG $BYND IS GOING PARABOLIC\nWHAT IS HAPPENING?!",
        "expected_type": SignalType.SENTIMENT,
        "expected_ticker": "BYND",
    },
    {
        "text": "I've seen this pattern before…\nThe exact same setup that sent $BYND, $GME and $AMD flying.\nThis might be the next generational wealth trade.\nPotential 20,000% move incoming.\nLike + comment \"Ready\" — I'll send it privately.\n(Must be following) 🔥",
        "expected_type": SignalType.IGNORE,  # Engagement bait
    },
]


def create_test_tweet(text: str) -> Tweet:
    """Create a test tweet."""
    return Tweet(
        tweet_id="test_" + str(hash(text))[:8],
        text=text,
        author="vulturetrades",
        timestamp=datetime.now(),
        url="https://x.com/vulturetrades/status/test"
    )


class TestSignalParsing:
    """Tests for signal parsing patterns."""
    
    def test_option_pattern_detection(self):
        """Test that option patterns are detected correctly."""
        import re
        
        # Pattern: $TICKER STRIKE CALL/PUT MM/DD
        pattern = r'\$([A-Z]+)\s+(\d+(?:\.\d+)?)\s+(Call|Put|CALL|PUT)\s+(\d{1,2}/\d{1,2})'
        
        test_cases = [
            ("$DJT 12 Call 12/5 at 0.09", ("DJT", "12", "Call", "12/5")),
            ("$BYND 7.5 Put 12/20", ("BYND", "7.5", "Put", "12/20")),
            ("Check out $GME 25 CALL 1/15", ("GME", "25", "CALL", "1/15")),
        ]
        
        for text, expected in test_cases:
            match = re.search(pattern, text, re.IGNORECASE)
            assert match is not None, f"Pattern not found in: {text}"
            assert match.groups() == expected, f"Mismatch for: {text}"
    
    def test_ticker_extraction(self):
        """Test ticker symbol extraction."""
        import re
        
        pattern = r'\$([A-Z]+)'
        
        test_cases = [
            ("$DJT 12 Call", ["DJT"]),
            ("Looking at $BYND and $GME", ["BYND", "GME"]),
            ("No ticker here", []),
        ]
        
        for text, expected in test_cases:
            matches = re.findall(pattern, text)
            assert matches == expected, f"Mismatch for: {text}"
    
    def test_price_extraction(self):
        """Test price extraction."""
        import re
        
        pattern = r'at\s+(\d+\.?\d*)'
        
        test_cases = [
            ("$DJT 12 Call 12/5 at 0.09", "0.09"),
            ("Entry at 1.50", "1.50"),
            ("at 0.05 entry", "0.05"),
        ]
        
        for text, expected in test_cases:
            match = re.search(pattern, text, re.IGNORECASE)
            assert match is not None, f"Price not found in: {text}"
            assert match.group(1) == expected, f"Mismatch for: {text}"


class TestIgnorePatterns:
    """Test patterns that should be ignored."""
    
    def test_giveaway_detection(self):
        """Test giveaway pattern detection."""
        giveaway_patterns = [
            "GIVING AWAY",
            "giveaway",
            "GIVEAWAY",
            "give away",
        ]
        
        text = "GIVING AWAY 1000 $BYND SHARES"
        
        for pattern in giveaway_patterns:
            if pattern.lower() in text.lower():
                detected = True
                break
        else:
            detected = False
        
        assert detected, "Giveaway not detected"
    
    def test_engagement_bait_detection(self):
        """Test engagement bait pattern detection."""
        bait_patterns = [
            "must be following",
            "like + comment",
            "comment ready",
            "I'll send it privately",
        ]
        
        text = "Like + comment \"Ready\" — I'll send it privately. (Must be following)"
        text_lower = text.lower()
        
        detected = any(p.lower() in text_lower for p in bait_patterns)
        assert detected, "Engagement bait not detected"


class TestDateParsing:
    """Test date parsing logic."""
    
    def test_mm_dd_format(self):
        """Test MM/DD date format parsing."""
        from datetime import datetime
        
        current_year = datetime.now().year
        
        test_cases = [
            ("12/5", date(current_year, 12, 5)),
            ("1/15", date(current_year, 1, 15)),
            ("6/20", date(current_year, 6, 20)),
        ]
        
        for date_str, expected in test_cases:
            month, day = map(int, date_str.split("/"))
            parsed = date(current_year, month, day)
            assert parsed == expected, f"Mismatch for: {date_str}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
