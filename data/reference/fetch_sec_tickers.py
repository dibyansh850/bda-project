"""Download the official SEC company_tickers.json reference universe.

Usage:
    python data/reference/fetch_sec_tickers.py --email your.name@university.edu
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "company_tickers.json"


def fetch_sec_tickers(user_agent: str, output_path: Path) -> int:
    """Fetch SEC company_tickers.json with a compliant User-Agent header."""
    req = urllib.request.Request(
        SEC_TICKERS_URL,
        headers={
            "User-Agent": user_agent,
            "Accept-Encoding": "identity",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return len(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch SEC company_tickers.json")
    parser.add_argument(
        "--email",
        required=True,
        help="Contact email included in SEC User-Agent header (SEC policy).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output file path (default: {DEFAULT_OUT})",
    )
    args = parser.parse_args()
    ua = f"retail-attention-volatility-coursework/0.1 ({args.email})"
    count = fetch_sec_tickers(ua, args.output)
    print(f"Saved {count} SEC ticker records to {args.output}")


if __name__ == "__main__":
    main()
