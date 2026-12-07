"""Narrative sectors: coins that tend to move together on the same story.

The sector rule in ``signals`` counts how many peers of a coin break out on the same
or the previous day. The lists below are a starting point; put your own in
``~/.tradingagents/sectors.json`` (or the file named by ``TRADINGAGENTS_SECTORS``) as
``{"Sector name": ["COIN", ...]}``, which then replaces them.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_SECTORS: dict[str, list[str]] = {
    # Rallied together on the NSA post-quantum warning of 2 December 2026.
    "Post-Quanten": ["ALGO", "QRL", "STRK", "ZEC", "QANX", "NEAR", "CELL", "ABEL"],
    "KI": ["TAO", "FET", "RENDER", "NEAR", "VIRTUAL", "AKT", "AR"],
    "Interoperabilität": ["QNT", "LINK", "DOT", "ATOM", "AXL", "ZRO"],
    "Layer 1": ["SOL", "AVAX", "SUI", "APT", "SEI", "ADA", "TON"],
    "Layer 2": ["ARB", "OP", "STRK", "POL", "MNT", "IMX"],
    "DeFi": ["UNI", "AAVE", "CRV", "LDO", "PENDLE", "COMP", "SKY"],
    "Privacy": ["XMR", "ZEC", "DASH", "ARRR", "SCRT"],
    "RWA": ["ONDO", "POLYX", "CFG", "OM", "PLUME"],
    "Memecoins": ["DOGE", "SHIB", "PEPE", "WIF", "BONK", "FLOKI"],
}

MAX_PEERS = 8


def sectors_file() -> Path:
    return Path(os.environ.get("TRADINGAGENTS_SECTORS") or Path.home() / ".tradingagents" / "sectors.json")


def load_sectors() -> dict[str, list[str]]:
    path = sectors_file()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {str(name): [str(c).upper() for c in coins] for name, coins in data.items()}
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            logger.warning("Sektordatei %s nicht lesbar, nehme die Standardliste: %s", path, exc)
    return DEFAULT_SECTORS


def peers(coin: str, sectors: dict[str, list[str]] | None = None) -> tuple[list[str], list[str]]:
    """The sectors a coin belongs to and up to ``MAX_PEERS`` other coins from them."""
    coin = coin.upper()
    sectors = sectors if sectors is not None else load_sectors()
    names = [name for name, coins in sectors.items() if coin in coins]
    found: list[str] = []
    for name in names:
        for other in sectors[name]:
            if other != coin and other not in found:
                found.append(other)
    return names, found[:MAX_PEERS]
