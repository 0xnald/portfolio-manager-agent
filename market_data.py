"""
Market Data Fetcher - Multi-source with fallbacks
CoinGecko + DefiLlama public API (no key required)
"""

from __future__ import annotations

import os
import requests
from typing import Dict, List, Optional, Any
import time


class MarketDataFetcher:
    """Fetches crypto market data with graceful fallbacks + caching"""

    def __init__(self):
        self.coingecko_api_key = os.getenv("COINGECKO_API_KEY")
        self.coingecko_pro = os.getenv("COINGECKO_PRO", "false").lower() == "true"

        if self.coingecko_pro and self.coingecko_api_key:
            self.coingecko_base = "https://pro-api.coingecko.com/api/v3"
        else:
            self.coingecko_base = "https://api.coingecko.com/api/v3"

        # DefiLlama public API
        self.defillama_base = "https://api.llama.fi"

        self.cache: Dict[str, tuple[Any, float]] = {}
        self.cache_ttl = 300  # 5 minutes

    def _get_headers_coingecko(self) -> Dict[str, str]:
        headers = {"accept": "application/json"}
        if self.coingecko_api_key:
            if self.coingecko_pro:
                headers["x-cg-pro-api-key"] = self.coingecko_api_key
            else:
                headers["x-cg-demo-api-key"] = self.coingecko_api_key
        return headers

    def _cached_get_json(self, url: str, cache_key: str, headers: Optional[Dict[str, str]] = None) -> Optional[Any]:
        now = time.time()
        if cache_key in self.cache:
            data, ts = self.cache[cache_key]
            if now - ts < self.cache_ttl:
                return data

        try:
            r = requests.get(url, headers=headers, timeout=12)
            if r.status_code == 200:
                data = r.json()
                self.cache[cache_key] = (data, now)
                return data
            else:
                print(f"API error {r.status_code}: {url}")
                return None
        except Exception as e:
            print(f"Request failed: {e}")
            return None

    # ---------------- CoinGecko ----------------

    def get_market_overview(self) -> List[Dict]:
        """Top coins by market cap with key metrics"""
        url = f"{self.coingecko_base}/coins/markets"
        params = {
            "vs_currency": "usd",
            "order": "market_cap_desc",
            "per_page": 250,
            "page": 1,
            "sparkline": False,
            "price_change_percentage": "1h,24h,7d,30d",
        }
        param_str = "&".join(f"{k}={v}" for k, v in params.items())
        full_url = f"{url}?{param_str}"

        data = self._cached_get_json(full_url, "coingecko_market_overview", headers=self._get_headers_coingecko())
        if data is None:
            print("Using fallback market data")
            return self._get_fallback_data()
        return data

    def get_trending_coins(self) -> List[Dict]:
        url = f"{self.coingecko_base}/search/trending"
        data = self._cached_get_json(url, "coingecko_trending", headers=self._get_headers_coingecko())
        if data and "coins" in data:
            return [coin["item"] for coin in data["coins"]]
        return []

    # ---------------- DefiLlama ----------------

    def get_defillama_protocols(self) -> List[Dict]:
        """
        DefiLlama protocols list:
        https://api.llama.fi/protocols
        Contains: name, symbol (often), tvl, change_1d/change_7d/change_1m, chains, category, slug...
        """
        url = f"{self.defillama_base}/protocols"
        data = self._cached_get_json(url, "defillama_protocols")
        return data if isinstance(data, list) else []

    def get_defillama_chains(self) -> List[Dict]:
        """
        Optional chain TVL list:
        https://api.llama.fi/chains
        """
        url = f"{self.defillama_base}/chains"
        data = self._cached_get_json(url, "defillama_chains")
        return data if isinstance(data, list) else []

    # ---------------- fallback ----------------

    def _get_fallback_data(self) -> List[Dict]:
        return [
            {
                "id": "bitcoin",
                "symbol": "btc",
                "name": "Bitcoin",
                "current_price": 45000,
                "market_cap": 880000000000,
                "market_cap_rank": 1,
                "total_volume": 25000000000,
                "price_change_percentage_24h": 2.5,
                "price_change_percentage_7d_in_currency": 5.0,
                "price_change_percentage_30d_in_currency": 15.0,
            },
            {
                "id": "ethereum",
                "symbol": "eth",
                "name": "Ethereum",
                "current_price": 2500,
                "market_cap": 300000000000,
                "market_cap_rank": 2,
                "total_volume": 15000000000,
                "price_change_percentage_24h": 3.2,
                "price_change_percentage_7d_in_currency": 7.5,
                "price_change_percentage_30d_in_currency": 20.0,
            },
            {
                "id": "solana",
                "symbol": "sol",
                "name": "Solana",
                "current_price": 110,
                "market_cap": 45000000000,
                "market_cap_rank": 5,
                "total_volume": 3000000000,
                "price_change_percentage_24h": 5.5,
                "price_change_percentage_7d_in_currency": 12.0,
                "price_change_percentage_30d_in_currency": 35.0,
            },
        ]
