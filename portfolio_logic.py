"""
Portfolio Analysis and Allocation Logic

Adds:
- exclusions by id/name/symbol
- desired_n_assets
- max_stables (default 1)
- prefer_low_cap + prefer_good_volume filtering/scoring
- DefiLlama fundamentals score (TVL + TVL change)
"""

from __future__ import annotations
from typing import Dict, List, Optional, Set, Tuple


STABLE_SYMBOLS = {
    "USDT", "USDC", "DAI", "TUSD", "FDUSD", "USDE", "USDS", "PYUSD", "FRAX", "LUSD"
}


class PortfolioAnalyzer:
    def __init__(self, market_data_fetcher):
        self.market_data = market_data_fetcher

    def _matches_exclusion(self, coin: Dict, exclusions_terms: Set[str]) -> bool:
        if not exclusions_terms:
            return False
        cid = str(coin.get("id") or "").lower()
        sym = str(coin.get("symbol") or "").lower()
        name = str(coin.get("name") or "").lower()
        for term in exclusions_terms:
            term = term.strip().lower()
            if not term:
                continue
            if term == sym:
                return True
            if term in cid or term in name:
                return True
        return False

    def _build_defillama_index(self, protocols: List[Dict]) -> Tuple[dict, dict]:
        """
        Build indices:
        - by symbol (upper) -> best protocol
        - by name (lower) -> best protocol
        """
        by_symbol = {}
        by_name = {}
        for p in protocols or []:
            sym = (p.get("symbol") or "").upper().strip()
            name = (p.get("name") or "").strip()
            tvl = float(p.get("tvl") or 0.0)
            if sym:
                # keep the highest TVL protocol for that symbol
                if sym not in by_symbol or tvl > float(by_symbol[sym].get("tvl") or 0):
                    by_symbol[sym] = p
            if name:
                key = name.lower()
                if key not in by_name or tvl > float(by_name[key].get("tvl") or 0):
                    by_name[key] = p
        return by_symbol, by_name

    def _match_defillama_protocol(self, coin: Dict, idx_symbol: dict, idx_name: dict) -> Optional[Dict]:
        sym = (coin.get("symbol") or "").upper().strip()
        name = (coin.get("name") or "").strip()
        if sym and sym in idx_symbol:
            return idx_symbol[sym]
        if name:
            key = name.lower()
            if key in idx_name:
                return idx_name[key]
        return None

    def analyze_assets(
        self,
        budget: float,
        risk_level: str,
        time_horizon: str,
        market_data: List[Dict],
        trending_data: List[Dict],
        exclusions_terms: Optional[Set[str]] = None,
        prefer_low_cap: bool = False,
        prefer_good_volume: bool = False,
        defillama_protocols: Optional[List[Dict]] = None,
    ) -> Dict:
        exclusions_terms = exclusions_terms or set()
        scored_assets = []
        trending_ids = {coin.get("id") for coin in (trending_data or []) if coin.get("id")}

        idx_symbol, idx_name = self._build_defillama_index(defillama_protocols or [])

        # low-cap proxy using rank range (works with CoinGecko free list)
        low_cap_rank_min = 50
        low_cap_rank_max = 350

        for coin in (market_data or [])[:350]:
            if self._matches_exclusion(coin, exclusions_terms):
                continue

            rank = int(coin.get("market_cap_rank") or 999)
            if prefer_low_cap:
                if not (low_cap_rank_min <= rank <= low_cap_rank_max):
                    continue

            proto = self._match_defillama_protocol(coin, idx_symbol, idx_name)

            score_data = self._score_asset(
                coin=coin,
                risk_level=risk_level,
                time_horizon=time_horizon,
                is_trending=(coin.get("id") in trending_ids),
                prefer_good_volume=prefer_good_volume,
                defillama_protocol=proto,
            )

            if score_data["total_score"] > 0:
                scored_assets.append(score_data)

        scored_assets.sort(key=lambda x: x["total_score"], reverse=True)

        return {
            "scored_assets": scored_assets[:200],
            "market_condition": self._assess_market(market_data or []),
            "risk_level": risk_level,
            "time_horizon": time_horizon,
            "prefer_low_cap": prefer_low_cap,
            "prefer_good_volume": prefer_good_volume,
        }

    def _score_asset(
        self,
        coin: Dict,
        risk_level: str,
        time_horizon: str,
        is_trending: bool,
        prefer_good_volume: bool,
        defillama_protocol: Optional[Dict],
    ) -> Dict:
        scores = {
            "liquidity": 0.0,
            "momentum": 0.0,
            "stability": 0.0,
            "market_position": 0.0,
            "narrative": 0.0,
            "fundamentals": 0.0,  # from DefiLlama TVL
        }

        volume = float(coin.get("total_volume") or 0.0)
        market_cap = float(coin.get("market_cap") or 1.0)
        volume_ratio = volume / market_cap if market_cap > 0 else 0.0

        scores["liquidity"] = min(20.0, volume_ratio * 200.0)

        price_changes = {
            "24h": float(coin.get("price_change_percentage_24h") or 0.0),
            "7d": float(coin.get("price_change_percentage_7d_in_currency") or 0.0),
            "30d": float(coin.get("price_change_percentage_30d_in_currency") or 0.0),
        }

        if time_horizon == "short":
            momentum = price_changes["24h"] * 0.5 + price_changes["7d"] * 0.5
        elif time_horizon == "medium":
            momentum = price_changes["7d"] * 0.4 + price_changes["30d"] * 0.6
        else:
            momentum = price_changes["30d"]
        scores["momentum"] = max(-25.0, min(25.0, momentum))

        volatility = abs(price_changes["24h"]) + abs(price_changes["7d"] - price_changes["24h"])
        scores["stability"] = max(0.0, 20.0 - volatility * 0.5)

        rank = int(coin.get("market_cap_rank") or 999)
        if rank <= 5:
            scores["market_position"] = 20.0
        elif rank <= 10:
            scores["market_position"] = 15.0
        elif rank <= 20:
            scores["market_position"] = 10.0
        elif rank <= 50:
            scores["market_position"] = 5.0
        else:
            scores["market_position"] = 2.0

        if is_trending:
            scores["narrative"] = 15.0
        elif rank <= 10:
            scores["narrative"] = 10.0

        if prefer_good_volume:
            scores["liquidity"] *= 1.6

        # fundamentals via DefiLlama protocol TVL and change_7d
        proto_slug = None
        proto_tvl = 0.0
        proto_change_7d = 0.0
        proto_category = None

        if defillama_protocol:
            proto_slug = defillama_protocol.get("slug")
            proto_tvl = float(defillama_protocol.get("tvl") or 0.0)
            proto_change_7d = float(defillama_protocol.get("change_7d") or 0.0)
            proto_category = defillama_protocol.get("category")

            # TVL score (0..20-ish). Soft log-ish scaling:
            # >$1B TVL gets near max, $100M decent, <$10M low.
            if proto_tvl >= 1_000_000_000:
                tvl_score = 20.0
            elif proto_tvl >= 200_000_000:
                tvl_score = 14.0
            elif proto_tvl >= 50_000_000:
                tvl_score = 9.0
            elif proto_tvl >= 10_000_000:
                tvl_score = 5.0
            else:
                tvl_score = 2.0

            # reward positive 7d TVL change a bit
            change_bonus = max(-5.0, min(5.0, proto_change_7d / 5.0))
            scores["fundamentals"] = max(0.0, tvl_score + change_bonus)

        # risk multipliers
        risk_multipliers = {
            "low": {"liquidity": 1.5, "stability": 1.8, "market_position": 1.5, "fundamentals": 1.3},
            "medium": {"liquidity": 1.2, "momentum": 1.3, "market_position": 1.0, "fundamentals": 1.1},
            "high": {"momentum": 1.8, "narrative": 1.5, "liquidity": 0.8, "fundamentals": 0.9},
        }
        multipliers = risk_multipliers.get(risk_level, {})
        for key, mult in multipliers.items():
            scores[key] *= mult

        total_score = float(sum(scores.values()))
        sym = (coin.get("symbol") or "").upper()

        return {
            "id": coin.get("id"),
            "symbol": sym,
            "name": coin.get("name"),
            "price": float(coin.get("current_price") or 0.0),
            "market_cap_rank": rank,
            "is_stable": sym in STABLE_SYMBOLS,
            "defillama": {
                "slug": proto_slug,
                "tvl": proto_tvl,
                "change_7d": proto_change_7d,
                "category": proto_category,
            },
            "scores": scores,
            "total_score": total_score,
            "metrics": {
                "24h_change": price_changes["24h"],
                "7d_change": price_changes["7d"],
                "30d_change": price_changes["30d"],
                "volume_24h": volume,
                "market_cap": market_cap,
                "volume_ratio": volume_ratio,
            },
        }

    def _assess_market(self, market_data: List[Dict]) -> str:
        if not market_data:
            return "neutral"
        top = market_data[:10]
        avg_24h = sum(float(c.get("price_change_percentage_24h") or 0) for c in top) / len(top)
        avg_7d = sum(float(c.get("price_change_percentage_7d_in_currency") or 0) for c in top) / len(top)
        if avg_24h > 5 and avg_7d > 10:
            return "bullish"
        if avg_24h < -5 and avg_7d < -10:
            return "bearish"
        return "neutral"

    def generate_portfolio(
        self,
        budget: float,
        risk_level: str,
        analysis: Dict,
        exclusions_terms: Optional[Set[str]] = None,
        desired_n_assets: Optional[int] = None,
        max_stables: int = 1,
    ) -> Dict:
        exclusions_terms = exclusions_terms or set()
        scored_assets = analysis.get("scored_assets", [])

        if desired_n_assets is None:
            if budget < 500:
                n_assets = 3
            elif budget < 2000:
                n_assets = 4
            elif budget < 5000:
                n_assets = 5
            else:
                n_assets = 6
        else:
            n_assets = max(1, min(int(desired_n_assets), 25))

        selected = []
        stables_used = 0

        for a in scored_assets:
            if len(selected) >= n_assets:
                break
            if a.get("is_stable"):
                if stables_used >= max_stables:
                    continue
                stables_used += 1
            selected.append(a)

        if len(selected) < n_assets:
            for a in scored_assets:
                if len(selected) >= n_assets:
                    break
                if a in selected:
                    continue
                selected.append(a)

        total_scores = sum(a["total_score"] for a in selected) or 1.0
        allocations = []
        remaining = budget

        for i, asset in enumerate(selected):
            if i == len(selected) - 1:
                amount = remaining
            else:
                weight = asset["total_score"] / total_scores
                max_alloc = 0.35 if risk_level == "medium" else (0.30 if risk_level == "low" else 0.45)
                weight = min(weight, max_alloc)
                amount = budget * weight

            pct = (amount / budget) * 100
            price = float(asset.get("price") or 0)

            allocations.append(
                {
                    "id": asset.get("id"),
                    "asset": asset["symbol"],
                    "name": asset["name"],
                    "amount_usd": round(amount, 2),
                    "percentage": round(pct, 1),
                    "price": price,
                    "quantity": round(amount / price, 6) if price > 0 else 0,
                    "metrics": asset.get("metrics", {}),
                    "defillama": asset.get("defillama", {}),
                }
            )
            remaining -= amount

        return {
            "allocations": allocations,
            "total_budget": budget,
            "risk_level": risk_level,
            "n_assets": n_assets,
            "market_condition": analysis.get("market_condition", "neutral"),
        }
