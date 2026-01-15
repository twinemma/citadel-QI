import time
import logging
import pandas as pd
import numpy as np
from RotmanInteractiveTraderApi import (
    RotmanInteractiveTraderApi,
    OrderAction,
    OrderType
)
from settings import settings


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def calculate_historical_stats(
    csv_path: str,
    pairs: List[Tuple[str, str]],
    n_days: int = 60,
    multiplier: float = 2.0,
) -> Dict[Tuple[str, str], dict]:
    """
    For each (sec1, sec2):
      - For each day:
          spread_t = (p1_t / p1_day0) - (p2_t / p2_day0)
          compute daily mean/std for each side
      - Average daily means and daily stds across days
      - Compute thresholds:
            neg_threshold = neg_mean - multiplier * neg_std
            pos_threshold = pos_mean + multiplier * pos_std
    """
    df = pd.read_csv(csv_path)

    # Drop unnamed index column if present
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(columns=[df.columns[0]])

    if "day" not in df.columns or "timestep" not in df.columns:
        raise ValueError("CSV must contain 'day' and 'timestep' columns")

    df = df.sort_values(["day", "timestep"], kind="mergesort")

    # Select last n_days
    days = np.array(sorted(df["day"].unique()))
    days_used = days[-n_days:] if len(days) >= n_days else days
    df = df[df["day"].isin(days_used)]

    stats: Dict[Tuple[str, str], dict] = {}

    for sec1, sec2 in pairs:
        daily_means, daily_stds = [], []
        for _, g in df.groupby("day", sort=True):
            # Use group data (g) for each day, not the full dataframe (df)
            p1 = g[sec1].to_numpy(dtype=float)
            p2 = g[sec2].to_numpy(dtype=float)

            # Normalize by first price of that day
            np1 = p1 / p1[0]
            np2 = p2 / p2[0]
            spread = np1 - np2

            # Compute daily mean and std
            daily_means.append(np.mean(spread))
            daily_stds.append(np.std(spread))

        # Average daily means and daily stds across days
        stats[(sec1, sec2)] = {
            "mean": np.mean(daily_means),
            "std": np.mean(daily_stds)
        }
    return stats



class PairsTradingStrategy:
    def __init__(
        self,
        api: RotmanInteractiveTraderApi,
        pairs: list[tuple[str, str]],  # e.g., [('IND', 'DDD'), ('AAA', 'DDD')]
        spread_stats: dict[tuple[str, str], dict],  # precalculated mean/std for each pair
        z_entry_threshold: float = 1.75,  # entry threshold between 1.5 and 2.0 sigma
        z_exit_threshold: float = 0.0,  # exit threshold (0 = mean reversion to center)
        trade_quantity: int = 100,
        poll_interval: float = 0.1,
        z_step: float = 0.3,
        max_position: int = 99_999,
        # Exponential z-score threshold parameters
        z_entry_min: float = 1.0,  # minimum entry threshold
        z_entry_max: float = 1.5,  # maximum entry threshold
        z_exit_min: float = 0.3,   # minimum exit threshold
        z_exit_max: float = 0.5,   # maximum exit threshold
        z_exp_rate: float = 0.05,   # exponentiation rate for threshold increase
        # Rolling window parameters
        use_rolling_window: bool = True,  # if True, use rolling window; if False, use historical stats
        rolling_window_size: int = 60,    # number of ticks to use for rolling mean/std
        rolling_min_samples: int = 60,    # minimum samples before using rolling stats
    ):
        self.api = api
        self.pairs = pairs
        self.spread_stats = spread_stats
        self.z_entry_threshold = z_entry_threshold
        self.z_exit_threshold = z_exit_threshold
        self.trade_quantity = trade_quantity
        self.poll_interval = poll_interval
        self.z_step_in = 0.05
        self.z_step_out = 0.10
        self.max_position = max_position
        self.min_trade_qty = 1_000
        self.max_trade_qty = 10_000
        self.z_ramp = 1.0
        self.positions: dict[tuple[str, str], int] = {pair: 0 for pair in pairs}
        self.pnl_baseline_nlv: float | None = None
        self.pnl_liq_threshold_net = 7_000_000.0
        self.pnl_liq_threshold_gross = 30_000_000.0
        self.liquidated = False

        # Exponential z-score threshold parameters
        self.z_entry_min = z_entry_min
        self.z_entry_max = z_entry_max
        self.z_exit_min = z_exit_min
        self.z_exit_max = z_exit_max
        self.z_exp_rate = z_exp_rate
        self.tick_count = 0  # track ticks for exponential threshold calculation

        # Rolling window parameters
        self.use_rolling_window = use_rolling_window
        self.rolling_window_size = rolling_window_size
        self.rolling_min_samples = rolling_min_samples
        # Spread history for each pair: stores recent spread values
        self.spread_history: dict[tuple[str, str], list[float]] = {pair: [] for pair in pairs}

        # Track initial prices for normalization (reset each period)
        self.initial_prices: dict[str, float] = {}
        self.rungs: dict[tuple[str, str], int] = {pair: 0 for pair in pairs}

        # Track current positions for each pair
        self.positions: dict[tuple[str, str], int] = {pair: 0 for pair in pairs}

        # Last tick processed
        self.last_tick = -1
        self.current_period = -1
    def trade_qty_from_z(self, z: float, *, mode: str = "in") -> int:
        """
        Exponential ramp sizing.

        mode="in": aggressive sizing for scale-in / entries
        mode="out": gentler sizing for scale-out
        """
        z_abs = abs(z)
        if z_abs <= self.z_entry_threshold:
            return self.min_trade_qty

        exceed = z_abs - self.z_entry_threshold
        k = self.z_ramp
        ramp = 1.0 - np.exp(-k * exceed)

        qty = self.min_trade_qty + ramp * (self.max_trade_qty - self.min_trade_qty)
        return int(round(qty))

    def get_dynamic_z_thresholds(self) -> tuple[float, float]:
        """
        Calculate exponentially increasing z-score thresholds based on tick count.
        Returns (entry_threshold, exit_threshold).

        The thresholds increase exponentially from min to max over time:
        threshold = min + (max - min) * (1 - exp(-rate * tick_count))
        """
        exp_factor = 1.0 - np.exp(-self.z_exp_rate * self.tick_count)

        entry_threshold = self.z_entry_min + (self.z_entry_max - self.z_entry_min) * exp_factor
        exit_threshold = self.z_exit_min + (self.z_exit_max - self.z_exit_min) * exp_factor

        return entry_threshold, exit_threshold

    def record_spread(self, pair: tuple[str, str], spread: float) -> None:
        """
        Record a spread value to the rolling window history for a pair.
        Maintains a fixed-size window by removing oldest values when full.
        """
        history = self.spread_history[pair]
        history.append(spread)
        # Keep only the most recent rolling_window_size values
        if len(history) > self.rolling_window_size:
            self.spread_history[pair] = history[-self.rolling_window_size:]

    def get_rolling_stats(self, pair: tuple[str, str]) -> tuple[float, float] | None:
        """
        Calculate mean and std from the rolling window history.
        Returns None if not enough samples yet.
        """
        history = self.spread_history[pair]
        if len(history) < self.rolling_min_samples:
            return None

        arr = np.array(history)
        return float(np.mean(arr)), float(np.std(arr))

    def compute_pnl_net_gross(self) -> tuple[float, float, float, float]:
        """
        Returns: (pnl, nlv, net_exposure, gross_exposure)

        - nlv from /trader
        - net/gross from /limits (the 'name' is typically 'TRADER' or similar; we take the max magnitude)
        """
        trader = self.api.get_trader()
        nlv = float(trader["nlv"])

        if self.pnl_baseline_nlv is None:
            self.pnl_baseline_nlv = nlv
        pnl = nlv - self.pnl_baseline_nlv

        limits = self.api.get_limits()

        # RIT often has a single relevant limit row; to be safe take the row with largest gross_limit
        # and use its net/gross fields.
        best = max(limits.values(), key=lambda x: float(x.get("gross_limit", 0.0)))
        net_exposure = float(best["net"])
        gross_exposure = float(best["gross"])

        return pnl, nlv, net_exposure, gross_exposure


    def liquidate_all_positions(self) -> None:
        """
        Liquidate all positions. Tries full position size first, falls back to smaller chunks if rejected.
        """
        if self.liquidated:
            return

        logging.warning("LIQUIDATION: flattening all positions.")

        try:
            self.api.cancel_all_orders()
        except Exception as e:
            logging.error(f"Cancel all orders failed: {e}")

        portfolio = self.api.get_portfolio()

        for sym, sec in portfolio.items():
            pos = float(sec.get("position", 0.0))
            if pos == 0:
                continue

            action = OrderAction.SELL if pos > 0 else OrderAction.BUY
            remaining = int(abs(pos))

            # Try full position first, then chunk down if rejected
            chunk_size = remaining
            while remaining > 0 and chunk_size >= 100:
                qty = min(remaining, chunk_size)
                try:
                    logging.warning(f"LIQUIDATE {sym}: {action.value} {qty}")
                    self.api.place_order(sym, OrderType.MARKET, qty, action)
                    remaining -= qty
                except Exception as e:
                    logging.error(f"LIQUIDATION rejected for {sym} qty={qty}: {e}")
                    chunk_size = chunk_size // 2  # try smaller chunks

        # Reset internal state
        self.liquidated = True
        for p in self.positions:
            self.positions[p] = 0
        for p in self.rungs:
            self.rungs[p] = 0

        logging.warning("LIQUIDATION complete.")



    def get_normalized_spread(self, sec1: str, sec2: str, portfolio: dict) -> float | None:
        """Calculate normalized spread: np1 - np2 where np = price / initial_price"""
        p1 = portfolio[sec1]['last']
        p2 = portfolio[sec2]['last']

        # Skip if prices are zero or invalid
        if p1 == 0 or p2 == 0:
            return None

        # Initialize prices if not set
        if sec1 not in self.initial_prices:
            self.initial_prices[sec1] = p1
        if sec2 not in self.initial_prices:
            self.initial_prices[sec2] = p2

        # Skip if initial prices are zero
        if self.initial_prices[sec1] == 0 or self.initial_prices[sec2] == 0:
            return None

        np1 = p1 / self.initial_prices[sec1]
        np2 = p2 / self.initial_prices[sec2]

        return np1 - np2

    def calculate_z_score(self, pair: tuple[str, str], current_spread: float) -> float | None:
        """
        Calculate z-score using either rolling window stats or historical stats.
        If use_rolling_window is True and we have enough samples, use rolling stats.
        Otherwise, fall back to historical stats.
        """
        mean: float | None = None
        std: float | None = None

        if self.use_rolling_window:
            rolling = self.get_rolling_stats(pair)
            if rolling is not None:
                mean, std = rolling

        # Fall back to historical stats if rolling not available or not enabled
        if mean is None or std is None:
            stats = self.spread_stats.get(pair)
            if stats is None:
                return None
            mean = stats['mean']
            std = stats['std']

        if std == 0:
            return 0.0

        return (current_spread - mean) / std

    def execute_pair_trade(self, sec1: str, sec2: str, action: str, quantity:int):
        """
        Execute a pairs trade:
        - LONG spread: buy sec1, sell sec2
        - SHORT spread: sell sec1, buy sec2
        """
        try:
            if action == 'LONG':
                logging.info(f"LONG spread {sec1}-{sec2}: BUY {sec1}, SELL {sec2}")
                self.api.place_order(sec1, OrderType.MARKET, quantity, OrderAction.BUY)
                self.api.place_order(sec2, OrderType.MARKET, quantity, OrderAction.SELL)
            elif action == 'SHORT':
                logging.info(f"SHORT spread {sec1}-{sec2}: SELL {sec1}, BUY {sec2}")
                self.api.place_order(sec1, OrderType.MARKET, quantity, OrderAction.SELL)
                self.api.place_order(sec2, OrderType.MARKET, quantity, OrderAction.BUY)
            elif action == 'CLOSE_LONG':
                logging.info(f"CLOSE LONG spread {sec1}-{sec2}: SELL {sec1}, BUY {sec2}")
                self.api.place_order(sec1, OrderType.MARKET, quantity, OrderAction.SELL)
                self.api.place_order(sec2, OrderType.MARKET, quantity, OrderAction.BUY)
            elif action == 'CLOSE_SHORT':
                logging.info(f"CLOSE SHORT spread {sec1}-{sec2}: BUY {sec1}, SELL {sec2}")
                self.api.place_order(sec1, OrderType.MARKET, quantity, OrderAction.BUY)
                self.api.place_order(sec2, OrderType.MARKET, quantity, OrderAction.SELL)
        except Exception as e:
            logging.error(f"Error executing trade: {e}")

    def process_pair(self, pair: tuple[str, str], portfolio: dict) -> None:
        sec1, sec2 = pair
        net_shares = int(self.positions[pair])
        rungs = int(self.rungs[pair])

        spread = self.get_normalized_spread(sec1, sec2, portfolio)
        if spread is None:
            return

        # Record spread for rolling window calculation
        self.record_spread(pair, spread)

        z = self.calculate_z_score(pair, spread)
        if z is None or not np.isfinite(z):
            return

        # Use dynamic exponentially increasing thresholds
        entry, exit_thresh = self.get_dynamic_z_thresholds()
        step_in = float(self.z_step_in)
        step_out = float(self.z_step_out)

        qty_in = int(self.trade_qty_from_z(z, mode="in"))
        qty_out = int(self.trade_qty_from_z(z, mode="out"))
        qty_in = max(1, min(qty_in, int(self.max_trade_qty)))
        qty_out = max(1, min(qty_out, int(self.max_trade_qty)))

        logging.info(
            f"{sec1}-{sec2}: spread={spread:.6f}, z={z:.4f}, "
            f"net_shares={net_shares}, rungs={rungs}, qty_in={qty_in}, qty_out={qty_out}"
        )

        # ONE-ACTION-PER-TICK rule: after any trade, return immediately.
        # ------------------------------------------------------------

        # Hard cap

        # Flip handling (flatten)
        if net_shares > 0 and z > 0:
            logging.info(f"{sec1}-{sec2}: FLIP (LONG but z>0). Flattening.")
            self.liquidate_all_positions()
            self.liquidated = False
            return
        if net_shares < 0 and z < 0:
            logging.info(f"{sec1}-{sec2}: FLIP (SHORT but z<0). Flattening.")
            self.liquidate_all_positions()
            self.liquidated = False
            return

        # Entry
        if net_shares == 0:
            if z >= entry:
                qty = min(qty_in, self.max_position)
                self.execute_pair_trade(sec1, sec2, "SHORT", qty)
                self.positions[pair] = -qty
                self.rungs[pair] = 1
                return
            if z <= -entry:
                qty = min(qty_in, self.max_position)
                self.execute_pair_trade(sec1, sec2, "LONG", qty)
                self.positions[pair] = qty
                self.rungs[pair] = 1
                return
            return  # no trade

        # LONG management
        if net_shares > 0:
            # Scale-in (aggressive)
            next_add_level = -(entry + max(rungs - 1, 0) * step_in)
            if z <= next_add_level:
                remaining = self.max_position - net_shares
                if remaining <= 0:
                    self.liquidate_all_positions()
                    self.liquidated = False
                    return
                add_qty = min(qty_in, remaining)
                self.execute_pair_trade(sec1, sec2, "LONG", add_qty)
                self.positions[pair] = net_shares + add_qty
                self.rungs[pair] = rungs + 1
                return  # stop here this tick

            # Scale-out (less aggressive)
            if rungs >= 2:
                top_mag = entry + (rungs - 1) * step_in
                unwind_mag = top_mag - step_out
                if z >= -unwind_mag:
                    close_qty = min(qty_out, net_shares)
                    if close_qty > 0:
                        self.execute_pair_trade(sec1, sec2, "CLOSE_LONG", close_qty)
                        self.positions[pair] = net_shares - close_qty
                        self.rungs[pair] = max(1, rungs - 1) if (net_shares - close_qty) > 0 else 0
                        return

            # Full exit (using dynamic exit threshold)
            if z >= -exit_thresh:
                self.liquidate_all_positions()
                self.liquidated = False
                return

            return

        # SHORT management (net_shares < 0)
        abs_shares = abs(net_shares)

        next_add_level = (entry + max(rungs - 1, 0) * step_in)
        if z >= next_add_level:
            remaining = self.max_position - abs_shares
            if remaining <= 0:
                self.liquidate_all_positions()
                self.liquidated = False
                return
            add_qty = min(qty_in, remaining)
            self.execute_pair_trade(sec1, sec2, "SHORT", add_qty)
            self.positions[pair] = net_shares - add_qty
            self.rungs[pair] = rungs + 1
            return  # stop here this tick

        if rungs >= 2:
            top_mag = entry + (rungs - 1) * step_in
            unwind_mag = top_mag - step_out
            if z <= unwind_mag:
                close_qty = min(qty_out, abs_shares)
                if close_qty > 0:
                    self.execute_pair_trade(sec1, sec2, "CLOSE_SHORT", close_qty)
                    new_net = net_shares + close_qty
                    self.positions[pair] = new_net
                    self.rungs[pair] = max(1, rungs - 1) if abs(new_net) > 0 else 0
                    return

        # Full exit (using dynamic exit threshold)
        if z <= exit_thresh:
            self.liquidate_all_positions()
            self.liquidated = False
            return




    def run(self):
        """Main trading loop"""
        logging.info(f"Starting pairs trading strategy")
        logging.info(f"Pairs: {[f'{p[0]}-{p[1]}' for p in self.pairs]}")
        logging.info(f"Z-entry threshold: {self.z_entry_threshold}")
        logging.info(f"Z-exit threshold: {self.z_exit_threshold}")

        while True:
            portfolio = self.api.get_portfolio()
            try:
                case = self.api.get_case()

                if case['status'] != 'ACTIVE':
                    logging.debug("Market not active, waiting...")
                    time.sleep(1)
                    continue

                current_tick = case['tick']
                current_period = case['period']

                # if (pnl > 0) and (abs(net_expo) >= self.pnl_liq_threshold_net or gross_expo >= self.pnl_liq_threshold_gross):
                #     logging.warning(
                #         f"RISK TRIGGER: pnl>0 and (|net|>=10M or gross>=50M). "
                #         f"pnl={pnl:,.2f}, net={net_expo:,.2f}, gross={gross_expo:,.2f}"
                #     )
                #     self.liquidate_all_positions()
                #     time.sleep(self.poll_interval)
                #     continue

                # If already liquidated, stop trading further
                # if self.liquidated:
                #     self.liquidated = False
                #     time.sleep(self.poll_interval)

                # Check for new period
                if current_period != self.current_period:
                    self.current_period = current_period
                # Skip if same tick
                if current_tick == self.last_tick:
                    time.sleep(self.poll_interval)
                    continue
                self.last_tick = current_tick
                # Increment tick count for dynamic threshold calculation
                self.tick_count += 1

                # Get current portfolio/prices
                pnl, nlv, net_expo, gross_expo = self.compute_pnl_net_gross()

                # Get current dynamic thresholds for logging
                entry_thresh, exit_thresh = self.get_dynamic_z_thresholds()
                logging.info(
                    f"RISK tick={current_tick} pnl={pnl:,.2f} nlv={nlv:,.2f} "
                    f"net_exposure={net_expo:,.2f} gross_exposure={gross_expo:,.2f} "
                    f"z_entry={entry_thresh:.3f} z_exit={exit_thresh:.3f}"
                )

                # Process each pair
                for pair in self.pairs:
                    self.process_pair(pair, portfolio)

                time.sleep(self.poll_interval)

            except KeyboardInterrupt:
                logging.info("Shutting down...")
                break
            except Exception as e:
                logging.error(f"Error in main loop: {e}")
                time.sleep(1)


if __name__ == '__main__':
    # Define pairs to trade
    PAIRS = [
        ('IND', 'AAA'),
        ('AAA', 'DDD'),
        ('IND', 'DDD'),
    ]

    # Calculate historical stats from CSV
    SPREAD_STATS = calculate_historical_stats('historical_data_compiled.csv', PAIRS)

    # Strategy parameters (tune these based on backtesting)
    Z_ENTRY_THRESHOLD = 2.2 # Entry threshold (between 1.5 and 2.0)
    Z_EXIT_THRESHOLD = 1.7    # Exit threshold (0 = mean reversion to center)
    TRADE_QUANTITY = 10000    # Number of shares per trade
    Z_STEP = 0.1
    api = RotmanInteractiveTraderApi(
        api_key=settings["api_key"], api_host=settings["api_host"]
    )

    strategy = PairsTradingStrategy(
        api=api,
        pairs=PAIRS,
        spread_stats=SPREAD_STATS,
        z_entry_threshold=Z_ENTRY_THRESHOLD,
        z_exit_threshold=Z_EXIT_THRESHOLD,
        trade_quantity=TRADE_QUANTITY,
        z_step=Z_STEP
    )

    strategy.run()
