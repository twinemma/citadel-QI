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


def calculate_historical_stats(csv_path: str, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], dict]:
    """
    Calculate mean and std of normalized spread for each pair from historical data.
    Returns dict mapping pair -> {'mean': float, 'std': float}
    """
    df = pd.read_csv(csv_path)
    stats = {}

    for sec1, sec2 in pairs:
        curr_stats = []
        for chunk_idx in range(60):
            start_day = chunk_idx + 1
            end_day = start_day
            chunk_df = df[(df['day'] >= start_day) & (df['day'] <= end_day)]

            # Get price series
            p1 = chunk_df[sec1].values
            p2 = chunk_df[sec2].values
            # Normalize by initial price
            np1 = p1 / p1[0]
            np2 = p2 / p2[0]

            # Calculate spread
            spread = np1 - np2
            curr_stats.append(spread)
        
        stats[(sec1, sec2)] = {
            'mean': np.mean(spread),
            'std': np.std(spread)
        }
        logging.info(f"Historical stats for {sec1}-{sec2}: mean={stats[(sec1, sec2)]['mean']:.6f}, std={stats[(sec1, sec2)]['std']:.6f}")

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
        poll_interval: float = 0.1
    ):
        self.api = api
        self.pairs = pairs
        self.spread_stats = spread_stats
        self.z_entry_threshold = z_entry_threshold
        self.z_exit_threshold = z_exit_threshold
        self.trade_quantity = trade_quantity
        self.poll_interval = poll_interval

        # Track initial prices for normalization (reset each period)
        self.initial_prices: dict[str, float] = {}

        # Track current positions for each pair
        self.positions: dict[tuple[str, str], int] = {pair: 0 for pair in pairs}

        # Last tick processed
        self.last_tick = -1
        self.current_period = -1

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
        """Calculate z-score using precalculated historical mean and std"""
        stats = self.spread_stats.get(pair)
        if stats is None:
            return None

        mean = stats['mean']
        std = stats['std']

        if std == 0:
            return 0.0

        return (current_spread - mean) / std

    def execute_pair_trade(self, sec1: str, sec2: str, action: str):
        """
        Execute a pairs trade:
        - LONG spread: buy sec1, sell sec2
        - SHORT spread: sell sec1, buy sec2
        """
        try:
            if action == 'LONG':
                logging.info(f"LONG spread {sec1}-{sec2}: BUY {sec1}, SELL {sec2}")
                self.api.place_order(sec1, OrderType.MARKET, self.trade_quantity, OrderAction.BUY)
                self.api.place_order(sec2, OrderType.MARKET, self.trade_quantity, OrderAction.SELL)
            elif action == 'SHORT':
                logging.info(f"SHORT spread {sec1}-{sec2}: SELL {sec1}, BUY {sec2}")
                self.api.place_order(sec1, OrderType.MARKET, self.trade_quantity, OrderAction.SELL)
                self.api.place_order(sec2, OrderType.MARKET, self.trade_quantity, OrderAction.BUY)
            elif action == 'CLOSE_LONG':
                logging.info(f"CLOSE LONG spread {sec1}-{sec2}: SELL {sec1}, BUY {sec2}")
                self.api.place_order(sec1, OrderType.MARKET, self.trade_quantity, OrderAction.SELL)
                self.api.place_order(sec2, OrderType.MARKET, self.trade_quantity, OrderAction.BUY)
            elif action == 'CLOSE_SHORT':
                logging.info(f"CLOSE SHORT spread {sec1}-{sec2}: BUY {sec1}, SELL {sec2}")
                self.api.place_order(sec1, OrderType.MARKET, self.trade_quantity, OrderAction.BUY)
                self.api.place_order(sec2, OrderType.MARKET, self.trade_quantity, OrderAction.SELL)
        except Exception as e:
            logging.error(f"Error executing trade: {e}")

    def process_pair(
        self,
        pair: tuple[str, str],
        portfolio: dict
    ) -> None:
        """Process a single pair and update its position"""
        sec1, sec2 = pair
        position = self.positions[pair]

        spread = self.get_normalized_spread(sec1, sec2, portfolio)
        if spread is None:
            logging.warning(f"{sec1}-{sec2}: Invalid prices, skipping")
            return

        z = self.calculate_z_score(pair, spread)

        if z is None:
            logging.warning(f"{sec1}-{sec2}: No historical stats available")
            return

        logging.info(f"{sec1}-{sec2}: spread={spread:.6f}, z={z:.4f}, position={position}")

        # Trading logic based on z-score using absolute values
        abs_z = abs(z)

        if position == 0:
            # No position - look for entry when |z| > entry_threshold
            if abs_z > self.z_entry_threshold:
                if z > 0:
                    # Positive z -> SHORT spread (sell sec1, buy sec2)
                    self.execute_pair_trade(sec1, sec2, 'SHORT')
                    self.positions[pair] = -1
                else:
                    # Negative z -> LONG spread (buy sec1, sell sec2)
                    self.execute_pair_trade(sec1, sec2, 'LONG')
                    self.positions[pair] = 1
        elif position > 0:
            # Currently LONG spread (entered when z was negative)
            # Exit when z rises back up to >= -exit_threshold (toward zero or above)
            if z >= -self.z_exit_threshold:
                self.execute_pair_trade(sec1, sec2, 'CLOSE_LONG')
                self.positions[pair] = 0
        elif position < 0:
            # Currently SHORT spread (entered when z was positive)
            # Exit when z falls back down to <= exit_threshold (toward zero or below)
            if z <= self.z_exit_threshold:
                self.execute_pair_trade(sec1, sec2, 'CLOSE_SHORT')
                self.positions[pair] = 0

    def reset_period(self):
        """Reset state for new trading period"""
        self.initial_prices = {}
        for pair in self.pairs:
            self.positions[pair] = 0
        logging.info("Reset for new period")

    def run(self):
        """Main trading loop"""
        logging.info(f"Starting pairs trading strategy")
        logging.info(f"Pairs: {[f'{p[0]}-{p[1]}' for p in self.pairs]}")
        logging.info(f"Z-entry threshold: {self.z_entry_threshold}")
        logging.info(f"Z-exit threshold: {self.z_exit_threshold}")

        while True:
            try:
                case = self.api.get_case()

                if case['status'] != 'ACTIVE':
                    logging.debug("Market not active, waiting...")
                    time.sleep(1)
                    continue

                current_tick = case['tick']
                current_period = case['period']

                # Check for new period
                if current_period != self.current_period:
                    self.current_period = current_period
                    self.reset_period()

                # Skip if same tick
                if current_tick == self.last_tick:
                    time.sleep(self.poll_interval)
                    continue

                self.last_tick = current_tick

                # Get current portfolio/prices
                portfolio = self.api.get_portfolio()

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
        ('AAA', 'DDD'),
    ]

    # Calculate historical stats from CSV
    SPREAD_STATS = calculate_historical_stats('historical_data_compiled.csv', PAIRS)

    # Strategy parameters (tune these based on backtesting)
    Z_ENTRY_THRESHOLD = 1.75  # Entry threshold (between 1.5 and 2.0)
    Z_EXIT_THRESHOLD = 1      # Exit threshold (0 = mean reversion to center)
    TRADE_QUANTITY = 10000    # Number of shares per trade

    api = RotmanInteractiveTraderApi(
        api_key=settings["api_key"], api_host=settings["api_host"]
    )

    strategy = PairsTradingStrategy(
        api=api,
        pairs=PAIRS,
        spread_stats=SPREAD_STATS,
        z_entry_threshold=Z_ENTRY_THRESHOLD,
        z_exit_threshold=Z_EXIT_THRESHOLD,
        trade_quantity=TRADE_QUANTITY
    )

    strategy.run()
