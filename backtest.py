"""
Backtesting framework for pairs trading strategy.
Tests on 12 chunks of 5 days each from historical_data_compiled.csv
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


@dataclass
class BacktestResult:
    chunk_id: int
    days: List[int]
    total_pnl: float
    num_trades: int
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    trades: List[dict] = field(default_factory=list)


class MockPortfolio:
    """Simulates portfolio state during backtest"""
    def __init__(self, securities: List[str], initial_cash: float = 1_000_000):
        self.cash = initial_cash
        self.positions: Dict[str, int] = {sec: 0 for sec in securities}
        self.prices: Dict[str, float] = {sec: 0.0 for sec in securities}

    def update_prices(self, prices: Dict[str, float]):
        self.prices = prices

    def get_position_value(self) -> float:
        return sum(self.positions[sec] * self.prices[sec] for sec in self.positions)

    def get_nlv(self) -> float:
        return self.cash + self.get_position_value()


class PairsTradingBacktest:
    def __init__(
        self,
        csv_path: str,
        pairs: List[Tuple[str, str]],
        # Strategy parameters
        z_entry_min: float = 1.2,
        z_entry_max: float = 1.5,
        z_exit_min: float = 0.4,
        z_exit_max: float = 0.8,
        z_exp_rate: float = 0.05,
        # Rolling window parameters
        use_rolling_window: bool = True,
        rolling_window_size: int = 60,
        rolling_min_samples: int = 60,
        # Trade sizing
        min_trade_qty: int = 1_000,
        max_trade_qty: int = 10_000,
        max_position: int = 99_999,
        z_step_in: float = 0.05,
        z_step_out: float = 0.10,
        z_ramp: float = 1.0,
    ):
        self.csv_path = csv_path
        self.pairs = pairs

        # Load and prepare data
        self.df = pd.read_csv(csv_path)
        if self.df.columns[0].startswith("Unnamed") or self.df.columns[0] == "":
            self.df = self.df.drop(columns=[self.df.columns[0]])
        self.df = self.df.sort_values(["day", "timestep"], kind="mergesort")

        # Strategy parameters
        self.z_entry_min = z_entry_min
        self.z_entry_max = z_entry_max
        self.z_exit_min = z_exit_min
        self.z_exit_max = z_exit_max
        self.z_exp_rate = z_exp_rate

        # Rolling window
        self.use_rolling_window = use_rolling_window
        self.rolling_window_size = rolling_window_size
        self.rolling_min_samples = rolling_min_samples

        # Trade sizing
        self.min_trade_qty = min_trade_qty
        self.max_trade_qty = max_trade_qty
        self.max_position = max_position
        self.z_step_in = z_step_in
        self.z_step_out = z_step_out
        self.z_ramp = z_ramp

        # Get all securities involved
        self.securities = list(set(sec for pair in pairs for sec in pair))

    def calculate_historical_stats(self, train_df: pd.DataFrame) -> Dict[Tuple[str, str], dict]:
        """Calculate mean/std from training data"""
        stats = {}
        for sec1, sec2 in self.pairs:
            daily_means, daily_stds = [], []
            for _, g in train_df.groupby("day", sort=True):
                p1 = g[sec1].to_numpy(dtype=float)
                p2 = g[sec2].to_numpy(dtype=float)
                if len(p1) == 0 or p1[0] == 0 or p2[0] == 0:
                    continue
                np1 = p1 / p1[0]
                np2 = p2 / p2[0]
                spread = np1 - np2
                daily_means.append(np.mean(spread))
                daily_stds.append(np.std(spread))

            if daily_means:
                stats[(sec1, sec2)] = {
                    "mean": np.mean(daily_means),
                    "std": np.mean(daily_stds)
                }
            else:
                stats[(sec1, sec2)] = {"mean": 0.0, "std": 1.0}
        return stats

    def get_dynamic_z_thresholds(self, tick_count: int) -> Tuple[float, float]:
        """Calculate exponentially increasing z-score thresholds"""
        exp_factor = 1.0 - np.exp(-self.z_exp_rate * tick_count)
        entry = self.z_entry_min + (self.z_entry_max - self.z_entry_min) * exp_factor
        exit_thresh = self.z_exit_min + (self.z_exit_max - self.z_exit_min) * exp_factor
        return entry, exit_thresh

    def trade_qty_from_z(self, z: float, entry_threshold: float) -> int:
        """Exponential ramp sizing"""
        z_abs = abs(z)
        if z_abs <= entry_threshold:
            return self.min_trade_qty
        exceed = z_abs - entry_threshold
        ramp = 1.0 - np.exp(-self.z_ramp * exceed)
        qty = self.min_trade_qty + ramp * (self.max_trade_qty - self.min_trade_qty)
        return int(round(qty))

    def run_chunk(self, chunk_id: int, test_days: List[int], train_days: List[int]) -> BacktestResult:
        """Run backtest on a single chunk of days"""

        # Get training and test data
        train_df = self.df[self.df["day"].isin(train_days)]
        test_df = self.df[self.df["day"].isin(test_days)]

        # Calculate historical stats from training data
        historical_stats = self.calculate_historical_stats(train_df)

        # Initialize state
        portfolio = MockPortfolio(self.securities)
        positions: Dict[Tuple[str, str], int] = {pair: 0 for pair in self.pairs}
        rungs: Dict[Tuple[str, str], int] = {pair: 0 for pair in self.pairs}
        spread_history: Dict[Tuple[str, str], List[float]] = {pair: [] for pair in self.pairs}
        initial_prices: Dict[str, float] = {}

        tick_count = 0
        trades = []
        pnl_history = []
        initial_nlv = portfolio.get_nlv()

        # Process each tick in test data
        for day in sorted(test_df["day"].unique()):
            day_data = test_df[test_df["day"] == day].sort_values("timestep")

            # Reset initial prices at start of each day
            initial_prices = {}

            for _, row in day_data.iterrows():
                tick_count += 1

                # Update prices
                prices = {sec: row[sec] for sec in self.securities}
                portfolio.update_prices(prices)

                # Initialize prices if not set
                for sec in self.securities:
                    if sec not in initial_prices:
                        initial_prices[sec] = prices[sec]

                # Get dynamic thresholds
                entry, exit_thresh = self.get_dynamic_z_thresholds(tick_count)

                # Process each pair
                for pair in self.pairs:
                    sec1, sec2 = pair
                    net_shares = positions[pair]
                    rung_count = rungs[pair]

                    # Calculate normalized spread
                    if initial_prices[sec1] == 0 or initial_prices[sec2] == 0:
                        continue
                    np1 = prices[sec1] / initial_prices[sec1]
                    np2 = prices[sec2] / initial_prices[sec2]
                    spread = np1 - np2

                    # Record spread for rolling window
                    spread_history[pair].append(spread)
                    if len(spread_history[pair]) > self.rolling_window_size:
                        spread_history[pair] = spread_history[pair][-self.rolling_window_size:]

                    # Calculate z-score
                    if self.use_rolling_window and len(spread_history[pair]) >= self.rolling_min_samples:
                        arr = np.array(spread_history[pair])
                        mean, std = float(np.mean(arr)), float(np.std(arr))
                    else:
                        stats = historical_stats.get(pair, {"mean": 0, "std": 1})
                        mean, std = stats["mean"], stats["std"]

                    if std == 0:
                        continue
                    z = (spread - mean) / std

                    if not np.isfinite(z):
                        continue

                    qty_in = min(self.trade_qty_from_z(z, entry), self.max_trade_qty)
                    qty_out = min(self.trade_qty_from_z(z, entry), self.max_trade_qty)

                    # Trading logic (simplified from main strategy)
                    def execute_trade(action: str, qty: int):
                        nonlocal positions, rungs
                        trade_record = {
                            "day": day,
                            "tick": int(row["timestep"]),
                            "pair": f"{sec1}-{sec2}",
                            "action": action,
                            "qty": qty,
                            "z": z,
                            "spread": spread,
                            "price1": prices[sec1],
                            "price2": prices[sec2],
                        }

                        if action == "LONG":
                            portfolio.positions[sec1] += qty
                            portfolio.positions[sec2] -= qty
                            portfolio.cash -= qty * prices[sec1]
                            portfolio.cash += qty * prices[sec2]
                            positions[pair] += qty
                        elif action == "SHORT":
                            portfolio.positions[sec1] -= qty
                            portfolio.positions[sec2] += qty
                            portfolio.cash += qty * prices[sec1]
                            portfolio.cash -= qty * prices[sec2]
                            positions[pair] -= qty
                        elif action == "CLOSE_LONG":
                            portfolio.positions[sec1] -= qty
                            portfolio.positions[sec2] += qty
                            portfolio.cash += qty * prices[sec1]
                            portfolio.cash -= qty * prices[sec2]
                            positions[pair] -= qty
                        elif action == "CLOSE_SHORT":
                            portfolio.positions[sec1] += qty
                            portfolio.positions[sec2] -= qty
                            portfolio.cash -= qty * prices[sec1]
                            portfolio.cash += qty * prices[sec2]
                            positions[pair] += qty

                        trades.append(trade_record)

                    # Flip handling
                    if net_shares > 0 and z > 0:
                        execute_trade("CLOSE_LONG", abs(net_shares))
                        rungs[pair] = 0
                        continue
                    if net_shares < 0 and z < 0:
                        execute_trade("CLOSE_SHORT", abs(net_shares))
                        rungs[pair] = 0
                        continue

                    # Entry
                    if net_shares == 0:
                        if z >= entry:
                            qty = min(qty_in, self.max_position)
                            execute_trade("SHORT", qty)
                            rungs[pair] = 1
                        elif z <= -entry:
                            qty = min(qty_in, self.max_position)
                            execute_trade("LONG", qty)
                            rungs[pair] = 1
                        continue

                    # LONG management
                    if net_shares > 0:
                        next_add_level = -(entry + max(rung_count - 1, 0) * self.z_step_in)
                        if z <= next_add_level:
                            remaining = self.max_position - net_shares
                            if remaining > 0:
                                add_qty = min(qty_in, remaining)
                                execute_trade("LONG", add_qty)
                                rungs[pair] += 1
                        elif z >= -exit_thresh:
                            execute_trade("CLOSE_LONG", net_shares)
                            rungs[pair] = 0
                        continue

                    # SHORT management
                    if net_shares < 0:
                        abs_shares = abs(net_shares)
                        next_add_level = entry + max(rung_count - 1, 0) * self.z_step_in
                        if z >= next_add_level:
                            remaining = self.max_position - abs_shares
                            if remaining > 0:
                                add_qty = min(qty_in, remaining)
                                execute_trade("SHORT", add_qty)
                                rungs[pair] += 1
                        elif z <= exit_thresh:
                            execute_trade("CLOSE_SHORT", abs_shares)
                            rungs[pair] = 0

                # Record PnL
                pnl_history.append(portfolio.get_nlv() - initial_nlv)

        # Close any remaining positions at end
        for pair in self.pairs:
            sec1, sec2 = pair
            if positions[pair] > 0:
                qty = positions[pair]
                portfolio.positions[sec1] -= qty
                portfolio.positions[sec2] += qty
                portfolio.cash += qty * portfolio.prices[sec1]
                portfolio.cash -= qty * portfolio.prices[sec2]
            elif positions[pair] < 0:
                qty = abs(positions[pair])
                portfolio.positions[sec1] += qty
                portfolio.positions[sec2] -= qty
                portfolio.cash -= qty * portfolio.prices[sec1]
                portfolio.cash += qty * portfolio.prices[sec2]

        # Calculate metrics
        total_pnl = portfolio.get_nlv() - initial_nlv

        pnl_array = np.array(pnl_history) if pnl_history else np.array([0])
        max_drawdown = 0.0
        if len(pnl_array) > 0:
            cummax = np.maximum.accumulate(pnl_array)
            drawdowns = cummax - pnl_array
            max_drawdown = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

        # Sharpe ratio (annualized, assuming ~390 ticks per day)
        if len(pnl_history) > 1:
            returns = np.diff(pnl_array)
            if np.std(returns) > 0:
                sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(390 * 252)
            else:
                sharpe_ratio = 0.0
        else:
            sharpe_ratio = 0.0

        # Win rate
        winning_trades = sum(1 for t in trades if
                           (t["action"] in ["CLOSE_LONG", "CLOSE_SHORT"]))
        win_rate = 0.0  # Simplified - would need to track entry/exit pairs for accurate win rate

        return BacktestResult(
            chunk_id=chunk_id,
            days=test_days,
            total_pnl=total_pnl,
            num_trades=len(trades),
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe_ratio,
            win_rate=win_rate,
            trades=trades
        )

    def run_all_chunks(self, chunk_size: int = 5, num_chunks: int = 12) -> List[BacktestResult]:
        """Run backtest on all chunks"""
        all_days = sorted(self.df["day"].unique())
        total_days = len(all_days)

        if total_days < chunk_size * num_chunks:
            logging.warning(f"Not enough days ({total_days}) for {num_chunks} chunks of {chunk_size} days")
            num_chunks = total_days // chunk_size

        results = []

        for i in range(num_chunks):
            start_idx = i * chunk_size
            end_idx = start_idx + chunk_size
            test_days = all_days[start_idx:end_idx]

            # Use all days before this chunk for training (or all other days)
            train_days = [d for d in all_days if d not in test_days]

            logging.info(f"Running chunk {i+1}/{num_chunks}: days {test_days[0]}-{test_days[-1]}")
            result = self.run_chunk(i + 1, list(test_days), train_days)
            results.append(result)

            logging.info(f"  PnL: ${result.total_pnl:,.2f}, Trades: {result.num_trades}, "
                        f"Max DD: ${result.max_drawdown:,.2f}, Sharpe: {result.sharpe_ratio:.2f}")

        return results


def print_summary(results: List[BacktestResult]):
    """Print summary of all backtest results"""
    print("\n" + "="*80)
    print("BACKTEST SUMMARY")
    print("="*80)

    print(f"\n{'Chunk':<8} {'Days':<12} {'PnL':>15} {'Trades':>8} {'Max DD':>15} {'Sharpe':>10}")
    print("-"*80)

    for r in results:
        days_str = f"{r.days[0]}-{r.days[-1]}"
        print(f"{r.chunk_id:<8} {days_str:<12} ${r.total_pnl:>14,.2f} {r.num_trades:>8} "
              f"${r.max_drawdown:>14,.2f} {r.sharpe_ratio:>10.2f}")

    print("-"*80)
    total_pnl = sum(r.total_pnl for r in results)
    total_trades = sum(r.num_trades for r in results)
    avg_sharpe = np.mean([r.sharpe_ratio for r in results])
    max_dd = max(r.max_drawdown for r in results)

    print(f"{'TOTAL':<8} {'':<12} ${total_pnl:>14,.2f} {total_trades:>8} "
          f"${max_dd:>14,.2f} {avg_sharpe:>10.2f}")
    print("="*80)

    # Additional stats
    winning_chunks = sum(1 for r in results if r.total_pnl > 0)
    print(f"\nWinning chunks: {winning_chunks}/{len(results)} ({100*winning_chunks/len(results):.1f}%)")
    print(f"Average PnL per chunk: ${total_pnl/len(results):,.2f}")
    print(f"Best chunk: #{max(results, key=lambda r: r.total_pnl).chunk_id} "
          f"(${max(r.total_pnl for r in results):,.2f})")
    print(f"Worst chunk: #{min(results, key=lambda r: r.total_pnl).chunk_id} "
          f"(${min(r.total_pnl for r in results):,.2f})")


if __name__ == "__main__":
    # Configure pairs to test
    PAIRS = [
        ('IND', 'AAA'),
        ('AAA', 'DDD'),
        ('IND', 'DDD'),
        # ('ETF', 'CCC'),
        # ('CCC', 'DDD'),
        # ('ETF', 'DDD'),
    ]

    # Create backtester with strategy parameters
    backtester = PairsTradingBacktest(
        csv_path='historical_data_compiled.csv',
        pairs=PAIRS,
        # Exponential z-score thresholds
        z_entry_min=1.0,
        z_entry_max=1.5,
        z_exit_min=0.3,
        z_exit_max=0.5,
        z_exp_rate=0.05,
        # Rolling window
        use_rolling_window=True,
        rolling_window_size=60,
        rolling_min_samples=60,
        # Trade sizing
        min_trade_qty=1_000,
        max_trade_qty=10_000,
        max_position=99_999,
    )

    # Run backtest on 12 chunks of 5 days each
    results = backtester.run_all_chunks(chunk_size=5, num_chunks=12)

    # Print summary
    print_summary(results)
