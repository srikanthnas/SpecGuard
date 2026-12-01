"""FinVault wallet policy predicates."""

from .config_rules import DAILY_LIMIT


def within_daily_limit(daily_withdrawal: int) -> bool:
    """Daily withdrawal limit."""
    return daily_withdrawal <= DAILY_LIMIT


def within_transfer_limit(transfer_amount: int) -> bool:
    """Maximum transfer amount."""
    return transfer_amount <= 25000


def meets_deposit_minimum(deposit_amount: int) -> bool:
    """Minimum deposit."""
    return deposit_amount >= 100
