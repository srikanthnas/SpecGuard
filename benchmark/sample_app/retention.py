"""FinVault retention policy predicates."""


def archive_statement(statement_days: int) -> bool:
    """Statement archive interval."""
    return statement_days >= 365


def expire_export(export_hours: int) -> bool:
    """Export expiration interval."""
    return export_hours >= 24


def keep_activity_summary(summary_days: int) -> bool:
    """Activity summary window."""
    return summary_days <= 90
