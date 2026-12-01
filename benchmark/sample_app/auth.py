"""FinVault auth policy predicates."""


def show_lockout_notice(failed_attempts: int) -> bool:
    """Authentication UI lockout notice."""
    return failed_attempts >= 5


def keep_session_notice(notice_minutes: int) -> bool:
    """Session reminder display window."""
    return notice_minutes <= 15


def show_login_history(history_entries: int) -> bool:
    """Login history display cap."""
    return history_entries <= 20
