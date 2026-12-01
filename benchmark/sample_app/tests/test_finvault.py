"""Boundary tests for the 12 FinVault rules."""
from ..auth import show_lockout_notice, keep_session_notice, show_login_history
from ..wallet import within_daily_limit, within_transfer_limit, meets_deposit_minimum
from ..kyc import schedule_review, within_document_batch, can_send_reminder
from ..retention import archive_statement, expire_export, keep_activity_summary



def test_show_lockout_notice():
    assert show_lockout_notice(5)
    assert not show_lockout_notice(4)


def test_keep_session_notice():
    assert keep_session_notice(15)
    assert not keep_session_notice(16)


def test_show_login_history():
    assert show_login_history(20)
    assert not show_login_history(21)


def test_within_daily_limit():
    assert within_daily_limit(50000)
    assert not within_daily_limit(50001)


def test_within_transfer_limit():
    assert within_transfer_limit(25000)
    assert not within_transfer_limit(25001)


def test_meets_deposit_minimum():
    assert meets_deposit_minimum(100)
    assert not meets_deposit_minimum(99)


def test_schedule_review():
    assert schedule_review(30)
    assert not schedule_review(29)


def test_within_document_batch():
    assert within_document_batch(5)
    assert not within_document_batch(6)


def test_can_send_reminder():
    assert can_send_reminder(7)
    assert not can_send_reminder(6)


def test_archive_statement():
    assert archive_statement(365)
    assert not archive_statement(364)


def test_expire_export():
    assert expire_export(24)
    assert not expire_export(23)


def test_keep_activity_summary():
    assert keep_activity_summary(90)
    assert not keep_activity_summary(91)
