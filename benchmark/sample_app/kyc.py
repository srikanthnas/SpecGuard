"""FinVault kyc policy predicates."""


def schedule_review(review_days: int) -> bool:
    """KYC review reminder."""
    return review_days >= 30


def within_document_batch(document_count: int) -> bool:
    """KYC document batch cap."""
    return document_count <= 5


def can_send_reminder(reminder_days: int) -> bool:
    """KYC reminder interval."""
    return reminder_days >= 7
