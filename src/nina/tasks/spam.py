"""Binary spam/ham classification task definition."""

from __future__ import annotations

from nina.tasks.base import register_task
from nina.types import TaskConfig

SPAM_TASK = register_task(
    TaskConfig(
        name="spam",
        description=(
            "Binary CN/EN spam detection across email, SMS, and chat messages (ham vs spam)."
        ),
        labels=("ham", "spam"),
        positive_label="spam",
        default_datasets=(
            "uci_sms_spam",
            "enron_spam",
            "spamassassin",
            "telegram_spam_ham_en",
            "trec06c",
            "olivi9_zh_chat",
            "ccs_zh_sms",
        ),
        dataset_profiles={
            "fast": (
                "uci_sms_spam",
                "spamassassin",
                "olivi9_zh_chat",
                "ccs_zh_sms",
            ),
            "chifraud": (
                "uci_sms_spam",
                "enron_spam",
                "spamassassin",
                "telegram_spam_ham_en",
                "trec06c",
                "olivi9_zh_chat",
                "ccs_zh_sms",
                "chifraud_zh",
            ),
            "full": (
                "uci_sms_spam",
                "enron_spam",
                "spamassassin",
                "telegram_spam_ham_en",
                "trec06c",
                "olivi9_zh_chat",
                "ccs_zh_sms",
                "locuoco_email_300k",
            ),
        },
        target_precision=0.98,
    )
)
