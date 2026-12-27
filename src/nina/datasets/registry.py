"""Declarative registry of public datasets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class DatasetFile:
    """Single downloadable file belonging to a dataset."""

    filename: str
    url: str


@dataclass(slots=True, frozen=True)
class DatasetSpec:
    """Metadata and provenance for a public dataset."""

    name: str
    description: str
    parser: str
    files: tuple[DatasetFile, ...]
    domain: str
    language_hint: str
    license: str
    homepage: str


DATASETS: dict[str, DatasetSpec] = {
    "uci_sms_spam": DatasetSpec(
        name="uci_sms_spam",
        description="UCI SMS Spam Collection (5,574 English SMS messages).",
        parser="uci_sms_spam",
        files=(
            DatasetFile(
                filename="sms+spam+collection.zip",
                url="https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
            ),
        ),
        domain="sms",
        language_hint="en",
        license="CC BY 4.0",
        homepage="https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
    ),
    "enron_spam": DatasetSpec(
        name="enron_spam",
        description="Enron-Spam dataset (~33.7k English emails with subject and body).",
        parser="enron_spam",
        files=(
            DatasetFile(
                filename="enron_spam_data.csv",
                url="https://huggingface.co/datasets/SetFit/enron_spam/resolve/main/enron_spam_data.csv",
            ),
        ),
        domain="email",
        language_hint="en",
        license="Public domain / research",
        homepage="https://huggingface.co/datasets/SetFit/enron_spam",
    ),
    "spamassassin": DatasetSpec(
        name="spamassassin",
        description="Apache SpamAssassin public corpus (easy_ham, hard_ham, spam).",
        parser="spamassassin",
        files=(
            DatasetFile(
                filename="20030228_easy_ham.tar.bz2",
                url="https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",
            ),
            DatasetFile(
                filename="20030228_easy_ham_2.tar.bz2",
                url="https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham_2.tar.bz2",
            ),
            DatasetFile(
                filename="20030228_hard_ham.tar.bz2",
                url="https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2",
            ),
            DatasetFile(
                filename="20030228_spam.tar.bz2",
                url="https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2",
            ),
            DatasetFile(
                filename="20050311_spam_2.tar.bz2",
                url="https://spamassassin.apache.org/old/publiccorpus/20050311_spam_2.tar.bz2",
            ),
        ),
        domain="email",
        language_hint="en",
        license="Apache public corpus",
        homepage="https://spamassassin.apache.org/old/publiccorpus/",
    ),
    "telegram_spam_ham_en": DatasetSpec(
        name="telegram_spam_ham_en",
        description="Telegram spam/ham dataset (~20.3k English chat messages).",
        parser="telegram_spam_ham_en",
        files=(
            DatasetFile(
                filename="dataset.csv",
                url="https://huggingface.co/datasets/thehamkercat/telegram-spam-ham/resolve/main/dataset.csv",
            ),
        ),
        domain="chat",
        language_hint="en",
        license="WTFPL",
        homepage="https://huggingface.co/datasets/thehamkercat/telegram-spam-ham",
    ),
    "trec06c": DatasetSpec(
        name="trec06c",
        description="TREC 2006 Chinese spam corpus (~64.6k Chinese emails).",
        parser="trec06c",
        files=(
            DatasetFile(
                filename="trec06c.tgz",
                url="https://raw.githubusercontent.com/M0025/JunkMailsClassify/master/trec06c.tgz",
            ),
        ),
        domain="email",
        language_hint="zh",
        license="Academic / TREC research",
        homepage="https://plg.uwaterloo.ca/~gvcormac/treccorpus06/",
    ),
    "olivi9_zh_chat": DatasetSpec(
        name="olivi9_zh_chat",
        description="Real Chinese Telegram group ad/spam and normal chat (~12.1k rows).",
        parser="olivi9_zh_chat",
        files=(
            DatasetFile(
                filename="train.csv",
                url="https://raw.githubusercontent.com/Olivi-9/Chinese-Spam-Dataset/main/train.csv",
            ),
        ),
        domain="chat",
        language_hint="zh",
        license="Community / GitHub public",
        homepage="https://github.com/Olivi-9/Chinese-Spam-Dataset",
    ),
    "ccs_zh_sms": DatasetSpec(
        name="ccs_zh_sms",
        description=(
            "Chinese Camouflaged Spam (CCS) SMS dataset (filtered to clear "
            "notifications/news/chat/reviews as ham and illegal/scam/gambling as spam)."
        ),
        parser="ccs_zh_sms",
        files=(
            DatasetFile(
                filename="ccs_data_3.csv",
                url="https://raw.githubusercontent.com/1912-LJP/CCS-dataset/main/CCS%20data_3.csv",
            ),
        ),
        domain="sms",
        language_hint="zh",
        license="Academic / GitHub public",
        homepage="https://github.com/1912-LJP/CCS-dataset",
    ),
    "chifraud_zh": DatasetSpec(
        name="chifraud_zh",
        description=(
            "ChiFraud (COLING 2025) Chinese web fraud & black-market text dataset "
            "(normal vs gambling/scam/fake-card/black-loan/illegal-SIM)."
        ),
        parser="chifraud_zh",
        files=(
            DatasetFile(
                filename="ChiFraud_train.csv",
                url="https://raw.githubusercontent.com/xuemingxxx/ChiFraud/main/dataset/ChiFraud_train.csv",
            ),
            DatasetFile(
                filename="ChiFraud_t2022.csv",
                url="https://raw.githubusercontent.com/xuemingxxx/ChiFraud/main/dataset/ChiFraud_t2022.csv",
            ),
            DatasetFile(
                filename="ChiFraud_t2023.csv",
                url="https://raw.githubusercontent.com/xuemingxxx/ChiFraud/main/dataset/ChiFraud_t2023.csv",
            ),
        ),
        domain="chat",
        language_hint="zh",
        license="Academic / GitHub public (COLING 2025)",
        homepage="https://github.com/xuemingxxx/ChiFraud",
    ),
    "locuoco_email_300k": DatasetSpec(
        name="locuoco_email_300k",
        description="Large-scale unified ham/phish/spam email dataset (~250k+ rows, ~630 MB).",
        parser="locuoco_email_300k",
        files=(
            DatasetFile(
                filename="df.csv",
                url="https://huggingface.co/datasets/locuoco/the-biggest-spam-ham-phish-email-dataset-300000/resolve/main/df.csv",
            ),
        ),
        domain="email",
        language_hint="en",
        license="MIT",
        homepage="https://huggingface.co/datasets/locuoco/the-biggest-spam-ham-phish-email-dataset-300000",
    ),
}


def get_dataset_spec(name: str) -> DatasetSpec:
    if name not in DATASETS:
        available = ", ".join(sorted(DATASETS))
        raise KeyError(f"Unknown dataset {name!r}. Available: {available}")
    return DATASETS[name]


def list_dataset_specs() -> list[DatasetSpec]:
    return [DATASETS[k] for k in sorted(DATASETS)]
