"""Format-specific parsers turning raw dataset files into DatasetRecords."""

from __future__ import annotations

import csv
import email
import email.header
import email.policy
import io
import sys
import tarfile
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

from nina.datasets.registry import DatasetSpec
from nina.text import detect_language, normalize_text
from nina.types import DatasetRecord

csv.field_size_limit(min(sys.maxsize, 50 * 1024 * 1024))

CCS_CLEAR_HAM_MULTI = frozenset({"通知", "新闻", "沟通", "评价"})


def _decode_bytes(raw: bytes, preferred: tuple[str, ...] = ("utf-8", "gb18030", "latin-1")) -> str:
    for enc in preferred:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _decode_header(raw_value: str | None) -> str:
    if not raw_value:
        return ""
    try:
        parts = email.header.decode_header(raw_value)
    except Exception:
        return raw_value
    chunks: list[str] = []
    for content, charset in parts:
        if isinstance(content, bytes):
            enc = (charset or "utf-8").lower()
            if enc in {"gb2312", "gbk", "x-gbk"}:
                enc = "gb18030"
            try:
                chunks.append(content.decode(enc, errors="replace"))
            except LookupError:
                chunks.append(_decode_bytes(content))
        else:
            chunks.append(content)
    return "".join(chunks).strip()


def _extract_email_subject_and_body(
    raw_bytes: bytes,
    *,
    default_encodings: tuple[str, ...] = ("utf-8", "gb18030", "latin-1"),
) -> tuple[str, str]:
    """Extract subject and plain/html body from RFC822 bytes safely."""
    try:
        msg = email.message_from_bytes(raw_bytes)
        subject = _decode_header(msg.get("Subject"))
        body_parts: list[str] = []
        if msg.is_multipart():
            for part in msg.walk():
                ctype = part.get_content_type()
                disp = str(part.get("Content-Disposition") or "")
                if "attachment" in disp.lower():
                    continue
                if ctype in {"text/plain", "text/html"}:
                    payload = part.get_payload(decode=True)
                    if isinstance(payload, bytes) and payload:
                        charset = (part.get_content_charset() or "").lower()
                        if charset in {"gb2312", "gbk", "x-gbk"}:
                            charset = "gb18030"
                        prefs = (charset, *default_encodings) if charset else default_encodings
                        try:
                            body_parts.append(payload.decode(prefs[0], errors="replace"))
                        except LookupError:
                            body_parts.append(_decode_bytes(payload, default_encodings))
        else:
            payload = msg.get_payload(decode=True)
            if isinstance(payload, bytes) and payload:
                charset = (msg.get_content_charset() or "").lower()
                if charset in {"gb2312", "gbk", "x-gbk"}:
                    charset = "gb18030"
                prefs = (charset, *default_encodings) if charset else default_encodings
                try:
                    body_parts.append(payload.decode(prefs[0], errors="replace"))
                except LookupError:
                    body_parts.append(_decode_bytes(payload, default_encodings))
        body = "\n".join(body_parts).strip()
        if not body and not subject:
            body = _decode_bytes(raw_bytes, default_encodings)
        return subject, body
    except Exception:
        return "", _decode_bytes(raw_bytes, default_encodings)


def _make_record(
    *,
    spec: DatasetSpec,
    idx: int | str,
    text: str,
    label: str,
    raw_label: str,
    subject: str = "",
    meta: dict[str, str] | None = None,
) -> DatasetRecord | None:
    norm = normalize_text(text, subject=subject)
    if not norm:
        return None
    lang = detect_language(norm)
    return DatasetRecord(
        id=f"{spec.name}:{idx}",
        text=norm,
        label=label,
        source=spec.name,
        domain=spec.domain,
        language=lang,
        subject=subject.strip()[:300],
        raw_label=raw_label,
        meta=dict(meta or {}),
    )


def parse_uci_sms_spam(spec: DatasetSpec, raw_dir: Path) -> Iterator[DatasetRecord]:
    zip_path = raw_dir / "sms+spam+collection.zip"
    with zipfile.ZipFile(zip_path) as zf:
        member = next(name for name in zf.namelist() if name.endswith("SMSSpamCollection"))
        with zf.open(member) as fh:
            for idx, raw_line in enumerate(fh):
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if "\t" not in line:
                    continue
                raw_label, text = line.split("\t", 1)
                lbl = raw_label.strip().lower()
                if lbl not in {"ham", "spam"}:
                    continue
                rec = _make_record(spec=spec, idx=idx, text=text, label=lbl, raw_label=raw_label)
                if rec is not None:
                    yield rec


def parse_enron_spam(spec: DatasetSpec, raw_dir: Path) -> Iterator[DatasetRecord]:
    csv_path = raw_dir / "enron_spam_data.csv"
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            raw_label = (row.get("Spam/Ham") or "").strip()
            lbl = raw_label.lower()
            if lbl not in {"ham", "spam"}:
                continue
            subject = row.get("Subject") or ""
            body = row.get("Message") or ""
            rec = _make_record(
                spec=spec,
                idx=idx,
                text=body,
                subject=subject,
                label=lbl,
                raw_label=raw_label,
            )
            if rec is not None:
                yield rec


def parse_spamassassin(spec: DatasetSpec, raw_dir: Path) -> Iterator[DatasetRecord]:
    for df in spec.files:
        archive = raw_dir / df.filename
        if "hard_ham" in df.filename:
            lbl, subset = "ham", "hard_ham"
        elif "easy_ham" in df.filename:
            lbl, subset = "ham", "easy_ham"
        elif "spam" in df.filename:
            lbl, subset = "spam", "spam"
        else:
            continue

        with tarfile.open(archive, mode="r:bz2") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if base == "cmds" or base.startswith("."):
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                raw_bytes = extracted.read()
                subject, body = _extract_email_subject_and_body(
                    raw_bytes,
                    default_encodings=("utf-8", "latin-1"),
                )
                rec = _make_record(
                    spec=spec,
                    idx=f"{subset}/{base}",
                    text=body,
                    subject=subject,
                    label=lbl,
                    raw_label=subset,
                    meta={"subset": subset},
                )
                if rec is not None:
                    yield rec


def parse_telegram_spam_ham_en(spec: DatasetSpec, raw_dir: Path) -> Iterator[DatasetRecord]:
    csv_path = raw_dir / "dataset.csv"
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            raw_label = (row.get("text_type") or "").strip()
            lbl = raw_label.lower()
            if lbl not in {"ham", "spam"}:
                continue
            text = row.get("text") or ""
            rec = _make_record(spec=spec, idx=idx, text=text, label=lbl, raw_label=raw_label)
            if rec is not None:
                yield rec


def parse_trec06c(spec: DatasetSpec, raw_dir: Path) -> Iterator[DatasetRecord]:
    archive = raw_dir / "trec06c.tgz"
    # First pass reads index; stream archive safely into a path->bytes map only for needed files?
    # To stay RAM-light on 4c8g, index first then iterate archive once using a dict[path, label].
    labels_by_relpath: dict[str, str] = {}
    with tarfile.open(archive, mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            if member.name.endswith("full/index"):
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                for raw_line in fh:
                    line = raw_line.decode("ascii", errors="ignore").strip()
                    parts = line.split()
                    if len(parts) != 2:
                        continue
                    raw_lbl, rel = parts[0].lower(), parts[1].replace("\\", "/")
                    if raw_lbl not in {"ham", "spam"}:
                        continue
                    # Convert '../data/000/000' -> 'data/000/000'
                    norm_rel = rel.removeprefix("../").lstrip("./")
                    labels_by_relpath[norm_rel] = raw_lbl
                break

    if not labels_by_relpath:
        raise ValueError(f"Could not find full/index entries inside {archive}")

    with tarfile.open(archive, mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            # Match suffix 'data/xxx/yyy' regardless of top-level directory name.
            name = member.name.replace("\\", "/")
            idx_pos = name.find("data/")
            if idx_pos == -1:
                continue
            rel = name[idx_pos:]
            lbl = labels_by_relpath.get(rel)
            if lbl is None:
                continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            raw_bytes = extracted.read()
            subject, body = _extract_email_subject_and_body(
                raw_bytes,
                default_encodings=("gb18030", "utf-8", "latin-1"),
            )
            rec = _make_record(
                spec=spec,
                idx=rel,
                text=body,
                subject=subject,
                label=lbl,
                raw_label=lbl,
            )
            if rec is not None:
                yield rec


def parse_olivi9_zh_chat(spec: DatasetSpec, raw_dir: Path) -> Iterator[DatasetRecord]:
    csv_path = raw_dir / "train.csv"
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            raw_label = (row.get("label") or "").strip()
            if raw_label == "0":
                lbl = "ham"
            elif raw_label == "1":
                lbl = "spam"
            else:
                continue
            text = row.get("text") or ""
            rec = _make_record(spec=spec, idx=idx, text=text, label=lbl, raw_label=raw_label)
            if rec is not None:
                yield rec


def parse_ccs_zh_sms(spec: DatasetSpec, raw_dir: Path) -> Iterator[DatasetRecord]:
    csv_path = raw_dir / "ccs_data_3.csv"
    raw_bytes = csv_path.read_bytes()
    text_data = _decode_bytes(raw_bytes, preferred=("gb18030", "utf-8-sig", "utf-8"))
    reader = csv.DictReader(io.StringIO(text_data))
    for idx, row in enumerate(reader):
        raw_label = (row.get("label") or "").strip()
        multi = (row.get("multi") or "").strip()
        if raw_label == "1":
            lbl = "spam"
        elif raw_label == "0" and multi in CCS_CLEAR_HAM_MULTI:
            lbl = "ham"
        else:
            # Skip ambiguous commercial marketing labeled '0' in CCS to keep binary policy clean.
            continue
        text = row.get("text") or ""
        rec = _make_record(
            spec=spec,
            idx=idx,
            text=text,
            label=lbl,
            raw_label=f"{raw_label}:{multi}",
            meta={"multi": multi},
        )
        if rec is not None:
            yield rec


def parse_chifraud_zh(spec: DatasetSpec, raw_dir: Path) -> Iterator[DatasetRecord]:
    for df in spec.files:
        path = raw_dir / df.filename
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for idx, row in enumerate(reader):
                raw_label = (row.get("Label_id") or "").strip()
                if not raw_label.isdigit():
                    continue
                lbl = "ham" if raw_label == "0" else "spam"
                text = row.get("Text") or ""
                rec = _make_record(
                    spec=spec,
                    idx=f"{df.filename}:{idx}",
                    text=text,
                    label=lbl,
                    raw_label=raw_label,
                    meta={"category": raw_label},
                )
                if rec is not None:
                    yield rec


def parse_locuoco_email_300k(spec: DatasetSpec, raw_dir: Path) -> Iterator[DatasetRecord]:
    csv_path = raw_dir / "df.csv"
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = [f.lower() for f in (reader.fieldnames or [])]
        if not fields:
            return
        field_map = {f.lower(): f for f in (reader.fieldnames or [])}
        text_col = next(
            (
                field_map[k]
                for k in ("text", "body", "message", "content", "email")
                if k in field_map
            ),
            reader.fieldnames[0] if reader.fieldnames else "",
        )
        label_col = next(
            (field_map[k] for k in ("label", "target", "class", "spam") if k in field_map),
            reader.fieldnames[-1] if reader.fieldnames else "",
        )
        subj_col = field_map.get("subject")
        for idx, row in enumerate(reader):
            raw_label = (row.get(label_col) or "").strip()
            low = raw_label.lower()
            if low in {"0", "0.0", "ham"}:
                lbl = "ham"
            elif low in {"1", "1.0", "2", "2.0", "spam", "phish", "phishing"}:
                lbl = "spam"
            else:
                continue
            subject = (row.get(subj_col) or "") if subj_col else ""
            text = row.get(text_col) or ""
            rec = _make_record(
                spec=spec,
                idx=idx,
                text=text,
                subject=subject,
                label=lbl,
                raw_label=raw_label,
            )
            if rec is not None:
                yield rec


ParserFn = Callable[[DatasetSpec, Path], Iterator[DatasetRecord]]

PARSERS: dict[str, ParserFn] = {
    "uci_sms_spam": parse_uci_sms_spam,
    "enron_spam": parse_enron_spam,
    "spamassassin": parse_spamassassin,
    "telegram_spam_ham_en": parse_telegram_spam_ham_en,
    "trec06c": parse_trec06c,
    "olivi9_zh_chat": parse_olivi9_zh_chat,
    "ccs_zh_sms": parse_ccs_zh_sms,
    "chifraud_zh": parse_chifraud_zh,
    "locuoco_email_300k": parse_locuoco_email_300k,
}


def parse_dataset(spec: DatasetSpec, raw_root: Path) -> Iterator[DatasetRecord]:
    parser = PARSERS.get(spec.parser)
    if parser is None:
        raise ValueError(f"No parser registered for {spec.parser!r}")
    return parser(spec, raw_root / spec.name)
