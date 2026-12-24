"""Pair two JSONL exports without assuming the same file order or complete coverage."""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import re

LIMIT = 10_000
MAX_BYTES = 8_000_000
MAX_TEXT = 32_000
Key = tuple[str, int, float]


def unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def read(path: Path) -> dict[Key, dict]:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"{path.name}: export exceeds 8 MB")
    data = {}
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            where = f"{path.name}, line {line_no}"
            try:
                row = json.loads(line, object_pairs_hook=unique_fields)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{where}: malformed or duplicate JSON fields") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected an object")
            item, text = row.get("item_id"), row.get("text")
            if not isinstance(item, str) or not item.strip() or len(item) > 300:
                raise ValueError(f"{where}: expected an item_id of 1 to 300 characters")
            if not isinstance(text, str) or len(text) > MAX_TEXT:
                raise ValueError(f"{where}: expected text up to {MAX_TEXT} characters")
            if re.search(r"[\ud800-\udfff]", item + text):
                raise ValueError(f"{where}: invalid Unicode")
            sample, temp = row.get("sample", 0), row.get("temperature", 0)
            if type(sample) is not int or not 0 <= sample < 2**53:
                raise ValueError(f"{where}: invalid sample number")
            if type(temp) not in (int, float) or not 0 <= temp < 2**53 or not math.isfinite(temp):
                raise ValueError(f"{where}: invalid temperature")
            tokens = row.get("tokens")
            if tokens is not None and (type(tokens) is not int or not 0 <= tokens <= 10**9):
                raise ValueError(f"{where}: invalid token count")
            if row.get("correct") is not None and not isinstance(row["correct"], bool):
                raise ValueError(f"{where}: correct must be boolean or null")
            key = (item, sample, temp)
            if key in data:
                raise ValueError(f"{where}: duplicate item, sample and temperature")
            data[key] = dict(text=text, correct=row.get("correct"), tokens=tokens, line=line_no)
            if len(data) > LIMIT:
                raise ValueError(f"{where}: more than {LIMIT} rows")
    if not data:
        raise ValueError(f"{path.name}: empty export")
    return data


def spans(before: str, after: str) -> tuple[list, list]:
    """Keep both originals lossless. Bound quadratic alignment on repetitive output."""
    if before == after:
        return [[False, before]], [[False, after]]
    left, right = [], []
    a, b = (re.findall(r"\s+|\w+|[^\w\s]", text) for text in (before, after))
    if len(a) * len(b) > 65_536:
        return [[True, before]], [[True, after]]
    for tag, i, j, k, end in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if i < j:
            left.append([tag != "equal", "".join(a[i:j])])
        if k < end:
            right.append([tag != "equal", "".join(b[k:end])])
    return left, right


def compare(first: dict, second: dict, include_text: bool = False) -> dict:
    rows = []
    totals = Counter()
    for item, sample, temp in sorted(first.keys() | second.keys()):
        key = item, sample, temp
        a, b = first.get(key), second.get(key)
        details = [None, None]
        status = "missing" if b is None else "added"
        changed = whitespace = False
        if a and b:
            totals["paired"] += 1
            left, right = a["text"], b["text"]
            changed = left != right
            whitespace = changed and left.split() == right.split()
            totals["changed"] += int(changed)
            totals["spacing_only"] += int(whitespace)
            if a["correct"] is not None and b["correct"] is not None:
                totals["graded_pairs"] += 1
                if a["correct"] != b["correct"]:
                    status = "fixed" if b["correct"] else "lost"
                    totals[status] += 1
                    if not changed:
                        status = "grade_only"
                        totals["grade_only"] += 1
                else:
                    status = "edited" if changed else "same"
            else:
                status = "ungraded_edit" if changed else "ungraded"
            if include_text:
                details = spans(left, right)
        else:
            totals[status] += 1
            if include_text:
                details = [[[True, side["text"]]] if side else None for side in (a, b)]

        def record(side, parts):
            if side is None:
                return None
            result = {k: side[k] for k in ("line", "correct", "tokens")}
            if include_text:
                result["parts"] = parts
            return result

        rows.append(dict(item=item, sample=sample, temperature=temp, status=status,
                         changed=changed, spacing_only=whitespace,
                         before=record(a, details[0]), after=record(b, details[1])))
    for name in ("paired", "changed", "graded_pairs", "lost", "fixed", "grade_only",
                 "added", "missing", "spacing_only"):
        totals.setdefault(name, 0)
    return {"version": 1, "include_text": include_text, "counts": dict(totals), "rows": rows}


def render(report: dict) -> str:
    page = Path(__file__).with_name("drift.html").read_text(encoding="utf-8")
    data = json.dumps(report, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return page.replace("/* REPORT */", data.replace("<", r"\u003c"))


def same_path(left: Path, right: Path) -> bool:
    # Resolve symlinks even if the target is new. Check existing files for hard links.
    if left.resolve() == right.resolve():
        return True
    return left.exists() and right.exists() and left.samefile(right)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--include-text", action="store_true",
                        help="Embed original outputs in both reports. Review before sharing.")
    parser.add_argument("--out", type=Path, default=Path("reports/changes"))
    args = parser.parse_args()
    outputs = [args.out.with_suffix(s) for s in (".json", ".html")]
    try:
        if same_path(outputs[0], outputs[1]):
            raise ValueError("Choose separate files for the JSON and HTML reports")
        if any(same_path(out, src) for out in outputs for src in (args.before, args.after)):
            raise ValueError("Choose an output path separate from the inputs")
        report = compare(read(args.before), read(args.after), args.include_text)
        html = render(report)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        outputs[0].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        outputs[1].write_text(html, encoding="utf-8")
        print(json.dumps(report["counts"], sort_keys=True))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
