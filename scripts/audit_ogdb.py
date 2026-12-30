"""审计 OGDB 的时刻和职业字段。原始文件只留在 data 目录。"""

import argparse
import csv
import io
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from src.calendar.pillars import (
    calculate_day_pillar,
    calculate_hour_pillar,
    calculate_month_pillar,
    calculate_year_pillar,
)

URL = "https://opengauquelin.org/download/ogdb-time.csv.zip"
JOBS = {"actor": 0, "singer": 0, "football-player": 1, "baseball-player": 1}


def parse_stamp(value):
    if re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d(:\d\d)?", value):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return None


def chart(local, ut):
    # 节气按同一绝对时刻比对，日和时保留出生地记录的民用钟表时间。
    china = ut + timedelta(hours=8)
    args = (local.year, local.month, local.day)
    return (
        calculate_year_pillar(china),
        calculate_month_pillar(china),
        calculate_day_pillar(*args),
        calculate_hour_pillar(*args, local.hour),
    )


def audit(path):
    with ZipFile(path) as z, z.open("ogdb-time.csv") as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"), delimiter=";"))
    summary = Counter()
    groups = Counter()
    for r in rows:
        local = parse_stamp(r["DATE"])
        ut = parse_stamp(r["DATE-UT"])
        if local is None:
            continue
        summary["local_time"] += 1
        summary["whole_hour"] += int(local.minute == 0 and local.second == 0)
        if not ut or not re.fullmatch(r"[+-]\d{2}:\d{2}(:\d{2})?", r["TZO"]):
            continue
        try:
            offset = datetime.fromisoformat(r["DATE"] + r["TZO"]).utcoffset()
        except ValueError:
            continue
        if abs(local - offset - ut) >= timedelta(minutes=1):
            continue
        summary["consistent"] += 1
        if not 1900 <= local.year <= 1999:
            continue
        summary["modern"] += 1
        jobs = {JOBS[k] for k in r["OCCU"].split("+") if k in JOBS}
        if len(jobs) != 1:
            continue
        summary["selected_jobs"] += 1
        label = "sport" if jobs.pop() else "arts"
        groups[label] += 1
        if local.year >= 1940:
            groups["since1940_" + label] += 1
        stamp = chart(local, ut)
        margin = timedelta(minutes=30)
        if stamp == chart(local - margin, ut - margin) == chart(local + margin, ut + margin):
            groups["stable_" + label] += 1
            if local.year >= 1940:
                groups["stable_since1940_" + label] += 1
    return {
        "source": URL,
        "archive_sha256": sha256(path.read_bytes()).hexdigest(),
        "rows": len(rows),
        "unique_ogid": len({r["OGID"] for r in rows}),
        "missing_local_field": sum(not r["DATE"].strip() for r in rows),
        "missing_offset": sum(not r["TZO"] for r in rows),
        "timing": dict(summary),
        "occupation": dict(groups),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, default=Path("data/ogdb-time.csv.zip"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    if not args.file.exists():
        args.file.parent.mkdir(exist_ok=True, parents=True)
        with urlopen(
            Request(URL, headers={"User-Agent": "GCNBazi-research/0.1"}), timeout=180
        ) as f:
            raw = f.read()
        with ZipFile(io.BytesIO(raw)) as z:
            z.getinfo("ogdb-time.csv")
        args.file.write_bytes(raw)
    report = audit(args.file)
    report["file_time_utc"] = datetime.fromtimestamp(
        args.file.stat().st_mtime, timezone.utc
    ).isoformat()
    folder = args.out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_ogdb")
    folder.mkdir(parents=True)
    data = json.dumps(report, indent=2)
    (folder / "ogdb_audit.json").write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
