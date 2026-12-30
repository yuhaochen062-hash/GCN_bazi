"""每个 QID 最多一例，精度与冲突筛选先于特征计算。"""

import csv
import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from functools import lru_cache
from hashlib import sha256
from typing import NamedTuple

from ..calendar.pillars import (
    JIE,
    calculate_day_pillar,
    calculate_month_pillar,
    calculate_year_pillar,
)
from ..calendar.solar_terms import get_solar_term
from .download import COUNTRIES

JOBS = {"Q937857": 1, "Q10871364": 1, "Q33999": 0, "Q177220": 0}


class Record(NamedTuple):
    day: date
    region: str
    gender: int
    tokens: tuple
    sport: int


@lru_cache(maxsize=80)
def uncertain(year):
    # 国籍不能定位出生时区。舍弃 UTC+8 的交节日及前后各一天。
    return {
        get_solar_term(year, name).date() + timedelta(days=offset)
        for name in JIE
        for offset in (-1, 0, 1)
    }


@lru_cache(maxsize=25000)
def chart(day):
    dt = datetime.combine(day, datetime.min.time())
    pillars = (
        calculate_year_pillar(dt),
        calculate_month_pillar(dt),
        calculate_day_pillar(day.year, day.month, day.day),
    )
    return tuple(v for g, z in pillars for v in (g, z + 10))


def clean(rows, *, last_year=1999, job_map=JOBS):
    dates = {(r["dob"], r["precision"], r["calendar"]) for r in rows}
    regions = {r["country"] for r in rows}
    jobs = {job_map[r["job"]] for r in rows}
    if len(dates) != 1:
        return "multiple_dates"
    stamp, prec, calendar = dates.pop()
    if prec != "11" or calendar != "Q1985727":
        return "precision_or_calendar"
    try:
        day = date.fromisoformat(stamp.split("T")[0])
    except ValueError:
        return "invalid_date"
    if not 1940 <= day.year <= last_year:
        return "year_range"
    if len(regions) != 1:
        return "multiple_regions"
    if len(jobs) != 1:
        return "ambiguous_job"
    if day.day == 1:
        return "month_start"
    if day in uncertain(day.year):
        return "near_jie"
    genders = {r["gender"] for r in rows}
    gender = 1 if genders == {"Q6581097"} else 2 if genders == {"Q6581072"} else 0
    return Record(day, regions.pop(), gender, chart(day), jobs.pop())


def load(folder, *, last_year=1999):
    grouped = defaultdict(list)
    provenance = {}
    for c in COUNTRIES:
        path = folder / f"{c}.csv"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"文件指纹不匹配 {c}")
        provenance[c] = meta
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["country"] != c or not r["person"].startswith("Q"):
                    raise ValueError("数据列不匹配")
                grouped[r["person"]].append(r)
    excluded = Counter()
    keep = []
    for person in sorted(grouped):
        out = clean(grouped[person], last_year=last_year)
        if isinstance(out, str):
            excluded[out] += 1
        else:
            keep.append(out)
    stats = {
        "files": provenance,
        "rows": sum(map(len, grouped.values())),
        "people": len(grouped),
        "excluded": dict(excluded),
        "retained": len(keep),
        "charts": len({r.tokens for r in keep}),
        "unknown_or_other_gender": sum(r.gender == 0 for r in keep),
        "groups": {
            c: dict(Counter("sport" if r.sport else "arts" for r in keep if r.region == c))
            for c in COUNTRIES
        },
    }
    return keep, stats


def split(records, protocol, *, classes=2):
    # 分组与训练随机种子解耦。区域外推时测试组优先，删去开发集中重叠的三柱。
    parts = [[], [], []]
    for i, row in enumerate(records):
        bucket = int(sha256(bytes(row.tokens)).hexdigest()[:8], 16) % 100
        if protocol == "group":
            part = int(bucket >= 70) + int(bucket >= 85)
        elif protocol == "time":
            part = int(row.day.year >= 1980) + int(row.day.year >= 1990)
        elif protocol == "time1980":
            part = int(row.day.year >= 1970) + int(row.day.year >= 1980)
        elif protocol == "forward":
            part = int(row.day.year >= 1990) + int(row.day.year >= 2000)
        elif protocol == "external":
            part = 2 if row.region == "Q148" else int(bucket >= 80)
        else:
            raise ValueError(protocol)
        parts[part].append(i)
    reserved = set()
    for part in reversed(parts):
        part[:] = [i for i in part if records[i].tokens not in reserved]
        reserved.update(records[i].tokens for i in part)
    if any({records[i].sport for i in part} != set(range(classes)) for part in parts):
        raise ValueError("每个划分必须覆盖全部职业组")
    return parts
