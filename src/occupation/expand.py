"""扩展职业集合。与旧二分类缓存完全隔离，只读直接职业声明。"""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .cohort import clean
from .download import COUNTRIES, DEFAULT_JOBS, fetch, query, save

GROUPS = {
    "足球": ("Q937857",),
    "棒球": ("Q10871364",),
    "篮球": ("Q3665646",),
    "演员": ("Q33999", "Q2259451", "Q10800557"),
    "歌手": ("Q177220", "Q488205"),
    "作曲及音乐人": ("Q36834", "Q639669"),
    "电影导演": ("Q2526255",),
    "模特": ("Q4610556",),
    "记者与电视主持": ("Q1930187", "Q947873"),
    "写作": ("Q36180", "Q49757", "Q482980", "Q214917"),
    "漫画与动画": ("Q191633", "Q266569"),
    "美术与摄影": ("Q1028181", "Q3391743", "Q33231", "Q1281618"),
    "政治与外交": ("Q82955", "Q193391"),
    "商业": ("Q43845", "Q131524"),
    "教育与科研": (
        "Q1622272",
        "Q37226",
        "Q901",
        "Q170790",
        "Q169470",
        "Q593644",
        "Q11063",
        "Q201788",
    ),
    "工程与软件": ("Q81096", "Q183888"),
    "建筑师": ("Q42973",),
    "医疗与药学": ("Q39631", "Q105186"),
    "法律": ("Q40348", "Q16533"),
}
JOBS = {job: k for k, ids in enumerate(GROUPS.values()) for job in ids}
ROOT = Path("data/wikidata_multi")
# 保留初次采集时的查询顺序，以便严格检查缓存。
A = tuple(JOBS)[:12]
B = tuple(JOBS)[12:-7] + ("Q81096", "Q42973", "Q183888", "Q39631", "Q105186", "Q40348", "Q16533")
JAPAN = {
    "a1": DEFAULT_JOBS,
    "a2": tuple(j for j in A if j not in DEFAULT_JOBS),
    **{f"s{i}": B[i * 6 : (i + 1) * 6] for i in (0, 1, 3, 4, 5)},
    **{f"part{i}": B[12 + i * 2 : 14 + i * 2] for i in range(3)},
}
OTHER = {"a": A, "b": B}


def plan():
    for country in COUNTRIES:
        batches = JAPAN if country == "Q17" else OTHER
        for key, jobs in batches.items():
            yield key, country, jobs


def load_multi(folder):
    grouped = defaultdict(list)
    sources = {}
    for key, country, jobs in plan():
        path = folder / key / f"{country}.csv"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if (
            meta["query"] != query(country, jobs)
            or meta["sha256"] != sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(f"查询或文件指纹错误 {key}/{country}")
        sources[f"{key}/{country}"] = meta
        with path.open(encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                if (
                    r["country"] != country
                    or r["job"] not in jobs
                    or not r["person"].startswith("Q")
                ):
                    raise ValueError("职业或人物字段错误")
                grouped[r["person"]].append(r)
    records = []
    excluded = Counter()
    for rows in grouped.values():
        result = clean(rows, job_map=JOBS)
        if isinstance(result, str):
            excluded[result] += 1
        else:
            records.append(result)
    records.sort(key=lambda r: (r.tokens, r.sport, r.day, r.region, r.gender))
    return records, {
        "files": sources,
        "jobs": GROUPS,
        "rows": sum(map(len, grouped.values())),
        "people": len(grouped),
        "excluded": excluded,
        "charts": len({r.tokens for r in records}),
        "retained": len(records),
        "unknown_or_other_gender": sum(r.gender == 0 for r in records),
    }


def download(folder):
    errors = []
    for key, country, jobs in plan():
        dest = folder / key
        dest.mkdir(parents=True, exist_ok=True)
        meta = dest / f"{country}.json"
        if meta.exists() and meta.with_suffix(".csv").is_file():
            if json.loads(meta.read_text())["query"] != query(country, jobs):
                raise ValueError("查询已变更，请使用新缓存目录")
            continue
        try:
            print(key, country, flush=True)
            save(dest, country, fetch(country, jobs), jobs)
        except (OSError, ValueError) as exc:
            errors.append((key, country, str(exc)))
            print(errors[-1], flush=True)
        time.sleep(3)
    if errors:
        raise RuntimeError(f"未完成，重新执行以补齐缺失查询 {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT)
    download(parser.parse_args().data)
