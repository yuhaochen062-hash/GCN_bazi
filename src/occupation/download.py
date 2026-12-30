"""从 Wikidata 公开查询接口读取必要字段，无姓名或网页抓取。"""

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ENDPOINT = "https://query.wikidata.org/sparql"
AGENT = "GCNBazi-research/0.1 (https://github.com/yuhaochen062-hash/GCN_bazi)"
COUNTRIES = ("Q17", "Q148", "Q865", "Q884")
FIELDS = ("country", "person", "job", "dob", "precision", "calendar", "gender")


DEFAULT_JOBS = ("Q937857", "Q33999", "Q177220", "Q10871364")


def query(country, jobs=DEFAULT_JOBS):
    if country not in COUNTRIES:
        raise ValueError(country)
    if not jobs or any(not (j.startswith("Q") and j[1:].isdigit()) for j in jobs):
        raise ValueError("职业编号无效")
    return """SELECT DISTINCT ?person ?job ?dob ?precision ?calendar ?gender WHERE {{
  VALUES ?job {{ {} }}
  ?person wdt:P27 wd:{} ; wdt:P106 ?job ; wdt:P31 wd:Q5 ;
          p:P569 ?claim .
  ?claim a wikibase:BestRank ; psv:P569 ?value .
  ?value wikibase:timeValue ?dob ; wikibase:timePrecision ?precision ;
         wikibase:timeCalendarModel ?calendar .
  OPTIONAL {{ ?person wdt:P21 ?gender }}
}}
""".format(" ".join("wd:" + j for j in jobs), country)


def parse_json(data):
    for binding in data["results"]["bindings"]:
        yield {k: v["value"] for k, v in binding.items()}


def normalized(row, country):
    return tuple((country if k == "country" else row.get(k, "")).rsplit("/", 1)[-1] for k in FIELDS)


def fetch(country, jobs=DEFAULT_JOBS):
    url = ENDPOINT + "?" + urlencode({"query": query(country, jobs), "format": "json"})
    req = Request(url, headers={"User-Agent": AGENT, "Accept": "application/sparql-results+json"})
    with urlopen(req, timeout=180) as response:
        data = json.load(response)
    return [normalized(r, country) for r in parse_json(data)]


def save(folder, country, rows, jobs=DEFAULT_JOBS):
    dest = folder / f"{country}.csv"
    if not rows or any(not all(r[:6]) or r[0] != country for r in rows):
        raise ValueError(f"{country} 查询为空或字段不完整")
    temp = dest.with_suffix(".part")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(sorted(set(rows)))
    temp.replace(dest)
    info = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "source": ENDPOINT,
        "query": query(country, jobs),
        "license": "CC0-1.0",
        "sha256": sha256(dest.read_bytes()).hexdigest(),
    }
    dest.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(country, len(rows), "行", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/wikidata"))
    p.add_argument("--countries", nargs="+", choices=COUNTRIES, default=COUNTRIES)
    args = p.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for country in args.countries:
        if (args.data / f"{country}.csv").exists():
            print(country, "已有缓存，未覆盖")
            continue
        save(args.data, country, fetch(country))
        time.sleep(3)


if __name__ == "__main__":
    main()
