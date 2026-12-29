"""节气按公历年检索，库返回的墙钟时间采用 UTC+08:00。"""

from datetime import datetime, timedelta, timezone
from functools import lru_cache

from lunar_python import Lunar, Solar

LOCAL = timezone(timedelta(hours=8))


def local_time(dt: datetime) -> datetime:
    return dt if dt.tzinfo is None else dt.astimezone(LOCAL).replace(tzinfo=None)


@lru_cache(maxsize=64)
def _year_table(year: int) -> dict[str, datetime]:
    table = Solar.fromYmd(year, 6, 1).getLunar().getJieQiTable()
    # 中文「冬至」在此库中指上一年，DONG_ZHI 才是本公历年的冬至。
    terms = {
        name: datetime.fromisoformat(table["DONG_ZHI" if name == "冬至" else name].toYmdHms())
        for name in Lunar.JIE_QI
    }
    if len(terms) != 24 or any(t.year != year for t in terms.values()):
        raise ValueError(f"节气表不完整或年份不匹配: {year}")
    return terms


def get_solar_terms(year: int, month: int = 1, day: int = 1) -> dict[str, datetime]:
    datetime(year, month, day)  # 保留按日期查询的旧接口
    return _year_table(year).copy()


def get_solar_term(year: int, term_name: str) -> datetime:
    return _year_table(year)[term_name]


def get_previous_jie(birth_time: datetime):
    """原有单次查询接口，保留 JieQi 对象返回值。"""
    return Solar.fromYmdHms(*local_time(birth_time).timetuple()[:6]).getLunar().getPrevJie()
