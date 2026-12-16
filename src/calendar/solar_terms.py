from datetime import datetime
from lunar_python import Solar, Lunar

# 获取指定日期当年的节气信息
def get_solar_terms(year: int, month: int, day: int) -> dict[str, datetime]:
    solar = Solar.fromYmd(year, month, day)
    lunar = solar.getLunar()
    jieqi = lunar.getJieQiTable()
    return {
        name: datetime.fromisoformat(jieqi[name].toYmdHms())
        for name in Lunar.JIE_QI
        if name in jieqi
    }

# 获取指定年份的节气信息
def get_solar_term(year: int, term_name: str) -> datetime:
    return get_solar_terms(year,1,1).get(term_name)

# 获取指定日期的当前一个节气
def get_previous_jie(birth_time: datetime):
    solar = Solar.fromYmdHms(birth_time.year, birth_time.month, birth_time.day, birth_time.hour, birth_time.minute, birth_time.second)
    lunar = solar.getLunar()
    return lunar.getPrevJie()


if __name__ == "__main__":
    test_cases = [
    (datetime(2024, 1, 1, 0, 0, 0), "大雪"),
    (datetime(2024, 2, 1, 12, 0, 0), "小寒"),
    (datetime(2024, 2, 4, 16, 27, 6), "小寒"),
    (datetime(2024, 2, 4, 16, 27, 7), "立春"),
    (datetime(2024, 2, 4, 16, 27, 8), "立春"),
    (datetime(2024, 2, 20, 12, 0, 0), "立春"),
    (datetime(2024, 3, 6, 12, 0, 0), "惊蛰"),
    (datetime(2024, 12, 31, 12, 0, 0), "大雪"),
    ]

    for birth_time, expected in test_cases:
        jie = get_previous_jie(birth_time)
        actual = jie.getName()

        assert actual == expected, (
            f"{birth_time}: expected {expected}, got {actual}"
        )

        print(birth_time, actual, "PASS")