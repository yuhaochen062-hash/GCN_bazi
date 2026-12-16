Tiangan = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"]
Dizhi = ["子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"]
JIE = [
    "立春", "惊蛰", "清明", "立夏",
    "芒种", "小暑", "立秋", "白露",
    "寒露", "立冬", "大雪", "小寒"
]
# JDN(2024-01-01) = 2460311，此日为甲子(#0)
from julian_day import gregorian_to_jdn
from datetime import datetime
from solar_terms import get_previous_jie
from solar_terms import get_solar_term

#日柱
def generate_ganzhi_cycle(index):
    tiangan_index = index % 10
    dizhi_index = index % 12
    return tiangan_index,dizhi_index

def calculate_day_pillar(year, month, day):
    jdn = gregorian_to_jdn(year, month, day)
    reference = 2460311
    days_since_reference = jdn - reference
    day_index = days_since_reference % 60
    return generate_ganzhi_cycle(day_index)

#时柱
def calculate_hour_pillar(year, month, day, hour):
    rigan_index, _ = calculate_day_pillar(year, month, day)


    if hour == 23:
        rigan_index = rigan_index + 1
    
    rigan_index = rigan_index % 5
    tiangan_index = 0 + 2 * rigan_index
    dizhi_index = (( hour + 1 ) // 2 ) % 12
    tiangan_index = (tiangan_index + dizhi_index) % 10
    return tiangan_index, dizhi_index

#年柱
def calculate_year_pillar(birth_time: datetime) -> tuple[int, int]:
    
    t = get_solar_term(birth_time.year, "立春")
    if birth_time < t:
        year = birth_time.year - 1
    else:
        year = birth_time.year  
    year_index = (year - 1984) % 60
    return generate_ganzhi_cycle(year_index)

#月柱
def calculate_month_pillar(birth_time: datetime) -> tuple[int, int]:
    year_tiangan_index, _ = calculate_year_pillar(birth_time)
    
    jieqi = get_previous_jie(birth_time).getName()
    month_index = JIE.index(jieqi)
    month_dizhi_index = (month_index + 2) % 12
    month_tiangan_index = ((year_tiangan_index % 5) * 2 + 2 + month_index) % 10
    return month_tiangan_index, month_dizhi_index

def calculate_bazi(birth_time: datetime) -> dict[str, tuple[int, int]]:
    year_tiangan_index, year_dizhi_index = calculate_year_pillar(birth_time)
    month_tiangan_index, month_dizhi_index = calculate_month_pillar(birth_time)
    day_tiangan_index, day_dizhi_index = calculate_day_pillar(birth_time.year, birth_time.month, birth_time.day)
    hour_tiangan_index, hour_dizhi_index = calculate_hour_pillar(birth_time.year, birth_time.month, birth_time.day, birth_time.hour)
    return {
        "year": (year_tiangan_index, year_dizhi_index),
        "month": (month_tiangan_index, month_dizhi_index),  
        "day": (day_tiangan_index, day_dizhi_index),
        "hour": (hour_tiangan_index, hour_dizhi_index)
    }

def bazi_to_string(bazi: dict[str, tuple[int, int]]) -> dict[str, str]:
    return {
        name: Tiangan[tiangan] + Dizhi[dizhi]
        for name, (tiangan, dizhi) in bazi.items()
    }
    

if __name__ == "__main__":
    birth_time = datetime(2024, 1, 1, 12, 0, 0)
    bazi = calculate_bazi(birth_time)

    for name, (tiangan, dizhi) in bazi.items():
        print(name, Tiangan[tiangan] + Dizhi[dizhi])