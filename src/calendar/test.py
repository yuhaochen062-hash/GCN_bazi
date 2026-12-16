from lunar_python import Solar, Lunar   
from pillars import calculate_bazi, bazi_to_string
import random
from datetime import datetime, timedelta

test_cases = [
    # 立春换年、换月
    datetime(2024, 2, 4, 16, 27, 6),
    datetime(2024, 2, 4, 16, 27, 7),
    datetime(2024, 2, 4, 16, 27, 8),

    # 惊蛰换月
    datetime(2024, 3, 5, 10, 22, 44),
    datetime(2024, 3, 5, 10, 22, 45),
    datetime(2024, 3, 5, 10, 22, 46),

    # 晚子时与零点换日
    datetime(2024, 1, 1, 22, 59, 59),
    datetime(2024, 1, 1, 23, 0, 0),
    datetime(2024, 1, 1, 23, 59, 59),
    datetime(2024, 1, 2, 0, 0, 0),

    # 闰年
    datetime(2024, 2, 28, 23, 59, 59),
    datetime(2024, 2, 29, 0, 0, 0),
    datetime(2024, 2, 29, 23, 59, 59),
    datetime(2024, 3, 1, 0, 0, 0),
]

def calculate_reference_bazi(birth_time: datetime) -> dict:

    solar = Solar.fromYmdHms(
        birth_time.year,
        birth_time.month,
        birth_time.day,
        birth_time.hour,
        birth_time.minute,
        birth_time.second
    )

    lunar = solar.getLunar()
    eight_char = lunar.getEightChar()

    eight_char.setSect(2)
    return {
            "year": (eight_char.getYear()),
            "month": (eight_char.getMonth()),
            "day": (eight_char.getDay()),
            "hour": (eight_char.getTime())
        }

def generate_random_birth_time(
    start: datetime,
    end: datetime
    ) -> datetime:
    total_seconds = int((end - start).total_seconds())
    offset = random.randrange(total_seconds)
    birth_time = start + timedelta(seconds=offset)
    return birth_time



if __name__ == "__main__":
    for i in range(len(test_cases)):
        birth_time = test_cases[i]
        bazi = calculate_bazi(birth_time)
        reference_bazi = calculate_reference_bazi(birth_time)
        assert bazi_to_string(bazi) == reference_bazi, (
            f"Test failed for birth time {birth_time}. "
            f"Expected: {reference_bazi}, Got: {bazi_to_string(bazi)}"
        )
        print(f"Test passed for birth time {birth_time}. Bazi: {bazi_to_string(bazi)}")