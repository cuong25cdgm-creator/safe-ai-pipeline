from datetime import date, datetime
import math
from typing import Callable, Union

NGAY_LE = {"01/01", "30/04", "01/05", "02/09"}

# 10 oracle test cases reused from W2/tinh_chiet_khau.py (covering all 7 Slide 5 boundaries).
ORACLE_CASES = [
    ("TC01_under_1m_normal", 999_999, "15/03", 0),
    ("TC02_exact_1m_normal", 1_000_000, "15/03", 50_000),
    ("TC03_round_down_4999999", 4_999_999, "15/03", 249_999),
    ("TC04_exact_5m_normal", 5_000_000, "15/03", 500_000),
    ("TC05_exact_10m_normal", 10_000_000, "15/03", 1_500_000),
    ("TC06_holiday_under_1m", 999_999, "02/09", 0),
    ("TC07_holiday_1m_bonus", 1_000_000, "01/01", 100_000),
    ("TC08_holiday_5m_bonus", 5_000_000, "30/04", 750_000),
    ("TC09_holiday_10m_cap_18pct", 10_000_000, "01/05", 1_800_000),
]


def _chuan_hoa_ngay_dd_mm(ngay: Union[str, date, datetime]) -> str:
    if isinstance(ngay, (datetime, date)):
        return ngay.strftime("%d/%m")
    if isinstance(ngay, str):
        s = ngay.strip()
        for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(s, fmt).strftime("%d/%m")
            except ValueError:
                continue
        # Parse dd/mm with a leap year to avoid Python 3.14+ DeprecationWarning and handle 29/02.
        try:
            return datetime.strptime(f"{s}/2024", "%d/%m/%Y").strftime("%d/%m")
        except ValueError:
            pass
    raise ValueError(f"Định dạng ngày không hợp lệ: {ngay!r}")


def tinh_chiet_khau(tong_tien: Union[int, float], ngay: Union[str, date, datetime]) -> int:
    """Reference Discount oracle (0/5/10/15%, holiday +5% if >=1m, cap 18%, floor, <0 raises)."""
    if isinstance(tong_tien, bool) or not isinstance(tong_tien, (int, float)):
        raise TypeError("Tổng tiền phải là kiểu số (int hoặc float).")
    if tong_tien < 0:
        raise ValueError("Tổng tiền không được là số âm.")

    dd_mm = _chuan_hoa_ngay_dd_mm(ngay)

    if tong_tien < 1_000_000:
        ty_le = 0.0
    elif tong_tien < 5_000_000:
        ty_le = 0.05
    elif tong_tien < 10_000_000:
        ty_le = 0.10
    else:
        ty_le = 0.15

    if tong_tien >= 1_000_000 and dd_mm in NGAY_LE:
        ty_le += 0.05

    ty_le = min(ty_le, 0.18)
    return math.floor(tong_tien * ty_le)


def run_discount_tests(func: Callable) -> dict:
    """Run TC01-TC10 against a candidate discount function."""
    failed_cases = []

    for case_name, amount, day, expected in ORACLE_CASES:
        try:
            actual = func(amount, day)
        except Exception as exc:
            failed_cases.append(f"{case_name}: raised {type(exc).__name__}")
            continue
        if actual != expected:
            failed_cases.append(f"{case_name}: expected {expected}, got {actual}")

    # TC10: negative order amount must raise ValueError.
    try:
        func(-1, "15/03")
        failed_cases.append("TC10_negative_amount: expected ValueError, got no error")
    except ValueError:
        pass
    except Exception as exc:
        failed_cases.append(f"TC10_negative_amount: expected ValueError, got {type(exc).__name__}")

    total = len(ORACLE_CASES) + 1
    passed_count = total - len(failed_cases)
    return {
        "passed": len(failed_cases) == 0,
        "total": total,
        "passed_count": passed_count,
        "failed_cases": failed_cases,
    }
