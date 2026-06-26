"""Date helpers shared across pipeline stages."""

from datetime import datetime
from dateutil.relativedelta import relativedelta


def generate_first_of_month_dates(start_date_str, end_date_str):
    """Return a list of 'YYYY-MM-DD' strings, one per month start, inclusive.

    start_date_str is the first month to include (e.g. '2023-01-01') and
    end_date_str is the last month to include (e.g. '2024-12-01'). Returns the
    month start dates from start to end inclusive.
    """
    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")

    dates = []
    current = datetime(start_date.year, start_date.month, 1)
    while current <= end_date:
        dates.append(current.strftime("%Y-%m-%d"))
        current = current + relativedelta(months=1)
    return dates


def add_months(date_str, months):
    """Return the month-start date 'months' after date_str, as 'YYYY-MM-DD'."""
    d = datetime.strptime(date_str, "%Y-%m-%d")
    return (d + relativedelta(months=months)).strftime("%Y-%m-%d")
