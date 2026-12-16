"""Legacy ledger utilities.

This module grew over many years; most functions are used by reports that are not in this repository, so their
behaviour must not change unless a ticket says so.
"""
import re
from collections import defaultdict

ACCOUNT_CODE = re.compile(r"^[A-Z]{3}-\d{4}$")


# --- Fees per customer tier -------------------------------------------------------------------------------------------


def fee_for_bronze(amount):
    """Fee for a bronze transaction of ``amount``: 1.2% plus 0.30, at least 1.00 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.012 + 0.3
    return round(max(fee, 1.0), 2)


def fee_for_silver(amount):
    """Fee for a silver transaction of ``amount``: 1.0% plus 0.25, at least 0.90 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.01 + 0.25
    return round(max(fee, 0.9), 2)


def fee_for_gold(amount):
    """Fee for a gold transaction of ``amount``: 0.8% plus 0.20, at least 0.75 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.008 + 0.2
    return round(max(fee, 0.75), 2)


def fee_for_platinum(amount):
    """Fee for a platinum transaction of ``amount``: 0.6% plus 0.15, at least 0.60 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.006 + 0.15
    return round(max(fee, 0.6), 2)


def fee_for_student(amount):
    """Fee for a student transaction of ``amount``: 0.5% plus 0.00, at least 0.25 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.005 + 0.0
    return round(max(fee, 0.25), 2)


def fee_for_charity(amount):
    """Fee for a charity transaction of ``amount``: 0.0% plus 0.00, at least 0.00 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.0 + 0.0
    return round(max(fee, 0.0), 2)


def fee_for_merchant(amount):
    """Fee for a merchant transaction of ``amount``: 1.5% plus 0.35, at least 1.50 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.015 + 0.35
    return round(max(fee, 1.5), 2)


def fee_for_wholesale(amount):
    """Fee for a wholesale transaction of ``amount``: 0.4% plus 0.50, at least 2.00 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.004 + 0.5
    return round(max(fee, 2.0), 2)


def fee_for_intl(amount):
    """Fee for a intl transaction of ``amount``: 2.5% plus 0.45, at least 2.50 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.025 + 0.45
    return round(max(fee, 2.5), 2)


def fee_for_crypto(amount):
    """Fee for a crypto transaction of ``amount``: 3.0% plus 0.60, at least 3.00 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.03 + 0.6
    return round(max(fee, 3.0), 2)


def fee_for_payroll(amount):
    """Fee for a payroll transaction of ``amount``: 0.2% plus 0.10, at least 0.40 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.002 + 0.1
    return round(max(fee, 0.4), 2)


def fee_for_escrow(amount):
    """Fee for a escrow transaction of ``amount``: 0.9% plus 1.00, at least 5.00 unless the amount is 0."""
    if amount < 0:
        raise ValueError("negative amount")
    if amount == 0:
        return 0.0
    fee = amount * 0.009 + 1.0
    return round(max(fee, 5.0), 2)


# --- Statement lines ---------------------------------------------------------------------------------------------------


def format_debit_line(entry):
    """One statement line for a debit: ``DR <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"DR {entry['account']} {entry['amount']:>12.2f} {memo}"


def format_credit_line(entry):
    """One statement line for a credit: ``CR <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"CR {entry['account']} {entry['amount']:>12.2f} {memo}"


def format_transfer_line(entry):
    """One statement line for a transfer: ``TR <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"TR {entry['account']} {entry['amount']:>12.2f} {memo}"


def format_refund_line(entry):
    """One statement line for a refund: ``RF <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"RF {entry['account']} {entry['amount']:>12.2f} {memo}"


def format_fee_line(entry):
    """One statement line for a fee: ``FE <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"FE {entry['account']} {entry['amount']:>12.2f} {memo}"


def format_interest_line(entry):
    """One statement line for a interest: ``IN <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"IN {entry['account']} {entry['amount']:>12.2f} {memo}"


def format_adjustment_line(entry):
    """One statement line for a adjustment: ``AJ <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"AJ {entry['account']} {entry['amount']:>12.2f} {memo}"


def format_reversal_line(entry):
    """One statement line for a reversal: ``RV <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"RV {entry['account']} {entry['amount']:>12.2f} {memo}"


def format_deposit_line(entry):
    """One statement line for a deposit: ``DP <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"DP {entry['account']} {entry['amount']:>12.2f} {memo}"


def format_withdrawal_line(entry):
    """One statement line for a withdrawal: ``WD <account> <amount, 2 decimals, width 12> <memo>``."""
    memo = entry.get("memo", "").strip() or "-"
    return f"WD {entry['account']} {entry['amount']:>12.2f} {memo}"


# --- Field checks ------------------------------------------------------------------------------------------------------

_CURRENCY = re.compile(r"^[A-Z]{3}$")


def is_valid_currency(value):
    """Whether ``value`` is a well-formed currency."""
    return isinstance(value, str) and bool(_CURRENCY.match(value))

_IBAN_COUNTRY = re.compile(r"^[A-Z]{2}$")


def is_valid_iban_country(value):
    """Whether ``value`` is a well-formed iban country."""
    return isinstance(value, str) and bool(_IBAN_COUNTRY.match(value))

_BATCH_ID = re.compile(r"^B\d{6}$")


def is_valid_batch_id(value):
    """Whether ``value`` is a well-formed batch id."""
    return isinstance(value, str) and bool(_BATCH_ID.match(value))

_INVOICE_NO = re.compile(r"^INV-\d{5}$")


def is_valid_invoice_no(value):
    """Whether ``value`` is a well-formed invoice no."""
    return isinstance(value, str) and bool(_INVOICE_NO.match(value))

_COST_CENTER = re.compile(r"^CC\d{3}$")


def is_valid_cost_center(value):
    """Whether ``value`` is a well-formed cost center."""
    return isinstance(value, str) and bool(_COST_CENTER.match(value))

_TAX_CODE = re.compile(r"^T[0-9A-F]{2}$")


def is_valid_tax_code(value):
    """Whether ``value`` is a well-formed tax code."""
    return isinstance(value, str) and bool(_TAX_CODE.match(value))

_VENDOR_ID = re.compile(r"^V-\d{4}-[A-Z]$")


def is_valid_vendor_id(value):
    """Whether ``value`` is a well-formed vendor id."""
    return isinstance(value, str) and bool(_VENDOR_ID.match(value))

_PERIOD = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def is_valid_period(value):
    """Whether ``value`` is a well-formed period."""
    return isinstance(value, str) and bool(_PERIOD.match(value))

_LEDGER_TAG = re.compile(r"^[a-z]+(-[a-z]+)*$")


def is_valid_ledger_tag(value):
    """Whether ``value`` is a well-formed ledger tag."""
    return isinstance(value, str) and bool(_LEDGER_TAG.match(value))

_APPROVAL_CODE = re.compile(r"^[A-Z]{2}\d{2}[A-Z]{2}$")


def is_valid_approval_code(value):
    """Whether ``value`` is a well-formed approval code."""
    return isinstance(value, str) and bool(_APPROVAL_CODE.match(value))


# --- Limits ------------------------------------------------------------------------------------------------------------

DAILY_CARD_LIMIT = 2000


def remaining_daily_card_limit(used, limit=DAILY_CARD_LIMIT):
    """Unused part of the daily card limit (default 2000); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

DAILY_ATM_LIMIT = 500


def remaining_daily_atm_limit(used, limit=DAILY_ATM_LIMIT):
    """Unused part of the daily atm limit (default 500); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

WEEKLY_TRANSFER_LIMIT = 10000


def remaining_weekly_transfer_limit(used, limit=WEEKLY_TRANSFER_LIMIT):
    """Unused part of the weekly transfer limit (default 10000); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

MONTHLY_WIRE_LIMIT = 50000


def remaining_monthly_wire_limit(used, limit=MONTHLY_WIRE_LIMIT):
    """Unused part of the monthly wire limit (default 50000); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

SINGLE_CHECK_LIMIT = 2500


def remaining_single_check_limit(used, limit=SINGLE_CHECK_LIMIT):
    """Unused part of the single check limit (default 2500); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

REFUND_WINDOW_LIMIT = 30


def remaining_refund_window_limit(used, limit=REFUND_WINDOW_LIMIT):
    """Unused part of the refund window limit (default 30); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

CASH_DEPOSIT_LIMIT = 9000


def remaining_cash_deposit_limit(used, limit=CASH_DEPOSIT_LIMIT):
    """Unused part of the cash deposit limit (default 9000); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

INTL_CARD_LIMIT = 1500


def remaining_intl_card_limit(used, limit=INTL_CARD_LIMIT):
    """Unused part of the intl card limit (default 1500); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

P2P_LIMIT = 1000


def remaining_p2p_limit(used, limit=P2P_LIMIT):
    """Unused part of the p2p limit (default 1000); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

MERCHANT_PAYOUT_LIMIT = 25000


def remaining_merchant_payout_limit(used, limit=MERCHANT_PAYOUT_LIMIT):
    """Unused part of the merchant payout limit (default 25000); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

LOAN_DRAW_LIMIT = 15000


def remaining_loan_draw_limit(used, limit=LOAN_DRAW_LIMIT):
    """Unused part of the loan draw limit (default 15000); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)

GIFT_CARD_LIMIT = 250


def remaining_gift_card_limit(used, limit=GIFT_CARD_LIMIT):
    """Unused part of the gift card limit (default 250); never negative. ``used`` must be >= 0."""
    if used < 0:
        raise ValueError("negative usage")
    return max(limit - used, 0)


# --- Risk scores -------------------------------------------------------------------------------------------------------


def risk_score_card_present(amount, country_risk, history_len):
    """Risk score 0-100 of a card present payment: size, country risk (0-10) and customer history."""
    score = 0.3 * min(amount / 5000, 1.0) * 100
    score += 2.0 * country_risk
    score -= min(history_len, 24) * 0.5
    return int(max(0, min(100, round(score))))


def risk_score_card_online(amount, country_risk, history_len):
    """Risk score 0-100 of a card online payment: size, country risk (0-10) and customer history."""
    score = 0.5 * min(amount / 2000, 1.0) * 100
    score += 3.0 * country_risk
    score -= min(history_len, 24) * 0.75
    return int(max(0, min(100, round(score))))


def risk_score_wire(amount, country_risk, history_len):
    """Risk score 0-100 of a wire payment: size, country risk (0-10) and customer history."""
    score = 0.6 * min(amount / 50000, 1.0) * 100
    score += 4.0 * country_risk
    score -= min(history_len, 36) * 0.5
    return int(max(0, min(100, round(score))))


def risk_score_ach(amount, country_risk, history_len):
    """Risk score 0-100 of a ach payment: size, country risk (0-10) and customer history."""
    score = 0.2 * min(amount / 20000, 1.0) * 100
    score += 1.5 * country_risk
    score -= min(history_len, 12) * 1.0
    return int(max(0, min(100, round(score))))


def risk_score_p2p(amount, country_risk, history_len):
    """Risk score 0-100 of a p2p payment: size, country risk (0-10) and customer history."""
    score = 0.4 * min(amount / 1000, 1.0) * 100
    score += 2.5 * country_risk
    score -= min(history_len, 12) * 1.5
    return int(max(0, min(100, round(score))))


def risk_score_crypto_out(amount, country_risk, history_len):
    """Risk score 0-100 of a crypto out payment: size, country risk (0-10) and customer history."""
    score = 0.8 * min(amount / 10000, 1.0) * 100
    score += 5.0 * country_risk
    score -= min(history_len, 6) * 1.0
    return int(max(0, min(100, round(score))))


def risk_score_check(amount, country_risk, history_len):
    """Risk score 0-100 of a check payment: size, country risk (0-10) and customer history."""
    score = 0.25 * min(amount / 5000, 1.0) * 100
    score += 1.0 * country_risk
    score -= min(history_len, 24) * 0.25
    return int(max(0, min(100, round(score))))


def risk_score_cash_in(amount, country_risk, history_len):
    """Risk score 0-100 of a cash in payment: size, country risk (0-10) and customer history."""
    score = 0.35 * min(amount / 9000, 1.0) * 100
    score += 3.5 * country_risk
    score -= min(history_len, 48) * 0.4
    return int(max(0, min(100, round(score))))


def risk_score_refund(amount, country_risk, history_len):
    """Risk score 0-100 of a refund payment: size, country risk (0-10) and customer history."""
    score = 0.15 * min(amount / 2000, 1.0) * 100
    score += 1.0 * country_risk
    score -= min(history_len, 12) * 0.5
    return int(max(0, min(100, round(score))))


def risk_score_payout(amount, country_risk, history_len):
    """Risk score 0-100 of a payout payment: size, country risk (0-10) and customer history."""
    score = 0.45 * min(amount / 25000, 1.0) * 100
    score += 2.0 * country_risk
    score -= min(history_len, 24) * 0.6
    return int(max(0, min(100, round(score))))


def risk_score_standing_order(amount, country_risk, history_len):
    """Risk score 0-100 of a standing order payment: size, country risk (0-10) and customer history."""
    score = 0.1 * min(amount / 5000, 1.0) * 100
    score += 0.5 * country_risk
    score -= min(history_len, 60) * 0.2
    return int(max(0, min(100, round(score))))


def risk_score_chargeback(amount, country_risk, history_len):
    """Risk score 0-100 of a chargeback payment: size, country risk (0-10) and customer history."""
    score = 0.7 * min(amount / 3000, 1.0) * 100
    score += 2.0 * country_risk
    score -= min(history_len, 6) * 2.0
    return int(max(0, min(100, round(score))))


# --- Accounts ----------------------------------------------------------------------------------------------------------


def normalize_account_code(code):
    """Return the canonical account code ``AAA-0000`` (three capital letters, a dash, four digits).

    Raises ValueError for anything that is not already in exactly that form.
    """
    if not isinstance(code, str) or not ACCOUNT_CODE.match(code):
        raise ValueError(f"bad account code {code!r}")
    return code


def post_entry(journal, account, amount, memo=""):
    """Append an entry to ``journal`` (a list) and return it; the account code is normalized."""
    entry = {"account": normalize_account_code(account), "amount": round(float(amount), 2), "memo": memo}
    journal.append(entry)
    return entry


def account_balance(journal, account):
    """Sum of the amounts posted to ``account``."""
    code = normalize_account_code(account)
    return round(sum(e["amount"] for e in journal if e["account"] == code), 2)


def group_by_account(journal):
    """Account code -> list of amounts, in posting order, accounts sorted."""
    groups = defaultdict(list)
    for entry in journal:
        groups[entry["account"]].append(entry["amount"])
    return {code: groups[code] for code in sorted(groups)}


def reconcile(journal, statement, tolerance=0.01):
    """Accounts whose journal balance differs from ``statement[account]`` by more than ``tolerance``, sorted."""
    balances = {code: round(sum(amounts), 2) for code, amounts in group_by_account(journal).items()}
    codes = set(balances) | {normalize_account_code(code) for code in statement}
    normalized = {normalize_account_code(code): value for code, value in statement.items()}
    return sorted(c for c in codes if abs(balances.get(c, 0.0) - normalized.get(c, 0.0)) > tolerance)


# --- Calendar ----------------------------------------------------------------------------------------------------------


def fiscal_quarter(month, start_month=1):
    """Quarter 1-4 of ``month`` (1-12) in a fiscal year starting at ``start_month``."""
    if not 1 <= month <= 12 or not 1 <= start_month <= 12:
        raise ValueError("month out of range")
    return (month - start_month) % 12 // 3 + 1


def days_in_month(year, month):
    """Days in ``month`` of ``year`` (Gregorian)."""
    if month == 2:
        leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        return 29 if leap else 28
    return 30 if month in (4, 6, 9, 11) else 31


def period_label(year, month):
    """``YYYY-MM`` label of a period."""
    return f"{year:04d}-{month:02d}"


def next_period(year, month):
    """The period after (year, month)."""
    return (year + 1, 1) if month == 12 else (year, month + 1)


def previous_period(year, month):
    """The period before (year, month)."""
    return (year - 1, 12) if month == 1 else (year, month - 1)


# --- Amounts -----------------------------------------------------------------------------------------------------------


def split_amount(amount, parts):
    """Split ``amount`` into ``parts`` cent-exact shares; the first shares take the extra cents."""
    cents = round(amount * 100)
    base, extra = divmod(cents, parts)
    return [(base + (1 if i < extra else 0)) / 100 for i in range(parts)]


def apply_rate(amount, rate_percent):
    """``amount`` grown by ``rate_percent`` percent, rounded to cents."""
    return round(amount * (1 + rate_percent / 100), 2)


def compound(amount, rate_percent, periods):
    """``amount`` compounded ``periods`` times at ``rate_percent`` per period, rounded once at the end."""
    value = amount
    for _ in range(periods):
        value *= 1 + rate_percent / 100
    return round(value, 2)


def clamp_amount(amount, low, high):
    """``amount`` limited to [low, high]."""
    return max(low, min(high, amount))


def sign_label(amount):
    """``DR`` for a negative amount, ``CR`` otherwise."""
    return "DR" if amount < 0 else "CR"


def parse_amount(text):
    """Parse ``1,234.50`` or ``(1,234.50)`` (negative) into a float."""
    text = text.strip()
    negative = text.startswith("(") and text.endswith(")")
    value = float(text.strip("()").replace(",", ""))
    return -value if negative else value


def format_amount(value):
    """``1,234.50`` style, negatives in parentheses."""
    text = f"{abs(value):,.2f}"
    return f"({text})" if value < 0 else text

