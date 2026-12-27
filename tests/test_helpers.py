"""Unit tests for helper functions in main.py."""

import json
import os
import re
import sqlite3
from datetime import datetime, timedelta
from unittest.mock import patch

# Mock side-effect imports before importing main
with patch("os.makedirs"), patch("sqlite3.connect"):
    from main import parse_terms_days, calc_due_date, parse_json_object


# ---------------------------------------------------------------------------
# parse_terms_days
# ---------------------------------------------------------------------------


class TestParseTermsDays:
    """Tests for parse_terms_days."""

    def test_net_15(self):
        assert parse_terms_days("Net 15") == 15

    def test_net_30(self):
        assert parse_terms_days("Net 30") == 30

    def test_net_45(self):
        assert parse_terms_days("Net 45") == 45

    def test_net_60(self):
        assert parse_terms_days("Net 60") == 60

    def test_lowercase_net(self):
        assert parse_terms_days("net 30") == 30

    def test_mixed_case_net(self):
        assert parse_terms_days("Net  30") == 30

    def test_receipt_returns_zero(self):
        assert parse_terms_days("Receipt") == 0

    def test_upon_receipt_returns_zero(self):
        assert parse_terms_days("Upon Receipt") == 0

    def test_due_on_receipt_returns_zero(self):
        assert parse_terms_days("Due on Receipt") == 0

    def test_unknown_returns_default_15(self):
        assert parse_terms_days("COD") == 15

    def test_empty_string_returns_default_15(self):
        assert parse_terms_days("") == 15

    def test_none_returns_default_15(self):
        assert parse_terms_days(None) == 15

    def test_whitespace_only_returns_default_15(self):
        assert parse_terms_days("   ") == 15

    def test_net_with_leading_whitespace(self):
        assert parse_terms_days("  Net 10  ") == 10


# ---------------------------------------------------------------------------
# calc_due_date
# ---------------------------------------------------------------------------


class TestCalcDueDate:
    """Tests for calc_due_date."""

    def test_net_0_days_returns_base_date(self):
        """Net 0 (receipt) means the due date is the invoice date itself."""
        result = calc_due_date("01/15/2025", "Net 0")
        assert result == "01/15/2025"

    def test_net_15_days(self):
        """Net 15 adds 15 days to the base date."""
        result = calc_due_date("01/01/2025", "Net 15")
        assert result == "01/16/2025"

    def test_net_30_days(self):
        """Net 30 adds 30 days to the base date."""
        result = calc_due_date("01/01/2025", "Net 30")
        assert result == "01/31/2025"

    def test_net_30_crosses_year(self):
        """Net 30 from December crosses into the next year."""
        result = calc_due_date("12/15/2025", "Net 30")
        assert result == "01/14/2026"

    def test_receipt_terms_zero_days(self):
        """'Upon Receipt' terms should yield the same date."""
        result = calc_due_date("06/01/2025", "Upon Receipt")
        assert result == "06/01/2025"

    def test_invalid_base_date_falls_back_to_now(self):
        """An unparseable base date falls back to datetime.now()."""
        result = calc_due_date("not-a-date", "Net 0")
        # With Net 0, due date == base date (now), so format matches today
        expected = datetime.now().strftime("%m/%d/%Y")
        assert result == expected

    def test_invalid_base_date_net_15(self):
        """Invalid base date + Net 15 = today + 15 days."""
        result = calc_due_date("foo", "Net 15")
        expected = (datetime.now() + timedelta(days=15)).strftime("%m/%d/%Y")
        assert result == expected

    def test_default_terms_is_net_15(self):
        """Unknown terms default to 15-day payment period."""
        result = calc_due_date("03/01/2025", "COD")
        assert result == "03/16/2025"


# ---------------------------------------------------------------------------
# parse_json_object
# ---------------------------------------------------------------------------


class TestParseJsonObject:
    """Tests for parse_json_object."""

    def test_simple_valid_json(self):
        raw = '{"client_name": "John", "amount": 42.0}'
        result = parse_json_object(raw)
        assert result == {"client_name": "John", "amount": 42.0}

    def test_nested_json(self):
        raw = '{"a": {"b": [1, 2, 3]}}'
        result = parse_json_object(raw)
        assert result == {"a": {"b": [1, 2, 3]}}

    def test_markdown_code_fenced_json(self):
        """Markdown ```json ... ``` should be stripped."""
        raw = '```json\n{"key": "value"}\n```'
        result = parse_json_object(raw)
        assert result == {"key": "value"}

    def test_markdown_code_fenced_no_lang(self):
        """Markdown ``` without language specifier should still work."""
        raw = '```\n{"key": "value"}\n```'
        result = parse_json_object(raw)
        assert result == {"key": "value"}

    def test_text_before_and_after_fenced_json(self):
        """Surrounding prose with fenced JSON should extract the JSON."""
        raw = 'Here is the data:\n```json\n{"a": 1}\n```\nEnd.'
        result = parse_json_object(raw)
        assert result == {"a": 1}

    def test_malformed_json_raises_value_error(self):
        """Malformed JSON (missing closing brace) should raise ValueError."""
        raw = '{"key": "value"'
        try:
            parse_json_object(raw)
        except ValueError:
            pass
        else:
            assert False, "Expected ValueError"

    def test_no_json_object_raises_value_error(self):
        """Plain text with no JSON braces should raise ValueError."""
        raw = "Just some plain text with no JSON at all"
        try:
            parse_json_object(raw)
        except ValueError:
            pass
        else:
            assert False, "Expected ValueError"

    def test_empty_string_raises_value_error(self):
        raw = ""
        try:
            parse_json_object(raw)
        except ValueError:
            pass
        else:
            assert False, "Expected ValueError"

    def test_json_with_trailing_text(self):
        """JSON followed by prose should still parse."""
        raw = '{"status": "ok"} Done'
        result = parse_json_object(raw)
        assert result == {"status": "ok"}

    def test_json_with_null_values(self):
        """Null values in JSON should be preserved."""
        raw = '{"name": null, "value": 0}'
        result = parse_json_object(raw)
        assert result == {"name": None, "value": 0}

    def test_markdown_fenced_with_extra_content_inside(self):
        """Multiple key-value pairs inside fenced block."""
        raw = """Some preamble text.

```json
{
    "client_name": "Acme Corp",
    "job_site": "123 Main St",
    "labor_hours": 40
}
```

End of response."""
        result = parse_json_object(raw)
        assert result == {
            "client_name": "Acme Corp",
            "job_site": "123 Main St",
            "labor_hours": 40,
        }
