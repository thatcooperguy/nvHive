"""Tests for nvh.core.cost_tracker and the `nvh costs` command.

The report is read from the real ledger: the ``query_logs`` table of the
default database under the throwaway ``NVH_HOME`` that tests/conftest.py
gives every test. Nothing here mocks the repository.
"""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from typer.testing import CliRunner

import nvh.cli.main as cli_main
import nvh.core.cost_tracker as cost_tracker
import nvh.storage.repository as repo
from nvh.core.cost_tracker import (
    PERIODS,
    CostReport,
    format_cost_report,
    get_cost_report,
    period_start,
)
from nvh.storage.models import QueryLog

# A cloud model id no price source knows: not in capabilities.yaml, not in
# LiteLLM's table, and openai is not a zero-cost provider.
UNPRICED_MODEL = "nvh-test-model-nobody-prices"


@pytest.fixture()
async def ledger():
    """The default ledger under the hermetic NVH_HOME, opened and closed on this test's loop."""
    await repo.close_db()
    await repo.init_db()
    assert Path(os.environ["NVH_HOME"]).resolve() in repo._db_path.resolve().parents
    yield repo
    await repo.close_db()


async def _seed_mixed() -> None:
    """Two local Ollama calls and one priced cloud call, all logged now."""
    for _ in range(2):
        await repo.log_query(
            mode="simple", provider="ollama", model="nemotron-mini",
            input_tokens=1000, output_tokens=500,
        )
    await repo.log_query(
        mode="simple", provider="openai", model="gpt-4o",
        input_tokens=100, output_tokens=50, cost_usd=Decimal("0.005"),
    )


class TestCostReport:
    def test_default_values(self):
        r = CostReport()
        assert r.period == "today"
        assert r.total_queries == 0
        assert r.cloud_queries == 0
        assert r.local_queries == 0
        assert r.cloud_cost_usd == Decimal(0)
        assert r.local_cost_usd == Decimal(0)
        assert r.savings_usd == Decimal(0)
        assert r.top_providers == []
        assert r.input_tokens == 0 and r.output_tokens == 0
        assert r.spend_usd == Decimal(0)
        assert r.cost_known is True

    def test_spend_is_cloud_plus_local(self):
        r = CostReport(cloud_cost_usd=Decimal("0.02"), local_cost_usd=Decimal("0.01"))
        assert r.spend_usd == Decimal("0.03")

    def test_unpriced_rows_make_the_cost_unknown(self):
        assert CostReport(unpriced={"openai": 2}).cost_known is False


class TestPeriodStart:
    # 2026-11-18 is a Wednesday.
    NOW = datetime(2026, 11, 18, 15, 30, 45, tzinfo=UTC)

    def test_today_is_utc_midnight(self):
        assert period_start("today", self.NOW) == datetime(2026, 11, 18, tzinfo=UTC)

    def test_week_starts_on_monday(self):
        assert period_start("week", self.NOW) == datetime(2026, 11, 16, tzinfo=UTC)
        monday = datetime(2026, 11, 16, 0, 0, 1, tzinfo=UTC)
        assert period_start("week", monday) == datetime(2026, 11, 16, tzinfo=UTC)

    def test_month_starts_on_the_first(self):
        assert period_start("month", self.NOW) == datetime(2026, 11, 1, tzinfo=UTC)

    def test_another_zone_is_read_in_utc(self):
        # 23:30 on the 17th in UTC-5 is already 04:30 on the 18th in UTC.
        local = datetime(2026, 11, 17, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
        assert period_start("today", local) == datetime(2026, 11, 18, tzinfo=UTC)

    def test_unknown_period_is_refused(self):
        with pytest.raises(ValueError, match="today, week, month"):
            period_start("yesterday", self.NOW)


class TestGetCostReport:
    async def test_empty_ledger_reports_no_queries(self, ledger):
        report = await get_cost_report("today")
        assert report.period == "today"
        assert report.total_queries == 0
        assert report.spend_usd == Decimal(0)
        assert report.cost_known is True
        assert report.since == period_start("today")
        assert "No queries recorded in this period." in format_cost_report(report)

    async def test_reads_queries_tokens_and_spend_from_the_ledger(self, ledger):
        await _seed_mixed()
        report = await get_cost_report("today")

        assert report.total_queries == 3
        assert report.local_queries == 2 and report.cloud_queries == 1
        assert report.input_tokens == 2100 and report.output_tokens == 1050
        assert report.cloud_cost_usd == Decimal("0.005")
        assert report.local_cost_usd == Decimal(0)
        assert report.spend_usd == Decimal("0.005")
        assert report.cost_known is True and report.unpriced == {}
        # Most-used first; each provider carries its own spend.
        assert report.top_providers == [("ollama", 2, Decimal(0)), ("openai", 1, Decimal("0.005"))]

    async def test_agrees_with_budget_status_and_savings(self, ledger):
        """The figures are the ones `nvh budget status` and `nvh savings` print from the same rows."""
        await _seed_mixed()
        today = await get_cost_report("today")
        month = await get_cost_report("month")

        assert today.spend_usd == await repo.get_spend("daily")
        assert today.total_queries == await repo.get_query_count("daily")
        assert month.spend_usd == await repo.get_spend("monthly")
        assert month.total_queries == await repo.get_query_count("monthly")
        # 2 x (1000 in at $2.50/1M + 500 out at $10/1M): the GPT-4o baseline.
        assert today.savings_usd == Decimal("0.015")
        assert month.savings_usd == (await repo.get_savings("monthly"))["total_savings"]

    async def test_unpriced_cloud_model_is_cost_unknown_not_local(self, ledger):
        """A cloud call logged at $0 because nothing prices its model is neither free nor local."""
        await repo.log_query(
            mode="simple", provider="ollama", model="nemotron-mini",
            input_tokens=10, output_tokens=10,
        )
        for _ in range(2):
            await repo.log_query(
                mode="simple", provider="openai", model=UNPRICED_MODEL,
                input_tokens=4000, output_tokens=4000,
            )
        report = await get_cost_report("today")

        assert report.unpriced == {"openai": 2}
        assert report.cost_known is False
        assert report.cloud_queries == 2 and report.local_queries == 1
        # Only the Ollama call's twenty tokens count as savings.
        assert report.savings_usd == 10 * repo._GPT4O_INPUT_COST_PER_TOKEN + 10 * repo._GPT4O_OUTPUT_COST_PER_TOKEN

        text = format_cost_report(report)
        assert "Cloud       : 2  (cost unknown)" in text
        assert "Local       : 1  ($0.0000)" in text
        assert "Spend         : cost unknown" in text
        assert "Cost unknown: 2 queries ran on models no price table covers." in text
        openai_row = next(line for line in text.splitlines() if line.strip().startswith("openai"))
        assert openai_row.endswith("cost unknown")

    async def test_a_priced_and_an_unpriced_model_show_the_figure_and_the_gap(self, ledger):
        await repo.log_query(
            mode="simple", provider="openai", model="gpt-4o",
            input_tokens=100, output_tokens=50, cost_usd=Decimal("0.005"),
        )
        await repo.log_query(mode="simple", provider="openai", model=UNPRICED_MODEL, input_tokens=5, output_tokens=5)
        report = await get_cost_report("today")

        assert report.spend_usd == Decimal("0.005")
        assert report.unpriced == {"openai": 1}
        text = format_cost_report(report)
        assert "Spend         : $0.0050 + cost unknown" in text
        assert "Cost unknown: 1 query ran on models no price table covers." in text

    async def test_each_period_counts_only_its_own_rows(self, ledger, monkeypatch):
        # Wednesday 18 November 2026: the day, the week (Monday the 16th)
        # and the month (the 1st) all start on different dates.
        now = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
        real_start = period_start
        monkeypatch.setattr(cost_tracker, "period_start", lambda period: real_start(period, now))
        stamps = [
            now - timedelta(hours=1),   # today
            now - timedelta(days=1),    # this week, not today
            now - timedelta(days=5),    # this month, not this week
            now - timedelta(days=40),   # last month
        ]
        async with repo.get_session() as session:
            for stamp in stamps:
                session.add(QueryLog(
                    mode="simple", provider="ollama", model="nemotron-mini",
                    input_tokens=1, output_tokens=1, created_at=stamp,
                ))
            await session.commit()

        counts = {period: (await get_cost_report(period)).total_queries for period in PERIODS}
        assert counts == {"today": 1, "week": 2, "month": 3}

    async def test_unknown_period_is_refused(self, ledger):
        with pytest.raises(ValueError):
            await get_cost_report("last_month")


class TestFormatCostReport:
    def test_header_names_the_window(self):
        report = CostReport(period="week", since=datetime(2026, 11, 16, tzinfo=UTC))
        assert format_cost_report(report).splitlines()[0] == "Cost Report  (week, since 2026-11-16 00:00 UTC)"

    def test_empty_report_says_so_instead_of_printing_zeros(self):
        text = format_cost_report(CostReport())
        assert "Cost Report" in text and "today" in text
        assert "No queries recorded in this period." in text
        assert "Total queries" not in text and "$" not in text

    def test_lists_queries_tokens_and_spend(self):
        report = CostReport(
            total_queries=5, local_queries=3, cloud_queries=2,
            cloud_cost_usd=Decimal("0.0123"), input_tokens=12345, output_tokens=678,
        )
        text = format_cost_report(report)
        assert "Total queries : 5" in text
        assert "Cloud       : 2  ($0.0123)" in text
        assert "Local       : 3  ($0.0000)" in text
        assert "Tokens        : 12,345 in / 678 out" in text
        assert "Spend         : $0.0123" in text
        assert "cost unknown" not in text.lower()

    def test_format_with_savings_shows_tip(self):
        report = CostReport(
            total_queries=5,
            local_queries=3,
            cloud_queries=2,
            savings_usd=Decimal("0.009"),
        )
        text = format_cost_report(report)
        assert "Tip:" in text
        assert "local inference saved" in text

    def test_format_with_top_providers(self):
        report = CostReport(
            total_queries=10,
            top_providers=[
                ("groq", 6, Decimal("0.018")),
                ("openai", 4, Decimal("0.012")),
            ],
        )
        text = format_cost_report(report)
        assert "Top providers" in text
        assert "groq" in text
        assert "openai" in text

    def test_format_no_savings_no_tip(self):
        report = CostReport(total_queries=2, cloud_queries=2, savings_usd=Decimal(0))
        text = format_cost_report(report)
        assert "Tip:" not in text


class TestCostsCommand:
    """`nvh costs` end to end: the Typer command, the module-level _run, the ledger."""

    @pytest.fixture()
    def run_cli(self, monkeypatch):
        # The command's coroutine runs on its own loop, as it does from a
        # shell; the database is closed on that loop so no engine outlives it.
        def _run_then_close(coro):
            async def _go():
                try:
                    return await coro
                finally:
                    await repo.close_db()

            return asyncio.run(_go())

        monkeypatch.setattr(cli_main, "_run", _run_then_close)
        return lambda *args: CliRunner().invoke(cli_main.app, ["costs", *args])

    @staticmethod
    def _seed() -> None:
        async def _go():
            await repo.close_db()
            await repo.init_db()
            try:
                await _seed_mixed()
            finally:
                await repo.close_db()

        asyncio.run(_go())

    def test_prints_real_figures(self, run_cli):
        self._seed()
        result = run_cli()
        assert result.exit_code == 0, result.output
        assert "Cost Report  (today, since " in result.output
        assert "Total queries : 3" in result.output
        assert "Tokens        : 2,100 in / 1,050 out" in result.output
        assert "Spend         : $0.0050" in result.output
        assert "ollama" in result.output and "openai" in result.output

    @pytest.mark.parametrize("period", ["today", "week", "month", "MONTH"])
    def test_every_period_runs(self, run_cli, period):
        self._seed()
        result = run_cli(period)
        assert result.exit_code == 0, result.output
        assert f"Cost Report  ({period.lower()}, since " in result.output
        assert "Total queries : 3" in result.output

    def test_empty_ledger_says_so(self, run_cli):
        result = run_cli("week")
        assert result.exit_code == 0, result.output
        assert "No queries recorded in this period." in result.output

    def test_unknown_period_exits_1(self, run_cli):
        result = run_cli("yesterday")
        assert result.exit_code == 1
        assert "Unknown period: yesterday" in result.output
        assert "today, week, month" in result.output

    def test_unreadable_ledger_exits_1_instead_of_printing_zeros(self, run_cli, monkeypatch):
        async def _boom(_period):
            raise RuntimeError("database is locked")

        monkeypatch.setattr(cost_tracker, "get_cost_report", _boom)
        result = run_cli()
        assert result.exit_code == 1
        assert "Could not read the usage ledger: database is locked" in result.output
        assert "Total queries" not in result.output
