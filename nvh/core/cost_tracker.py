"""Usage and cost report for ``nvh costs``, read from the query ledger.

The ledger is the ``query_logs`` table every surface writes one row per call
to (``Engine._log_query``: CLI, WebUI, proxy and scheduled runs) — the same
rows ``nvh budget status`` and ``nvh savings`` read through
:mod:`nvh.storage.repository`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal

#: The periods ``nvh costs`` takes.
PERIODS = ("today", "week", "month")

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class CostReport:
    """Aggregated cost report for a given period."""

    period: str = "today"
    total_queries: int = 0
    cloud_queries: int = 0
    local_queries: int = 0
    cloud_cost_usd: Decimal = Decimal(0)
    local_cost_usd: Decimal = Decimal(0)
    savings_usd: Decimal = Decimal(0)
    top_providers: list[tuple[str, int, Decimal]] = field(default_factory=list)
    # Where the period begins (UTC); None on a report built by hand.
    since: datetime | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    # provider -> queries whose model no price source covers. The ledger
    # stores those at $0, which is a placeholder, not a price.
    unpriced: dict[str, int] = field(default_factory=dict)

    @property
    def spend_usd(self) -> Decimal:
        return self.cloud_cost_usd + self.local_cost_usd

    @property
    def cost_known(self) -> bool:
        """False when part of the spend is a placeholder $0 (see ``unpriced``)."""
        return not self.unpriced


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def period_start(period: str, now: datetime | None = None) -> datetime:
    """Where *period* begins, in UTC.

    ``today`` and ``month`` are the cuts ``repository.get_spend`` uses for
    "daily" and "monthly", so ``nvh costs today`` and ``nvh budget status``
    count the same rows; ``week`` starts on Monday 00:00 UTC.
    """
    now = (now or datetime.now(UTC)).astimezone(UTC)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "today":
        return midnight
    if period == "week":
        return midnight - timedelta(days=midnight.weekday())
    if period == "month":
        return midnight.replace(day=1)
    raise ValueError(f"unknown period {period!r} (use {', '.join(PERIODS)})")


def _is_local(provider: str) -> bool:
    """Whether the catalog says *provider* runs on this machine (Ollama, Triton).

    Never "the row cost $0": a cloud model nothing prices is logged at $0 too.
    """
    from nvh.providers.specs import PROVIDER_FACTS

    spec = PROVIDER_FACTS.get(provider)
    return spec is not None and spec.is_local


async def get_cost_report(period: str = "today") -> CostReport:
    """Build a :class:`CostReport` for *period* from the query ledger.

    Every row counts as a query, whatever its status, and spend is the sum of
    ``cost_usd`` — the rules ``repository.get_query_count`` and
    ``repository.get_spend`` apply. A row whose model no price source covers
    lands in ``unpriced`` so the report can say "cost unknown" beside its $0.
    Savings is what the local queries' tokens would have cost at the GPT-4o
    baseline ``nvh savings`` uses.
    """
    # Late imports keep the module light when only the dataclass is needed.
    from sqlalchemy import func, select

    from nvh.storage import repository as repo
    from nvh.storage.models import QueryLog

    since = period_start(period)
    await repo.init_db()
    async with repo.get_session() as session:
        rows = (
            await session.execute(
                select(
                    QueryLog.provider,
                    QueryLog.model,
                    func.count(QueryLog.id),
                    func.coalesce(func.sum(QueryLog.input_tokens), 0),
                    func.coalesce(func.sum(QueryLog.output_tokens), 0),
                    func.coalesce(func.sum(QueryLog.cost_usd), 0),
                )
                .where(QueryLog.created_at >= since)
                .group_by(QueryLog.provider, QueryLog.model)
            )
        ).all()

    report = CostReport(period=period, since=since)
    if not rows:
        return report

    # The catalog is only needed to tell a priced $0 from a placeholder, so
    # an empty ledger never pays for loading it.
    from nvh.core.agent_loop import model_cost_known
    from nvh.providers.registry import get_registry

    registry = get_registry()
    if not registry.list_models():
        registry.load_capabilities()

    by_provider: dict[str, list] = {}
    for provider, model, count, tokens_in, tokens_out, cost in rows:
        provider = str(provider or "")
        count, tokens_in, tokens_out = int(count), int(tokens_in), int(tokens_out)
        cost = Decimal(str(cost))

        report.total_queries += count
        report.input_tokens += tokens_in
        report.output_tokens += tokens_out
        if _is_local(provider):
            report.local_queries += count
            report.local_cost_usd += cost
            report.savings_usd += (
                tokens_in * repo._GPT4O_INPUT_COST_PER_TOKEN
                + tokens_out * repo._GPT4O_OUTPUT_COST_PER_TOKEN
            )
        else:
            report.cloud_queries += count
            report.cloud_cost_usd += cost
        if not model_cost_known(registry, model, provider=provider, cost_usd=cost):
            report.unpriced[provider] = report.unpriced.get(provider, 0) + count

        bucket = by_provider.setdefault(provider, [0, Decimal(0)])
        bucket[0] += count
        bucket[1] += cost

    report.top_providers = [
        (name, bucket[0], bucket[1])
        for name, bucket in sorted(by_provider.items(), key=lambda kv: (-kv[1][0], kv[0]))
    ]
    return report


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _money(amount: Decimal, unknown: bool = False) -> str:
    """A dollar figure, or "cost unknown" where the ledger only holds a placeholder $0."""
    if not unknown:
        return f"${amount:.4f}"
    return f"${amount:.4f} + cost unknown" if amount else "cost unknown"


def format_cost_report(report: CostReport) -> str:
    """Return a human-readable cost summary."""
    window = report.period
    if report.since is not None:
        window += f", since {report.since:%Y-%m-%d %H:%M} UTC"
    lines = [f"Cost Report  ({window})", "=" * 40]
    if report.total_queries == 0:
        lines.append("No queries recorded in this period.")
        return "\n".join(lines)

    cloud_unknown = any(not _is_local(name) for name in report.unpriced)
    local_unknown = any(_is_local(name) for name in report.unpriced)
    lines += [
        f"Total queries : {report.total_queries}",
        f"  Cloud       : {report.cloud_queries}  ({_money(report.cloud_cost_usd, cloud_unknown)})",
        f"  Local       : {report.local_queries}  ({_money(report.local_cost_usd, local_unknown)})",
        f"Tokens        : {report.input_tokens:,} in / {report.output_tokens:,} out",
        f"Spend         : {_money(report.spend_usd, not report.cost_known)}",
        f"Savings       : ${report.savings_usd:.4f}",
    ]
    if report.top_providers:
        lines.append("")
        lines.append("Top providers:")
        for name, count, cost in report.top_providers:
            lines.append(f"  {name:20s}  {count:>5d} queries  {_money(cost, name in report.unpriced)}")
    if not report.cost_known:
        lines.append("")
        count = sum(report.unpriced.values())
        noun = "query" if count == 1 else "queries"
        lines.append(f"Cost unknown: {count} {noun} ran on models no price table covers.")
        lines.append("The $0 logged for them is a placeholder, not a price.")
    if report.savings_usd > 0:
        lines.append("")
        lines.append(
            "Tip: local inference saved you "
            f"${report.savings_usd:.2f} this period (at GPT-4o prices)."
        )
    return "\n".join(lines)
