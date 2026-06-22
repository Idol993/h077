from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from models.schemas import (
    Category,
    CATEGORY_LABELS,
    CategoryStat,
    ProcessingStats,
    RiskDistribution,
    RiskLevel,
    RISK_LEVEL_LABELS,
    StatsResponse,
    StatsTimeseriesPoint,
    TopHitWord,
)
from services.blacklist_service import BlacklistService

router = APIRouter(prefix="/api/v1/stats", tags=["stats"])


def _get_service(request: Request) -> BlacklistService:
    return request.app.state.blacklist_service


def _parse_iso(dt_str: Optional[str]) -> datetime:
    if not dt_str:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
    except ValueError:
        try:
            return datetime.strptime(dt_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"invalid datetime format: {dt_str}",
            ) from e


def _floor_to_hour(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.replace(minute=0, second=0, microsecond=0)


def _floor_to_day(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def _iter_time_points(
    from_dt: datetime, to_dt: datetime, granularity: str
) -> list[datetime]:
    points: list[datetime] = []
    step = timedelta(hours=1) if granularity == "hour" else timedelta(days=1)
    floor_fn = _floor_to_hour if granularity == "hour" else _floor_to_day
    current = floor_fn(from_dt)
    end = floor_fn(to_dt)
    while current <= end:
        points.append(current)
        current += step
    if not points:
        points.append(floor_fn(from_dt))
    return points


def _format_ts(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


@router.get(
    "",
    response_model=StatsResponse,
    summary="查询审核统计与时间序列",
)
async def get_stats(
    request: Request,
    from_: Optional[str] = Query(None, alias="from", description="起始时间 ISO8601"),
    to: Optional[str] = Query(None, description="结束时间 ISO8601"),
    granularity: Optional[str] = Query(
        None, regex="^(hour|day)$", description="时间粒度，默认自动"
    ),
    top_n: int = Query(20, ge=1, le=100, description="TOP命中词数量"),
    service: BlacklistService = Depends(_get_service),
) -> StatsResponse:
    to_dt = _parse_iso(to) if to else datetime.now(timezone.utc)
    from_dt = _parse_iso(from_) if from_ else (to_dt - timedelta(days=7))

    if from_dt > to_dt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="from must be earlier than to",
        )

    span = to_dt - from_dt
    if granularity is None:
        granularity = "hour" if span <= timedelta(days=3) else "day"

    raw = service.get_hourly_stats(from_dt, to_dt)
    total_total, total_passed, total_blocked = service.aggregate_overall(
        from_dt, to_dt
    )

    overall_rate = (
        round(total_passed / total_total, 6) if total_total > 0 else 1.0
    )

    hourly_req_map = raw["hourly_requests"]
    cat_hourly_rows = raw["category_hourly"]
    cat_aggregate = raw["category_aggregate"]

    processing_hourly = service.get_hourly_processing(from_dt, to_dt)

    cat_by_hour: dict[str, dict[str, int]] = {}
    for r in cat_hourly_rows:
        hour_key = r["hour"]
        cat = r["category"]
        cat_by_hour.setdefault(hour_key, {})[cat] = r["hit_count"]

    proc_by_hour: dict[str, dict] = {}
    for r in processing_hourly:
        hour_key = r["hour"]
        proc_by_hour[hour_key] = {
            "avg_ms": r["avg_ms"],
            "p95_ms": r["p95_ms"],
        }

    category_stats: list[CategoryStat] = []
    for cat in Category:
        row = cat_aggregate.get(cat.value, {})
        category_stats.append(
            CategoryStat(
                category=cat,
                label=CATEGORY_LABELS.get(cat, cat.value),
                hit_count=int(row.get("hit_count", 0)),
                block_count=int(row.get("block_count", 0)),
            )
        )

    timeseries: list[StatsTimeseriesPoint] = []
    time_points = _iter_time_points(from_dt, to_dt, granularity)

    if granularity == "hour":
        for point in time_points:
            hour_key = point.strftime("%Y-%m-%dT%H:00:00")
            rec = hourly_req_map.get(hour_key, {})
            total = int(rec.get("total", 0))
            passed = int(rec.get("passed", 0))
            blocked = int(rec.get("blocked", 0))
            rate = round(passed / total, 6) if total > 0 else 1.0
            by_cat = cat_by_hour.get(hour_key, {})
            by_cat_labeled = {
                CATEGORY_LABELS.get(Category(c), c): v
                for c, v in by_cat.items()
                if c in set(cc.value for cc in Category)
            }
            proc = proc_by_hour.get(hour_key, {})
            timeseries.append(
                StatsTimeseriesPoint(
                    timestamp=_format_ts(point),
                    total=total,
                    passed=passed,
                    blocked=blocked,
                    pass_rate=rate,
                    by_category=by_cat_labeled,
                    avg_processing_ms=proc.get("avg_ms"),
                    p95_processing_ms=proc.get("p95_ms"),
                )
            )
    else:
        day_buckets: dict[str, dict] = {}
        for point in time_points:
            day_key = point.strftime("%Y-%m-%d")
            day_buckets[day_key] = {
                "total": 0,
                "passed": 0,
                "blocked": 0,
                "by_category": {},
                "proc_samples": [],
                "point": point,
            }

        for hour_key, rec in hourly_req_map.items():
            day_key = hour_key[:10]
            if day_key in day_buckets:
                day_buckets[day_key]["total"] += int(rec.get("total", 0))
                day_buckets[day_key]["passed"] += int(rec.get("passed", 0))
                day_buckets[day_key]["blocked"] += int(rec.get("blocked", 0))

        for hour_key, cats in cat_by_hour.items():
            day_key = hour_key[:10]
            if day_key in day_buckets:
                bucket = day_buckets[day_key]["by_category"]
                for c, v in cats.items():
                    if c in set(cc.value for cc in Category):
                        label = CATEGORY_LABELS.get(Category(c), c)
                        bucket[label] = bucket.get(label, 0) + v

        for hour_key, proc in proc_by_hour.items():
            day_key = hour_key[:10]
            if day_key in day_buckets:
                day_buckets[day_key]["proc_samples"].append(proc)

        for point in time_points:
            day_key = point.strftime("%Y-%m-%d")
            d = day_buckets[day_key]
            total = d["total"]
            passed = d["passed"]
            blocked = d["blocked"]
            rate = round(passed / total, 6) if total > 0 else 1.0

            avg_ms = None
            p95_ms = None
            samples = d["proc_samples"]
            if samples:
                avg_ms = round(sum(s["avg_ms"] for s in samples if s.get("avg_ms") is not None) / len(samples), 3)
                p95_values = [s["p95_ms"] for s in samples if s.get("p95_ms") is not None]
                if p95_values:
                    p95_ms = round(sum(p95_values) / len(p95_values), 3)

            timeseries.append(
                StatsTimeseriesPoint(
                    timestamp=_format_ts(point),
                    total=total,
                    passed=passed,
                    blocked=blocked,
                    pass_rate=rate,
                    by_category=d["by_category"],
                    avg_processing_ms=avg_ms,
                    p95_processing_ms=p95_ms,
                )
            )

    top_hit_words_raw = service.get_top_hit_words(from_dt, to_dt, limit=top_n)
    top_hit_words: list[TopHitWord] = []
    for r in top_hit_words_raw:
        cat = Category(r["category"])
        top_hit_words.append(
            TopHitWord(
                word=r["word"],
                canonical_word=r["canonical_word"],
                category=cat,
                label=CATEGORY_LABELS.get(cat, cat.value),
                hit_count=int(r["hit_count"]),
                block_count=int(r["block_count"]),
            )
        )

    risk_dist_raw = service.get_risk_distribution(from_dt, to_dt)
    risk_distribution: list[RiskDistribution] = []
    total_count = sum(int(r["count"]) for r in risk_dist_raw)
    for r in risk_dist_raw:
        level = RiskLevel(r["level"])
        count = int(r["count"])
        ratio = round(count / total_count, 6) if total_count > 0 else 0.0
        risk_distribution.append(
            RiskDistribution(
                level=level,
                label=RISK_LEVEL_LABELS.get(level, level.value),
                count=count,
                ratio=ratio,
            )
        )

    processing_stats_raw = service.get_processing_stats(from_dt, to_dt)
    processing_stats: Optional[ProcessingStats] = None
    if processing_stats_raw and processing_stats_raw.get("total_samples", 0) > 0:
        processing_stats = ProcessingStats(
            avg_processing_ms=round(processing_stats_raw["avg_ms"], 3),
            p50_processing_ms=round(processing_stats_raw["p50_ms"], 3),
            p95_processing_ms=round(processing_stats_raw["p95_ms"], 3),
            p99_processing_ms=round(processing_stats_raw["p99_ms"], 3),
            total_samples=int(processing_stats_raw["total_samples"]),
        )

    return StatsResponse(
        from_=_format_ts(from_dt),
        to=_format_ts(to_dt),
        total_requests=total_total,
        total_passed=total_passed,
        total_blocked=total_blocked,
        overall_pass_rate=overall_rate,
        category_stats=category_stats,
        timeseries=timeseries,
        granularity=granularity,
        top_hit_words=top_hit_words,
        risk_distribution=risk_distribution,
        processing_stats=processing_stats,
    )
