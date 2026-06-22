from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from models.schemas import (
    Category,
    CATEGORY_LABELS,
    CategoryStat,
    StatsResponse,
    StatsTimeseriesPoint,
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

    cat_by_hour: dict[str, dict[str, int]] = {}
    for r in cat_hourly_rows:
        hour_key = r["hour"]
        cat = r["category"]
        cat_by_hour.setdefault(hour_key, {})[cat] = r["hit_count"]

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
            timeseries.append(
                StatsTimeseriesPoint(
                    timestamp=_format_ts(point),
                    total=total,
                    passed=passed,
                    blocked=blocked,
                    pass_rate=rate,
                    by_category=by_cat_labeled,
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

        for point in time_points:
            day_key = point.strftime("%Y-%m-%d")
            d = day_buckets[day_key]
            total = d["total"]
            passed = d["passed"]
            blocked = d["blocked"]
            rate = round(passed / total, 6) if total > 0 else 1.0
            timeseries.append(
                StatsTimeseriesPoint(
                    timestamp=_format_ts(point),
                    total=total,
                    passed=passed,
                    blocked=blocked,
                    pass_rate=rate,
                    by_category=d["by_category"],
                )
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
    )
