from __future__ import annotations

import asyncio
import time
import uuid
from typing import List, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse

from models.schemas import (
    Category,
    HitItem,
    ModerateRequest,
    ModerateResponse,
    RiskLevel,
)
from services.blacklist_service import BlacklistService

router = APIRouter(prefix="/api/v1", tags=["moderation"])

SEMANTIC_TIMEOUT_MS = 30.0
SEMANTIC_THRESHOLD_LOW = 0.82
SEMANTIC_THRESHOLD_HIGH = 0.90


def _get_service(request: Request) -> BlacklistService:
    svc: BlacklistService = request.app.state.blacklist_service
    return svc


def _merge_hits(*hit_lists: List[HitItem]) -> List[HitItem]:
    merged: List[HitItem] = []
    for lst in hit_lists:
        merged.extend(lst)

    if len(merged) <= 1:
        return merged

    merged.sort(key=lambda h: (h.position, -h.length, _match_priority(h)))

    result: List[HitItem] = []
    covered_end = -1
    for hit in merged:
        end = hit.position + hit.length
        if hit.position >= covered_end:
            result.append(hit)
            covered_end = max(covered_end, end)
        else:
            dup = False
            for existing in result:
                same_cat = existing.category == hit.category
                same_word = existing.canonical_word == hit.canonical_word
                if same_cat and same_word:
                    dup = True
                    break
            if not dup:
                result.append(hit)
                covered_end = max(covered_end, end)
    return result


def _match_priority(hit: HitItem) -> int:
    source_pri = {
        "trie": 0,
        "ac": 1,
        "semantic": 2,
        None: 99,
    }.get(hit.source, 99)

    type_pri = {
        "exact": 0,
        "split": 1,
        "homophonic": 2,
        "initials": 3,
        "semantic": 4,
        None: 99,
    }.get(hit.match_type, 99)

    return source_pri * 100 + type_pri


def _compute_risk(hits: List[HitItem]) -> RiskLevel:
    if not hits:
        return RiskLevel.LOW

    has_block = False
    has_high = False
    has_medium = False

    high_risk_cats = {Category.POLITICS, Category.PORNOGRAPHY, Category.VIOLENCE}
    insult_cats = {Category.INSULT}
    ad_cats = {Category.ADVERTISING}

    for h in hits:
        sim = getattr(h, "similarity", None)
        semantic = h.source == "semantic"

        if semantic and sim is not None:
            if sim >= SEMANTIC_THRESHOLD_HIGH:
                if h.category in high_risk_cats:
                    has_block = True
                elif h.category in insult_cats:
                    has_high = True
                else:
                    has_medium = True
            elif sim >= SEMANTIC_THRESHOLD_LOW:
                has_medium = True
            continue

        if h.category in high_risk_cats:
            has_block = True
            break
        elif h.category in insult_cats:
            has_high = True
        elif h.category in ad_cats:
            has_medium = True

    if has_block:
        return RiskLevel.BLOCK
    if has_high:
        return RiskLevel.HIGH
    if has_medium:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _should_pass(risk_level: RiskLevel, hits: List[HitItem]) -> bool:
    if not hits:
        return True
    if risk_level in (RiskLevel.BLOCK, RiskLevel.HIGH):
        return False
    if risk_level == RiskLevel.MEDIUM:
        has_strong = any(
            h.source in ("trie", "ac")
            and h.category
            in (Category.POLITICS, Category.PORNOGRAPHY, Category.VIOLENCE)
            for h in hits
        )
        return not has_strong
    return True


@router.post(
    "/moderate",
    response_model=ModerateResponse,
    summary="内容审核接口",
    description="执行三层过滤管道：Trie前缀匹配 → AC自动机+拼音 → 语义向量检索",
)
async def moderate(
    payload: ModerateRequest,
    request: Request,
    service: BlacklistService = Depends(_get_service),
) -> ModerateResponse:
    start_ts = time.perf_counter()
    content = payload.content
    request_id = payload.request_id or str(uuid.uuid4())

    if not content.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="content cannot be empty",
        )

    trie_hits: List[HitItem] = []
    ac_hits: List[HitItem] = []
    semantic_hits: List[HitItem] = []

    loop = asyncio.get_running_loop()

    try:
        trie_hits = await loop.run_in_executor(None, service.trie.match, content)
    except Exception as e:
        _log_error("trie", e)

    if not trie_hits or _has_weak_only(trie_hits):
        try:
            ac_hits = await loop.run_in_executor(None, service.ac.match, content)
        except Exception as e:
            _log_error("ac", e)

    need_semantic = True
    for h in trie_hits + ac_hits:
        if h.category in (
            Category.POLITICS,
            Category.PORNOGRAPHY,
            Category.VIOLENCE,
        ) and h.source in ("trie", "ac"):
            need_semantic = False
            break

    if need_semantic:
        elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
        remaining = max(0.0, SEMANTIC_TIMEOUT_MS - elapsed_ms) / 1000.0
        if remaining > 0.005:
            try:
                semantic_task = loop.run_in_executor(
                    None, service.semantic.match, content
                )
                semantic_hits = await asyncio.wait_for(
                    semantic_task, timeout=remaining
                )
            except asyncio.TimeoutError:
                pass
            except Exception as e:
                _log_error("semantic", e)

    all_hits = _merge_hits(trie_hits, ac_hits, semantic_hits)
    risk_level = _compute_risk(all_hits)
    passed = _should_pass(risk_level, all_hits)
    processing_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)

    hit_categories: List[Category] = list({h.category for h in all_hits})
    hit_words: List[Tuple[str, str, str]] = [
        (h.word, h.canonical_word, h.category.value) for h in all_hits
    ]

    try:
        await loop.run_in_executor(
            None,
            lambda: service.log_moderation(
                content=content,
                passed=passed,
                risk_level=risk_level,
                hit_categories=hit_categories,
                hit_words=hit_words,
                processing_ms=processing_ms,
                request_id=request_id,
                user_id=payload.user_id,
            ),
        )
    except Exception:
        pass

    return ModerateResponse(
        passed=passed,
        risk_level=risk_level,
        hits=all_hits,
        processing_ms=processing_ms,
        request_id=request_id,
    )


def _has_weak_only(hits: List[HitItem]) -> bool:
    strong_cats = {Category.POLITICS, Category.PORNOGRAPHY, Category.VIOLENCE}
    for h in hits:
        if h.category in strong_cats:
            return False
    return True


def _log_error(stage: str, exc: Exception) -> None:
    import logging

    logger = logging.getLogger("moderate")
    logger.error("[%s] filter error: %s", stage, exc)
