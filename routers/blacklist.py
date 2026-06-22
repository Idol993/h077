from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from models.schemas import (
    BlacklistCreateRequest,
    BlacklistItem,
    BlacklistListResponse,
    BlacklistUpdateRequest,
    Category,
)
from services.blacklist_service import BlacklistService

router = APIRouter(prefix="/api/v1/blacklist", tags=["blacklist"])


def _get_service(request: Request) -> BlacklistService:
    return request.app.state.blacklist_service


@router.get(
    "",
    response_model=BlacklistListResponse,
    summary="查询词表（支持分页/过滤）",
)
async def list_blacklist(
    request: Request,
    category: Optional[Category] = Query(None, description="按分类过滤"),
    layer: Optional[str] = Query(
        None, description="按生效层过滤：trie/ac/semantic/all"
    ),
    enabled: Optional[bool] = Query(None, description="按启用状态过滤"),
    keyword: Optional[str] = Query(None, description="按关键词模糊搜索"),
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    service: BlacklistService = Depends(_get_service),
) -> BlacklistListResponse:
    total, items = service.list_items(
        category=category,
        layer=layer,
        enabled=enabled,
        keyword=keyword,
        offset=offset,
        limit=limit,
    )
    return BlacklistListResponse(
        total=total, items=items, version=service.version
    )


@router.get(
    "/{item_id}",
    response_model=BlacklistItem,
    summary="获取单个词表项",
)
async def get_blacklist_item(
    item_id: int,
    service: BlacklistService = Depends(_get_service),
) -> BlacklistItem:
    item = service.get_item(item_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="item not found"
        )
    return item


@router.post(
    "",
    response_model=BlacklistItem,
    status_code=status.HTTP_201_CREATED,
    summary="新增敏感词",
)
async def create_blacklist_item(
    payload: BlacklistCreateRequest,
    service: BlacklistService = Depends(_get_service),
) -> BlacklistItem:
    item = service.add_item(
        word=payload.word,
        category=payload.category,
        level=payload.level,
        layer=payload.layer,
        enabled=payload.enabled,
    )
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="word already exists"
        )
    return item


@router.patch(
    "/{item_id}",
    response_model=BlacklistItem,
    summary="更新词表项（分类/等级/层级/启用状态）",
)
async def update_blacklist_item(
    item_id: int,
    payload: BlacklistUpdateRequest,
    service: BlacklistService = Depends(_get_service),
) -> BlacklistItem:
    existing = service.get_item(item_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="item not found"
        )
    updated = service.update_item(
        item_id=item_id,
        category=payload.category,
        level=payload.level,
        layer=payload.layer,
        enabled=payload.enabled,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="item not found"
        )
    return updated


@router.delete(
    "/{item_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="删除词表项",
)
async def delete_blacklist_item(
    item_id: int,
    service: BlacklistService = Depends(_get_service),
) -> None:
    deleted = service.delete_item(item_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="item not found"
        )
    return None
