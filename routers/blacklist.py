from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
import io
import csv

from models.schemas import (
    BatchImportError,
    BatchImportRequest,
    BatchImportResponse,
    BatchToggleRequest,
    BatchToggleResponse,
    BlacklistCreateRequest,
    BlacklistExportItem,
    BlacklistItem,
    BlacklistListResponse,
    BlacklistUpdateRequest,
    Category,
    CATEGORY_LABELS,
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


@router.post(
    "/batch",
    response_model=BatchImportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="批量导入敏感词",
    description="一次导入多条词，返回成功/失败明细。重复词、非法分类、空词会返回具体错误项。",
)
async def batch_import(
    payload: BatchImportRequest,
    service: BlacklistService = Depends(_get_service),
) -> BatchImportResponse:
    success_count, failed_count, errors = service.batch_import(
        items=[
            (
                item.word,
                item.category,
                item.level,
                item.layer,
                item.enabled,
                item.sample_sentences,
            )
            for item in payload.items
        ],
        skip_duplicates=payload.skip_duplicates,
    )
    return BatchImportResponse(
        success_count=success_count,
        failed_count=failed_count,
        errors=[
            BatchImportError(index=e[0], word=e[1], error=e[2]) for e in errors
        ],
        version=service.version,
    )


@router.get(
    "/export",
    summary="按分类导出词表（CSV格式）",
    description="导出指定分类的词表，返回CSV文件下载。",
)
async def export_blacklist(
    category: Optional[Category] = Query(None, description="按分类过滤，不填则导出全部"),
    service: BlacklistService = Depends(_get_service),
) -> StreamingResponse:
    items: List[BlacklistExportItem] = service.export_items(category=category)

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["word", "category", "category_label", "level", "layer", "enabled"])
    for item in items:
        writer.writerow([
            item.word,
            item.category.value,
            CATEGORY_LABELS.get(item.category, item.category.value),
            item.level.value,
            item.layer,
            "true" if item.enabled else "false",
        ])

    buffer.seek(0)
    filename = f"blacklist_export_{category.value if category else 'all'}.csv"
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@router.patch(
    "/batch-toggle",
    response_model=BatchToggleResponse,
    summary="批量启停词表项",
    description="按ID列表批量启用或禁用词表项。",
)
async def batch_toggle(
    payload: BatchToggleRequest,
    service: BlacklistService = Depends(_get_service),
) -> BatchToggleResponse:
    updated_count, not_found_ids = service.batch_toggle(
        ids=payload.ids,
        enabled=payload.enabled,
    )
    return BatchToggleResponse(
        updated_count=updated_count,
        not_found_ids=not_found_ids,
        version=service.version,
    )
