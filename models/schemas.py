from __future__ import annotations

from enum import Enum
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    POLITICS = "politics"
    PORNOGRAPHY = "pornography"
    VIOLENCE = "violence"
    ADVERTISING = "advertising"
    INSULT = "insult"


CATEGORY_LABELS = {
    Category.POLITICS: "政治敏感",
    Category.PORNOGRAPHY: "色情低俗",
    Category.VIOLENCE: "暴力恐怖",
    Category.ADVERTISING: "广告引流",
    Category.INSULT: "辱骂攻击",
}


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    BLOCK = "block"


class HitItem(BaseModel):
    word: str = Field(..., description="命中的敏感词或变体")
    category: Category = Field(..., description="敏感分类")
    position: int = Field(..., ge=0, description="命中位置（字符索引）")
    source: Optional[str] = Field(
        None, description="匹配来源: trie / ac / semantic"
    )
    similarity: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="语义相似度（仅semantic层有值）"
    )


class ModerateRequest(BaseModel):
    content: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="待审核的文本内容",
    )
    user_id: Optional[str] = Field(None, description="用户标识（用于统计）")
    request_id: Optional[str] = Field(None, description="请求追踪ID")


class ModerateResponse(BaseModel):
    passed: bool = Field(..., description="是否通过审核")
    risk_level: RiskLevel = Field(..., description="风险等级")
    hits: List[HitItem] = Field(
        default_factory=list, description="命中的敏感词列表"
    )
    processing_ms: float = Field(
        ..., ge=0, description="处理耗时（毫秒）"
    )
    request_id: Optional[str] = Field(None, description="请求追踪ID")


class BlacklistItem(BaseModel):
    id: Optional[int] = Field(None, description="词表ID")
    word: str = Field(..., min_length=1, max_length=100, description="敏感词")
    category: Category = Field(..., description="敏感分类")
    level: RiskLevel = Field(RiskLevel.MEDIUM, description="风险等级")
    layer: str = Field(
        "trie",
        description="生效层级: trie / ac / semantic / all",
        pattern="^(trie|ac|semantic|all)$",
    )
    enabled: bool = Field(True, description="是否启用")
    created_at: Optional[datetime] = Field(None, description="创建时间")
    updated_at: Optional[datetime] = Field(None, description="更新时间")


class BlacklistCreateRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=100)
    category: Category
    level: RiskLevel = RiskLevel.MEDIUM
    layer: str = Field("trie", pattern="^(trie|ac|semantic|all)$")
    enabled: bool = True


class BlacklistUpdateRequest(BaseModel):
    category: Optional[Category] = None
    level: Optional[RiskLevel] = None
    layer: Optional[str] = Field(None, pattern="^(trie|ac|semantic|all)$")
    enabled: Optional[bool] = None


class BlacklistListResponse(BaseModel):
    total: int
    items: List[BlacklistItem]
    version: int = Field(..., description="当前词表版本号")


class CategoryStat(BaseModel):
    category: Category
    label: str
    hit_count: int
    block_count: int


class StatsTimeseriesPoint(BaseModel):
    timestamp: str = Field(..., description="时间点 ISO格式")
    total: int = Field(0, description="总请求数")
    passed: int = Field(0, description="通过数")
    blocked: int = Field(0, description="拦截数")
    pass_rate: float = Field(0.0, description="通过率 0~1")
    by_category: dict = Field(
        default_factory=dict,
        description="各分类命中量 {category: count}",
    )


class StatsResponse(BaseModel):
    from_: str = Field(..., alias="from")
    to: str
    total_requests: int
    total_passed: int
    total_blocked: int
    overall_pass_rate: float
    category_stats: List[CategoryStat]
    timeseries: List[StatsTimeseriesPoint]
    granularity: str = Field(
        ..., description="时间粒度: hour / day"
    )


class ModerationLog(BaseModel):
    id: Optional[int]
    request_id: Optional[str]
    user_id: Optional[str]
    content_preview: str
    passed: bool
    risk_level: RiskLevel
    hit_categories: List[Category]
    created_at: Optional[datetime]
