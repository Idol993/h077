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


RISK_LEVEL_LABELS = {
    RiskLevel.LOW: "低风险",
    RiskLevel.MEDIUM: "中风险",
    RiskLevel.HIGH: "高风险",
    RiskLevel.BLOCK: "拦截",
}


class HitItem(BaseModel):
    word: str = Field(..., description="命中的原文片段（含变体）")
    canonical_word: str = Field(
        ..., description="命中的规范词（词表中的标准词）"
    )
    category: Category = Field(..., description="敏感分类")
    position: int = Field(..., ge=0, description="命中位置（原文中的字符索引）")
    length: int = Field(..., ge=1, description="命中片段在原文中的长度")
    source: Optional[str] = Field(
        None, description="匹配来源: trie / ac / semantic"
    )
    match_type: Optional[str] = Field(
        None,
        description="匹配类型: exact(精确) / homophonic(谐音) / split(拆字) / semantic(语义) / initials(首字母)",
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


class BatchImportItem(BaseModel):
    word: str = Field(..., min_length=1, max_length=100, description="敏感词")
    category: Category
    level: RiskLevel = RiskLevel.MEDIUM
    layer: str = Field("trie", pattern="^(trie|ac|semantic|all)$")
    enabled: bool = True
    sample_sentences: Optional[List[str]] = Field(
        None, description="样例句（用于语义层预编码）", max_length=20
    )


class BatchImportError(BaseModel):
    index: int
    word: str
    error: str


class BatchImportRequest(BaseModel):
    items: List[BatchImportItem] = Field(
        ..., min_length=1, max_length=1000, description="批量导入的词表项"
    )
    skip_duplicates: bool = Field(
        False, description="遇到重复词是否跳过（否则整批失败）"
    )


class BatchImportResponse(BaseModel):
    success_count: int
    failed_count: int
    errors: List[BatchImportError]
    version: int


class BatchToggleRequest(BaseModel):
    ids: List[int] = Field(..., min_length=1, max_length=1000)
    enabled: bool


class BatchToggleResponse(BaseModel):
    updated_count: int
    not_found_ids: List[int]
    version: int


class BlacklistExportItem(BaseModel):
    word: str
    category: Category
    level: RiskLevel
    layer: str
    enabled: bool


class TopHitWord(BaseModel):
    word: str
    canonical_word: str
    category: Category
    label: str
    hit_count: int
    block_count: int


class RiskDistribution(BaseModel):
    level: RiskLevel
    label: str
    count: int
    ratio: float


class ProcessingStats(BaseModel):
    avg_processing_ms: float
    p50_processing_ms: float
    p95_processing_ms: float
    p99_processing_ms: float
    total_samples: int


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
    avg_processing_ms: Optional[float] = Field(None)
    p95_processing_ms: Optional[float] = Field(None)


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
    top_hit_words: List[TopHitWord] = Field(
        default_factory=list, description="TOP命中词（默认前20）"
    )
    risk_distribution: List[RiskDistribution] = Field(
        default_factory=list, description="各风险等级占比"
    )
    processing_stats: Optional[ProcessingStats] = Field(
        None, description="处理耗时统计"
    )


class ModerationLog(BaseModel):
    id: Optional[int]
    request_id: Optional[str]
    user_id: Optional[str]
    content_preview: str
    passed: bool
    risk_level: RiskLevel
    hit_categories: List[Category]
    hit_words: Optional[List[str]] = None
    processing_ms: Optional[float] = None
    created_at: Optional[datetime]
