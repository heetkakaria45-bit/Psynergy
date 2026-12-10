"""Frozen Pydantic schemas for PSYNERGY AI APIs and seven specialised agents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


def utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Common Shared Objects & Agent Output Schemas
# ---------------------------------------------------------------------------


class RecommendationObject(BaseModel):
    """Structured supportive intervention recommendation."""

    model_config = ConfigDict(extra="allow")

    id: str
    title: str
    category: str
    description: str
    duration_minutes: int = Field(default=5, ge=1, le=240)
    instructions: list[str] = Field(default_factory=list)
    source_url: str | None = None


class SourceObject(BaseModel):
    """Grounded reference source returned from RAG or verified safety lists."""

    model_config = ConfigDict(extra="allow")

    title: str
    url: str
    excerpt: str


class EmotionalResult(BaseModel):
    """Output schema for Agent 1: Emotional Support Agent."""

    emotion: str = "neutral"
    sentiment: str = "neutral"
    intent: str = "general_support"
    support_direction: str = "empathetic_support"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class AssessmentResult(BaseModel):
    """Output schema for Agent 2: Assessment Agent."""

    questionnaire: str
    score: int = Field(default=0, ge=0)
    category: str = "minimal"
    interpretation: str
    safety_review_required: bool = False
    completed: bool = True


class BehaviouralResult(BaseModel):
    """Output schema for Agent 3: Behavioural Analysis Agent."""

    model_config = ConfigDict(extra="allow")

    average_mood: float | None = None
    mood_trend: Literal["improving", "stable", "declining", "insufficient_data"] = (
        "insufficient_data"
    )
    sleep_average: float | None = None
    patterns: list[str] = Field(default_factory=list)
    data_points: int = Field(default=0, ge=0)
    insights: list[str] = Field(default_factory=list)


class VoiceResult(BaseModel):
    """Output schema for Agent 4: Voice Interaction Agent."""

    transcript: str = ""
    language: str = "en"
    status: Literal["success", "invalid"] = "invalid"
    speech_enabled: bool = False


class RiskResult(BaseModel):
    """Output schema for Agent 5: Risk Detection Agent."""

    level: Literal["routine", "additional_support", "safety_review", "urgent"] = "routine"
    indicators: list[str] = Field(default_factory=list)
    safety_required: bool = False
    recommended_action: str = "continue_support"
    uncertain: bool = False


class InterventionResult(BaseModel):
    """Output schema for Agent 6: Intervention Agent."""

    recommendations: list[RecommendationObject] = Field(default_factory=list)
    sources: list[SourceObject] = Field(default_factory=list)
    reason: str = ""


class PersonalisationResult(BaseModel):
    """Output schema for Agent 7: Personalisation Agent."""

    response_style: str = "supportive"
    ranked_recommendations: list[RecommendationObject] = Field(default_factory=list)
    checkin_suggestion: dict[str, Any] | None = None
    personalised_insights: list[str] = Field(default_factory=list)
    reason: str = ""


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Response schema for GET /api/v1/health."""

    status: Literal["ok"] = "ok"
    app_name: str
    environment: str
    timestamp: datetime = Field(default_factory=utc_now)


# ---------------------------------------------------------------------------
# Authentication & User Schemas
# ---------------------------------------------------------------------------


class RegisterRequest(BaseModel):
    """Request schema for POST /api/v1/auth/register."""

    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    display_name: str = Field(..., min_length=1, max_length=100)
    language: str = Field(default="en", min_length=2, max_length=16)
    timezone: str = Field(default="UTC", min_length=1, max_length=64)


class LoginRequest(BaseModel):
    """Request schema for POST /api/v1/auth/login."""

    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserPublic(BaseModel):
    """Public-safe user projection (never exposes password hashes)."""

    id: str
    email: str
    display_name: str
    is_active: bool = True
    is_demo: bool = False
    created_at: datetime


class TokenResponse(BaseModel):
    """Auth token response."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in_minutes: int
    user: UserPublic


class UserProfileSchema(BaseModel):
    """User profile details."""

    id: str
    user_id: str
    language: str = "en"
    timezone: str = "UTC"
    profile_context: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime


ResponseStyle = Literal["supportive", "concise", "reflective", "structured"]
NotificationFrequency = Literal["daily", "every_two_days", "weekly", "disabled"]
ConsentType = Literal["voice_processing", "notifications", "ai_processing"]


class UserPreferencesSchema(BaseModel):
    """Persisted user preferences."""

    response_style: ResponseStyle = "supportive"
    preferred_intervention_categories: list[str] = Field(default_factory=list)
    preferred_duration_minutes: int = Field(default=10, ge=1, le=120)
    notifications_enabled: bool = False
    notification_frequency: NotificationFrequency = "disabled"
    preferred_checkin_time: str = Field(default="09:00", pattern=r"^\d{2}:\d{2}$")
    quiet_hours_enabled: bool = True
    quiet_hours_start: str = Field(default="22:00", pattern=r"^\d{2}:\d{2}$")
    quiet_hours_end: str = Field(default="08:00", pattern=r"^\d{2}:\d{2}$")
    voice_enabled: bool = False
    updated_at: datetime


class UserPreferencesUpdate(BaseModel):
    """Partial preference update payload."""

    response_style: ResponseStyle | None = None
    preferred_intervention_categories: list[str] | None = None
    preferred_duration_minutes: int | None = Field(default=None, ge=1, le=120)
    notifications_enabled: bool | None = None
    notification_frequency: NotificationFrequency | None = None
    preferred_checkin_time: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    quiet_hours_enabled: bool | None = None
    quiet_hours_start: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    quiet_hours_end: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    voice_enabled: bool | None = None
    language: str | None = Field(default=None, min_length=2, max_length=16)
    timezone: str | None = Field(default=None, min_length=1, max_length=64)


class ConsentUpdateRequest(BaseModel):
    """Request schema for POST /api/v1/users/consent."""

    consent_type: ConsentType
    granted: bool
    policy_version: str = Field(default="1.0", min_length=1, max_length=32)


class ConsentRecordSchema(BaseModel):
    """Persisted user consent record."""

    id: str
    user_id: str
    consent_type: str
    granted: bool
    policy_version: str
    timestamp: datetime


class UserMeResponse(BaseModel):
    """Response schema for GET /api/v1/users/me."""

    user: UserPublic
    profile: UserProfileSchema
    preferences: UserPreferencesSchema
    consents: list[ConsentRecordSchema] = Field(default_factory=list)


class AccountDeleteResponse(BaseModel):
    """Response schema for DELETE /api/v1/users/me."""

    deleted: bool
    message: str


# ---------------------------------------------------------------------------
# Conversations & Chat
# ---------------------------------------------------------------------------


class ConversationCreateRequest(BaseModel):
    """Request schema for POST /api/v1/conversations."""

    title: str | None = Field(default=None, max_length=120)


class ConversationSchema(BaseModel):
    """Conversation metadata."""

    id: str
    user_id: str
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """List wrapper for conversations."""

    items: list[ConversationSchema] = Field(default_factory=list)
    total: int = 0


class MessageSchema(BaseModel):
    """Conversation message item."""

    id: str
    conversation_id: str
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: datetime
    relevant_metadata: dict[str, Any] = Field(default_factory=dict)


class MessageListResponse(BaseModel):
    """List wrapper for conversation messages."""

    items: list[MessageSchema] = Field(default_factory=list)
    total: int = 0


class ChatMessageRequest(BaseModel):
    """Request schema for POST /api/v1/chat/message."""

    conversation_id: str | None = None
    message: str = Field(..., min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def validate_non_blank_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Message cannot be empty or whitespace only.")
        return stripped


class ChatVoiceRequest(BaseModel):
    """Request schema for POST /api/v1/chat/voice."""

    conversation_id: str | None = None
    transcript: str = Field(..., min_length=1, max_length=4000)
    language: str = Field(default="en", min_length=2, max_length=16)
    consent: bool = False


class ChatResponse(BaseModel):
    """Shared chat response for POST /chat/message and POST /chat/voice."""

    request_id: str
    conversation_id: str
    response: str
    recommendations: list[RecommendationObject] = Field(default_factory=list)
    sources: list[SourceObject] = Field(default_factory=list)
    safety_required: bool = False
    degraded_mode: bool = False
    agents_executed: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Mood & Journal
# ---------------------------------------------------------------------------


class MoodCreateRequest(BaseModel):
    """Request schema for POST /api/v1/mood."""

    mood_score: int = Field(..., ge=1, le=10)
    emotion: str = Field(..., min_length=1, max_length=64)
    notes: str = Field(default="", max_length=2000)


class MoodEntrySchema(BaseModel):
    """Persisted mood entry."""

    id: str
    mood_score: int = Field(..., ge=1, le=10)
    emotion: str
    notes: str = ""
    timestamp: datetime


class MoodHistoryResponse(BaseModel):
    """List wrapper for mood history."""

    items: list[MoodEntrySchema] = Field(default_factory=list)
    total: int = 0


class MoodCreateResponse(BaseModel):
    """Response schema for POST /api/v1/mood."""

    entry: MoodEntrySchema
    behavioural_result: BehaviouralResult | None = None
    safety_required: bool = False


class JournalCreateRequest(BaseModel):
    """Request schema for POST /api/v1/journal."""

    content: str = Field(..., min_length=1, max_length=10000)
    request_reflection: bool = False


class JournalEntrySchema(BaseModel):
    """Persisted journal entry."""

    id: str
    content: str
    timestamp: datetime


class JournalListResponse(BaseModel):
    """List wrapper for journal entries."""

    items: list[JournalEntrySchema] = Field(default_factory=list)
    total: int = 0


class JournalCreateResponse(BaseModel):
    """Response schema for POST /api/v1/journal."""

    entry: JournalEntrySchema
    emotional_result: EmotionalResult | None = None
    behavioural_result: BehaviouralResult | None = None
    reflection: str | None = None
    safety_required: bool = False


# ---------------------------------------------------------------------------
# Assessments
# ---------------------------------------------------------------------------


class QuestionnaireItemSchema(BaseModel):
    """Single questionnaire question item."""

    index: int
    prompt: str


class QuestionnaireDefinitionSchema(BaseModel):
    """Supported psychological questionnaire definition."""

    code: str
    title: str
    version: str = "1.0"
    description: str
    disclaimer: str
    answer_scale: list[dict[str, Any]] = Field(default_factory=list)
    questions: list[QuestionnaireItemSchema] = Field(default_factory=list)


class QuestionnaireListResponse(BaseModel):
    """List wrapper for supported questionnaires."""

    items: list[QuestionnaireDefinitionSchema] = Field(default_factory=list)
    total: int = 0


class AssessmentSubmitRequest(BaseModel):
    """Request schema for POST /api/v1/assessments/submit."""

    questionnaire: str = Field(..., min_length=1, max_length=32)
    answers: list[int] = Field(..., min_length=1)


class AssessmentEntrySchema(BaseModel):
    """Persisted psychological assessment result."""

    id: str
    questionnaire: str
    questionnaire_version: str
    answers: list[int]
    score: int
    category: str
    interpretation: str
    safety_review_required: bool
    timestamp: datetime


class AssessmentHistoryResponse(BaseModel):
    """List wrapper for assessment history."""

    items: list[AssessmentEntrySchema] = Field(default_factory=list)
    total: int = 0


class AssessmentSubmitResponse(BaseModel):
    """Response schema for POST /api/v1/assessments/submit."""

    assessment: AssessmentEntrySchema
    assessment_result: AssessmentResult
    risk_result: RiskResult
    safety_required: bool = False
    safety_guidance: str | None = None


# ---------------------------------------------------------------------------
# Behavioural Records & Insights
# ---------------------------------------------------------------------------


BehaviourRecordType = Literal["sleep_hours", "activity_minutes", "stress_level"]


class BehaviourRecordCreateRequest(BaseModel):
    """Request schema for POST /api/v1/behaviour/records."""

    record_type: BehaviourRecordType
    value: float = Field(..., ge=0.0)

    @field_validator("value")
    @classmethod
    def validate_value_range(cls, value: float, info: Any) -> float:
        record_type = info.data.get("record_type")
        if record_type == "sleep_hours" and not (0.0 <= value <= 24.0):
            raise ValueError("sleep_hours must be between 0 and 24 hours.")
        if record_type == "activity_minutes" and not (0.0 <= value <= 1440.0):
            raise ValueError("activity_minutes must be between 0 and 1440 minutes.")
        if record_type == "stress_level" and not (1.0 <= value <= 10.0):
            raise ValueError("stress_level must be between 1 and 10.")
        return value


class BehaviourRecordSchema(BaseModel):
    """Persisted behavioural record."""

    id: str
    record_type: BehaviourRecordType
    value: float
    unit: str
    timestamp: datetime


class BehaviourRecordListResponse(BaseModel):
    """List wrapper for behavioural records."""

    items: list[BehaviourRecordSchema] = Field(default_factory=list)
    total: int = 0


class BehaviourInsightsResponse(BaseModel):
    """Response schema for GET /api/v1/behaviour/insights."""

    behavioural_result: BehaviouralResult
    period_days: int = 30


# ---------------------------------------------------------------------------
# Interventions & Feedback
# ---------------------------------------------------------------------------


class InterventionRecommendedResponse(BaseModel):
    """Response schema for GET /api/v1/interventions/recommended."""

    recommendations: list[RecommendationObject] = Field(default_factory=list)
    sources: list[SourceObject] = Field(default_factory=list)
    reason: str = ""
    safety_required: bool = False


class InterventionFeedbackRequest(BaseModel):
    """Request schema for POST /api/v1/interventions/{id}/feedback."""

    rating: int = Field(..., ge=1, le=5)
    completed: bool = True


class InterventionFeedbackSchema(BaseModel):
    """Persisted intervention feedback record."""

    id: str
    intervention_id: str
    rating: int = Field(..., ge=1, le=5)
    completed: bool
    timestamp: datetime


# ---------------------------------------------------------------------------
# Proactive Check-ins
# ---------------------------------------------------------------------------


CheckinStatus = Literal["pending", "available", "completed", "cancelled", "missed"]


class CheckinSchema(BaseModel):
    """Persisted scheduled check-in."""

    id: str
    scheduled_at: datetime
    checkin_type: str
    message: str
    status: CheckinStatus
    response: str | None = None
    completed_at: datetime | None = None
    created_at: datetime


class CheckinListResponse(BaseModel):
    """List wrapper for check-ins."""

    items: list[CheckinSchema] = Field(default_factory=list)
    total: int = 0


class CheckinPreferencesRequest(BaseModel):
    """Request schema for POST /api/v1/checkins/preferences."""

    notifications_enabled: bool
    notification_frequency: NotificationFrequency = "disabled"
    preferred_checkin_time: str = Field(default="09:00", pattern=r"^\d{2}:\d{2}$")
    quiet_hours_enabled: bool = True
    quiet_hours_start: str = Field(default="22:00", pattern=r"^\d{2}:\d{2}$")
    quiet_hours_end: str = Field(default="08:00", pattern=r"^\d{2}:\d{2}$")
    timezone: str = Field(default="UTC", min_length=1, max_length=64)
    consent_granted: bool | None = None
    demo_immediate: bool = False


class CheckinPreferencesResponse(BaseModel):
    """Response schema for POST /api/v1/checkins/preferences."""

    preferences: UserPreferencesSchema
    scheduled_checkin: CheckinSchema | None = None


class CheckinRespondRequest(BaseModel):
    """Request schema for POST /api/v1/checkins/{id}/respond."""

    response: str = Field(..., min_length=1, max_length=2000)
    mood_score: int | None = Field(default=None, ge=1, le=10)


# ---------------------------------------------------------------------------
# Dashboard & Analytics Reports
# ---------------------------------------------------------------------------


class DashboardSummaryResponse(BaseModel):
    """Response schema for GET /api/v1/dashboard/summary."""

    model_config = ConfigDict(extra="allow")

    welcome_name: str = ""
    latest_mood: MoodEntrySchema | None = None
    mood_trend: Literal["improving", "stable", "declining", "insufficient_data"] = (
        "insufficient_data"
    )
    average_mood: float | None = None
    sleep_average: float | None = None
    mood_series: list[dict[str, Any]] = Field(default_factory=list)
    latest_assessment: AssessmentEntrySchema | None = None
    recent_activity: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: list[RecommendationObject] = Field(default_factory=list)
    upcoming_checkins: list[CheckinSchema] = Field(default_factory=list)
    insights: list[str] = Field(default_factory=list)
    empty_state: bool = True


class ReportResponse(BaseModel):
    """Response schema for GET /api/v1/reports/weekly and /reports/monthly."""

    model_config = ConfigDict(extra="allow")

    period_days: int
    start_date: str
    end_date: str
    mood_stats: dict[str, Any] = Field(default_factory=dict)
    behavioural_stats: dict[str, Any] = Field(default_factory=dict)
    assessment_summary: dict[str, Any] = Field(default_factory=dict)
    intervention_summary: dict[str, Any] = Field(default_factory=dict)
    journal_count: int = 0
    checkin_summary: dict[str, Any] = Field(default_factory=dict)
    insights: list[str] = Field(default_factory=list)
    empty_state: bool = True


# ---------------------------------------------------------------------------
# Safety & Execution Monitor
# ---------------------------------------------------------------------------


class SafetyResourceItem(BaseModel):
    """Verified crisis or professional support resource."""

    name: str
    description: str
    contact: str
    url: str | None = None
    region: str = "Global / Local Emergency Services"


class SafetyResourcesResponse(BaseModel):
    """Response schema for GET /api/v1/safety/resources."""

    items: list[SafetyResourceItem] = Field(default_factory=list)
    total: int = 0
    disclaimer: str


class AgentRunSchema(BaseModel):
    """Persisted agent execution trace record (no raw conversation content)."""

    id: str
    request_id: str
    user_id: str
    agent_name: str
    execution_order: int
    started_at: datetime
    completed_at: datetime | None = None
    duration_ms: float
    status: Literal["success", "failed", "skipped"]
    safe_error_category: str | None = None


class AgentRunListResponse(BaseModel):
    """List wrapper for GET /api/v1/debug/agent-runs."""

    items: list[AgentRunSchema] = Field(default_factory=list)
    total: int = 0
