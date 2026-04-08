from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Difficulty(str, Enum):
    easy = "easy"
    medium = "medium"
    hard = "hard"


class ActionType(str, Enum):
    triage = "triage"
    work = "work"
    request_info = "request_info"
    escalate = "escalate"
    merge_duplicate = "merge_duplicate"
    close = "close"
    reprioritize = "reprioritize"
    hold = "hold"


class TicketStatus(str, Enum):
    open = "open"
    in_progress = "in_progress"
    waiting_customer = "waiting_customer"
    escalated = "escalated"
    resolved = "resolved"
    closed = "closed"
    merged = "merged"
    blocked = "blocked"


class CustomerTier(str, Enum):
    standard = "standard"
    premium = "premium"
    vip = "vip"


class RiskLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class PriorityLevel(str, Enum):
    low = "low"
    normal = "normal"
    high = "high"
    urgent = "urgent"


class Ticket(BaseModel):
    ticket_id: str
    customer_name: str
    customer_tier: CustomerTier
    issue_type: str
    priority: PriorityLevel
    risk_level: RiskLevel = RiskLevel.low
    age_minutes: int
    sla_minutes: int
    sentiment: float = Field(ge=-1.0, le=1.0)
    required_action: str
    recommended_macro: str | None = None
    assigned_team: str = "unassigned"
    status: TicketStatus = TicketStatus.open
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    missing_info: bool = False
    duplicate_of: str | None = None
    cost_spent: float = 0.0
    customer_wait_minutes: int = 0
    notes: list[str] = Field(default_factory=list)
    last_action: str | None = None
    resolution_summary: str | None = None
    escalated_at_step: int | None = None
    closed_at_step: int | None = None
    created_step: int = 0

    @field_validator("customer_name", "issue_type", "required_action")
    @classmethod
    def non_empty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be empty")
        return value


class QueueMetrics(BaseModel):
    open_tickets: int
    urgent_tickets: int
    escalated_tickets: int
    pending_customer_tickets: int
    resolved_tickets: int
    overdue_tickets: int
    average_age_minutes: float
    average_sentiment: float
    cost_spent: float
    budget_remaining: float
    utility: float


class Observation(BaseModel):
    task_id: str
    task_name: str
    difficulty: Difficulty
    objective: str
    step: int
    max_steps: int
    time_remaining: int
    budget_remaining: float
    allowed_actions: list[ActionType]
    tickets: list[Ticket]
    queue_metrics: QueueMetrics
    recent_events: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)


class Action(BaseModel):
    action_type: ActionType
    ticket_id: str | None = None
    target_ticket_id: str | None = None
    priority: PriorityLevel | None = None
    team: str | None = None
    macro_id: str | None = None
    message: str | None = None
    quantity: int | None = None
    rationale: str | None = None
    notes: str | None = None

    @field_validator("team", "macro_id", "message", "rationale", "notes")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return value
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def validate_action(self) -> "Action":
        if self.action_type in {ActionType.triage, ActionType.work, ActionType.request_info, ActionType.escalate, ActionType.close, ActionType.reprioritize}:
            if not self.ticket_id:
                raise ValueError(f"ticket_id is required for {self.action_type.value}")
        if self.action_type == ActionType.merge_duplicate and not self.target_ticket_id:
            raise ValueError("target_ticket_id is required for merge_duplicate")
        if self.action_type == ActionType.merge_duplicate and not self.ticket_id:
            raise ValueError("ticket_id is required for merge_duplicate")
        if self.action_type == ActionType.triage and not self.team:
            raise ValueError("team is required for triage")
        if self.action_type == ActionType.work and not self.macro_id:
            raise ValueError("macro_id is required for work")
        if self.action_type == ActionType.reprioritize and self.priority is None:
            raise ValueError("priority is required for reprioritize")
        return self


class Reward(BaseModel):
    value: float
    components: dict[str, float] = Field(default_factory=dict)


class ActionRecord(BaseModel):
    step: int
    action: Action
    reward: float
    utility_before: float
    utility_after: float
    message: str
    valid: bool = True
    destructive: bool = False
    ticket_id: str | None = None


class EpisodeStats(BaseModel):
    resolved_tickets: int
    unresolved_tickets: int
    overdue_tickets: int
    invalid_actions: int
    destructive_actions: int
    cost_spent: float
    budget_remaining: float
    completion_rate: float
    sla_rate: float
    risk_containment_rate: float
    cost_efficiency: float
    sentiment_recovery: float
    history: list[ActionRecord] = Field(default_factory=list)


class GraderResult(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    breakdown: dict[str, float] = Field(default_factory=dict)
    summary: str


class TaskDefinition(BaseModel):
    task_id: str
    name: str
    difficulty: Difficulty
    objective: str
    description: str
    max_steps: int
    starting_budget: float
    starting_time: int
    allowed_actions: list[ActionType]
    tickets: list[Ticket]
    constraints: list[str] = Field(default_factory=list)
    grader_weights: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
