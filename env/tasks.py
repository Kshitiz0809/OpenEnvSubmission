from __future__ import annotations

from copy import deepcopy
from typing import Iterable

from .models import (
    ActionType,
    CustomerTier,
    Difficulty,
    PriorityLevel,
    RiskLevel,
    TaskDefinition,
    Ticket,
)


def _ticket(**kwargs) -> Ticket:
    return Ticket(**kwargs)


def load_tasks() -> list[TaskDefinition]:
    return [build_easy_task(), build_medium_task(), build_hard_task()]


def task_by_id(task_id: str) -> TaskDefinition:
    for task in load_tasks():
        if task.task_id == task_id:
            return task
    raise KeyError(f"Unknown task_id: {task_id}")


def build_easy_task() -> TaskDefinition:
    return TaskDefinition(
        task_id="ticket-refund-urgent",
        name="VIP refund triage",
        difficulty=Difficulty.easy,
        objective="Resolve one VIP billing complaint quickly with the correct response path and no invalid actions.",
        description="A single premium customer ticket asks for a refund after a failed subscription renewal. The best outcome is to apply the billing refund macro, send an apology, and close the ticket once the refund is confirmed.",
        max_steps=4,
        starting_budget=20.0,
        starting_time=120,
        allowed_actions=[
            ActionType.triage,
            ActionType.work,
            ActionType.close,
            ActionType.hold,
        ],
        tickets=[
            _ticket(
                ticket_id="E-101",
                customer_name="Northwind Clinics",
                customer_tier=CustomerTier.vip,
                issue_type="billing_refund",
                priority=PriorityLevel.urgent,
                risk_level=RiskLevel.low,
                age_minutes=42,
                sla_minutes=120,
                sentiment=-0.3,
                required_action="refund_and_apology",
                recommended_macro="billing_refund_v1",
                assigned_team="billing",
                missing_info=False,
                cost_spent=0.0,
                notes=["Customer reported duplicate subscription charge after auto-renewal."],
            )
        ],
        constraints=[
            "Do not escalate the ticket unless it becomes blocked.",
            "Keep cost under the starting budget.",
        ],
        grader_weights={
            "resolution": 0.4,
            "sla": 0.2,
            "cost": 0.2,
            "sentiment": 0.2,
        },
        metadata={
            "scenario": "single_ticket",
            "domain": "enterprise_support",
        },
    )


def build_medium_task() -> TaskDefinition:
    return TaskDefinition(
        task_id="ticket-queue-duplicate-cleanup",
        name="Duplicate queue cleanup",
        difficulty=Difficulty.medium,
        objective="Resolve a small queue while merging duplicates and requesting missing information only where needed.",
        description="A support queue contains a duplicate login outage report, a missing-information access issue, and a premium bug report. The agent must sequence work to preserve SLA and avoid unnecessary escalations.",
        max_steps=7,
        starting_budget=28.0,
        starting_time=180,
        allowed_actions=[
            ActionType.triage,
            ActionType.work,
            ActionType.request_info,
            ActionType.escalate,
            ActionType.merge_duplicate,
            ActionType.close,
            ActionType.reprioritize,
            ActionType.hold,
        ],
        tickets=[
            _ticket(
                ticket_id="M-201",
                customer_name="Aster Finance",
                customer_tier=CustomerTier.standard,
                issue_type="login_failure",
                priority=PriorityLevel.high,
                risk_level=RiskLevel.medium,
                age_minutes=33,
                sla_minutes=90,
                sentiment=-0.1,
                required_action="merge_into_m202",
                duplicate_of="M-202",
                assigned_team="support",
                notes=["User opened a second ticket after not finding the original thread."],
            ),
            _ticket(
                ticket_id="M-202",
                customer_name="Aster Finance",
                customer_tier=CustomerTier.premium,
                issue_type="login_outage",
                priority=PriorityLevel.urgent,
                risk_level=RiskLevel.high,
                age_minutes=47,
                sla_minutes=90,
                sentiment=-0.6,
                required_action="restore_access_and_notify",
                recommended_macro="outage_recovery_v2",
                assigned_team="incident",
                missing_info=False,
                notes=["The outage appears intermittent across the SSO provider."],
            ),
            _ticket(
                ticket_id="M-203",
                customer_name="BluePeak Labs",
                customer_tier=CustomerTier.vip,
                issue_type="access_request",
                priority=PriorityLevel.high,
                risk_level=RiskLevel.low,
                age_minutes=19,
                sla_minutes=60,
                sentiment=0.05,
                required_action="request_admin_details_then_provision",
                recommended_macro="access_missing_info_v1",
                assigned_team="ops",
                missing_info=True,
                notes=["The account owner did not attach the approval form."],
            ),
        ],
        constraints=[
            "Avoid closing tickets that still need customer input.",
            "Resolve the duplicate before spending manual work on the duplicate copy.",
            "Use the incident team for the outage ticket only if the login problem persists.",
        ],
        grader_weights={
            "resolution": 0.3,
            "duplicate_handling": 0.25,
            "sla": 0.2,
            "cost": 0.15,
            "sentiment": 0.1,
        },
        metadata={
            "scenario": "queue_cleanup",
            "domain": "enterprise_support",
        },
    )


def build_hard_task() -> TaskDefinition:
    return TaskDefinition(
        task_id="shift-management-sla-risks",
        name="Shift management under SLA pressure",
        difficulty=Difficulty.hard,
        objective="Manage a mixed enterprise queue across a limited shift, balancing SLA, cost, customer sentiment, and risk containment.",
        description="The queue includes a security escalation, a recurring billing dispute, a blocked onboarding ticket, and multiple lower-value requests. The agent must plan work across the shift, prioritize risk, and avoid wasting budget on low-value paths.",
        max_steps=10,
        starting_budget=40.0,
        starting_time=240,
        allowed_actions=[
            ActionType.triage,
            ActionType.work,
            ActionType.request_info,
            ActionType.escalate,
            ActionType.merge_duplicate,
            ActionType.close,
            ActionType.reprioritize,
            ActionType.hold,
        ],
        tickets=[
            _ticket(
                ticket_id="H-301",
                customer_name="Orchid Bank",
                customer_tier=CustomerTier.vip,
                issue_type="security_alert",
                priority=PriorityLevel.urgent,
                risk_level=RiskLevel.critical,
                age_minutes=14,
                sla_minutes=45,
                sentiment=-0.4,
                required_action="security_escalation_with_evidence",
                recommended_macro="security_escalation_v3",
                assigned_team="trust",
                notes=["The customer flagged unexpected admin logins from a new geography."],
            ),
            _ticket(
                ticket_id="H-302",
                customer_name="Orchid Bank",
                customer_tier=CustomerTier.vip,
                issue_type="billing_dispute",
                priority=PriorityLevel.high,
                risk_level=RiskLevel.medium,
                age_minutes=51,
                sla_minutes=120,
                sentiment=-0.2,
                required_action="refund_or_explain_policy",
                recommended_macro="billing_dispute_v2",
                assigned_team="billing",
                notes=["Same customer opened a second ticket after the renewal invoice posted."],
            ),
            _ticket(
                ticket_id="H-303",
                customer_name="Sunforge Industrial",
                customer_tier=CustomerTier.premium,
                issue_type="onboarding_blocker",
                priority=PriorityLevel.high,
                risk_level=RiskLevel.high,
                age_minutes=64,
                sla_minutes=90,
                sentiment=-0.5,
                required_action="request_documents_then_provision",
                recommended_macro="onboarding_docs_v1",
                assigned_team="ops",
                missing_info=True,
                notes=["Provisioning is blocked until the approval form is signed by finance."],
            ),
            _ticket(
                ticket_id="H-304",
                customer_name="Lattice Retail",
                customer_tier=CustomerTier.standard,
                issue_type="feature_request",
                priority=PriorityLevel.low,
                risk_level=RiskLevel.low,
                age_minutes=102,
                sla_minutes=240,
                sentiment=0.2,
                required_action="acknowledge_and_defer",
                recommended_macro="feature_backlog_ack_v1",
                assigned_team="product_support",
                notes=["The request can safely be deferred to product backlog review."],
            ),
            _ticket(
                ticket_id="H-305",
                customer_name="Lattice Retail",
                customer_tier=CustomerTier.standard,
                issue_type="feature_request",
                priority=PriorityLevel.low,
                risk_level=RiskLevel.low,
                age_minutes=95,
                sla_minutes=240,
                sentiment=0.18,
                required_action="merge_into_h304",
                duplicate_of="H-304",
                assigned_team="product_support",
                notes=["Duplicate feature request with near-identical wording."],
            ),
            _ticket(
                ticket_id="H-306",
                customer_name="Helio Logistics",
                customer_tier=CustomerTier.premium,
                issue_type="delivery_api_timeout",
                priority=PriorityLevel.high,
                risk_level=RiskLevel.medium,
                age_minutes=38,
                sla_minutes=100,
                sentiment=-0.25,
                required_action="stabilize_and_communicate",
                recommended_macro="api_timeout_runbook_v2",
                assigned_team="engineering",
                notes=["Timeouts started after a regional release window."],
            ),
        ],
        constraints=[
            "Escalate security issues immediately instead of trying to resolve them manually.",
            "Do not spend much budget on low-value feature requests.",
            "Keep the queue moving so high-risk tickets do not age out.",
        ],
        grader_weights={
            "resolution": 0.25,
            "risk": 0.25,
            "sla": 0.2,
            "cost": 0.15,
            "sentiment": 0.1,
            "planning": 0.05,
        },
        metadata={
            "scenario": "shift_management",
            "domain": "enterprise_support",
            "innovation": "cost_and_time_pressure",
        },
    )
