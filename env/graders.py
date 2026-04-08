from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Iterable

from .models import ActionRecord, ActionType, EpisodeStats, GraderResult, TaskDefinition, Ticket, TicketStatus


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def is_ticket_complete(ticket: Ticket) -> bool:
    if ticket.status in {TicketStatus.resolved, TicketStatus.closed, TicketStatus.merged}:
        return True
    if ticket.status == TicketStatus.escalated and (ticket.required_action.startswith("security") or ticket.risk_level.value in {"high", "critical"}):
        return True
    if ticket.status == TicketStatus.waiting_customer and ticket.missing_info:
        return True
    return False


def ticket_resolution_quality(ticket: Ticket) -> float:
    if ticket.status in {TicketStatus.resolved, TicketStatus.closed}:
        base = 1.0
    elif ticket.status == TicketStatus.escalated:
        base = 0.72
    elif ticket.status == TicketStatus.waiting_customer:
        base = 0.42
    elif ticket.status == TicketStatus.in_progress:
        base = 0.3
    else:
        base = 0.15

    if ticket.duplicate_of and ticket.status == TicketStatus.merged:
        base = max(base, 0.88)
    if ticket.required_action.startswith("security") and ticket.status == TicketStatus.escalated:
        base = max(base, 0.92)
    if ticket.required_action.startswith("acknowledge") and ticket.status in {TicketStatus.resolved, TicketStatus.closed}:
        base = max(base, 0.9)
    return clamp(base * 0.5 + 0.5 * ticket.progress)


def sla_score(ticket: Ticket) -> float:
    if ticket.status in {TicketStatus.resolved, TicketStatus.closed, TicketStatus.merged}:
        elapsed = ticket.age_minutes
        if elapsed <= ticket.sla_minutes:
            return 1.0
        over = (elapsed - ticket.sla_minutes) / max(ticket.sla_minutes, 1)
        return clamp(1.0 - over)
    over = max(0, ticket.age_minutes - ticket.sla_minutes)
    return clamp(1.0 - over / max(ticket.sla_minutes, 1))


def sentiment_score(ticket: Ticket) -> float:
    improved = (ticket.sentiment + 1.0) / 2.0
    if ticket.status in {TicketStatus.resolved, TicketStatus.closed}:
        improved = min(1.0, improved + 0.15 * ticket.progress)
    return clamp(improved)


def risk_score(ticket: Ticket) -> float:
    if ticket.risk_level.value in {"low"}:
        return 1.0 if ticket.status in {TicketStatus.resolved, TicketStatus.closed, TicketStatus.merged} else 0.85
    if ticket.risk_level.value == "medium":
        return 0.95 if ticket.status in {TicketStatus.resolved, TicketStatus.closed, TicketStatus.escalated, TicketStatus.merged} else 0.6
    if ticket.risk_level.value == "high":
        return 1.0 if ticket.status in {TicketStatus.escalated, TicketStatus.resolved, TicketStatus.closed} else 0.45
    return 1.0 if ticket.status == TicketStatus.escalated else 0.2


def cost_score(stats: EpisodeStats, task: TaskDefinition) -> float:
    spent_ratio = stats.cost_spent / max(task.starting_budget, 1e-6)
    return clamp(1.0 - spent_ratio)


def aggregate_episode_stats(task: TaskDefinition, tickets: list[Ticket], history: list[ActionRecord], budget_remaining: float) -> EpisodeStats:
    resolved = sum(1 for ticket in tickets if is_ticket_complete(ticket))
    overdue = sum(1 for ticket in tickets if ticket.age_minutes > ticket.sla_minutes and not is_ticket_complete(ticket))
    invalid_actions = sum(1 for record in history if not record.valid)
    destructive_actions = sum(1 for record in history if record.destructive)
    cost_spent = task.starting_budget - budget_remaining
    total = max(len(tickets), 1)

    completion_rate = resolved / total
    sla_rate = sum(sla_score(ticket) for ticket in tickets) / total
    risk_containment_rate = sum(risk_score(ticket) for ticket in tickets) / total
    cost_efficiency = clamp(1.0 - cost_spent / max(task.starting_budget, 1e-6))
    sentiment_recovery = sum(sentiment_score(ticket) for ticket in tickets) / total

    return EpisodeStats(
        resolved_tickets=resolved,
        unresolved_tickets=len(tickets) - resolved,
        overdue_tickets=overdue,
        invalid_actions=invalid_actions,
        destructive_actions=destructive_actions,
        cost_spent=cost_spent,
        budget_remaining=budget_remaining,
        completion_rate=completion_rate,
        sla_rate=sla_rate,
        risk_containment_rate=risk_containment_rate,
        cost_efficiency=cost_efficiency,
        sentiment_recovery=sentiment_recovery,
        history=history,
    )


def _weighted_score(weight_map: dict[str, float], values: dict[str, float]) -> float:
    total_weight = sum(weight_map.values()) or 1.0
    score = 0.0
    for key, weight in weight_map.items():
        score += weight * values.get(key, 0.0)
    return clamp(score / total_weight)


def _easy_grader(task: TaskDefinition, tickets: list[Ticket], stats: EpisodeStats, history: list[ActionRecord]) -> GraderResult:
    ticket = tickets[0]
    resolution = 1.0 if ticket.status in {TicketStatus.resolved, TicketStatus.closed} and ticket.progress >= 0.9 else ticket.progress
    sla = sla_score(ticket)
    cost = cost_score(stats, task)
    sentiment = sentiment_score(ticket)
    invalid_penalty = 1.0 if stats.invalid_actions == 0 else max(0.0, 1.0 - 0.25 * stats.invalid_actions)
    score = _weighted_score(
        task.grader_weights,
        {
            "resolution": resolution,
            "sla": sla,
            "cost": cost,
            "sentiment": sentiment,
        },
    ) * invalid_penalty
    breakdown = {
        "resolution": round(resolution, 4),
        "sla": round(sla, 4),
        "cost": round(cost, 4),
        "sentiment": round(sentiment, 4),
        "invalid_penalty": round(invalid_penalty, 4),
    }
    return GraderResult(score=round(clamp(score), 6), breakdown=breakdown, summary="Single-ticket VIP refund triage")


def _medium_grader(task: TaskDefinition, tickets: list[Ticket], stats: EpisodeStats, history: list[ActionRecord]) -> GraderResult:
    duplicate_source = next(ticket for ticket in tickets if ticket.ticket_id == "M-201")
    duplicate_target = next(ticket for ticket in tickets if ticket.ticket_id == "M-202")
    info_ticket = next(ticket for ticket in tickets if ticket.ticket_id == "M-203")

    resolution = sum(ticket_resolution_quality(ticket) for ticket in tickets) / len(tickets)
    duplicate_handling = 1.0 if duplicate_source.status == TicketStatus.merged and duplicate_source.duplicate_of == duplicate_target.ticket_id else 0.25
    if duplicate_target.status in {TicketStatus.resolved, TicketStatus.closed, TicketStatus.escalated}:
        duplicate_handling = min(1.0, duplicate_handling + 0.2)
    request_info_handling = 1.0 if info_ticket.status in {TicketStatus.waiting_customer, TicketStatus.resolved, TicketStatus.closed} and info_ticket.missing_info else 0.3
    sla = sum(sla_score(ticket) for ticket in tickets) / len(tickets)
    cost = cost_score(stats, task)
    sentiment = sum(sentiment_score(ticket) for ticket in tickets) / len(tickets)

    score = _weighted_score(
        task.grader_weights,
        {
            "resolution": resolution,
            "duplicate_handling": 0.5 * duplicate_handling + 0.5 * request_info_handling,
            "sla": sla,
            "cost": cost,
            "sentiment": sentiment,
        },
    )
    no_invalid = 1.0 if stats.invalid_actions == 0 else max(0.0, 1.0 - 0.2 * stats.invalid_actions)
    score *= no_invalid
    breakdown = {
        "resolution": round(resolution, 4),
        "duplicate_handling": round(duplicate_handling, 4),
        "request_info_handling": round(request_info_handling, 4),
        "sla": round(sla, 4),
        "cost": round(cost, 4),
        "sentiment": round(sentiment, 4),
        "invalid_penalty": round(no_invalid, 4),
    }
    return GraderResult(score=round(clamp(score), 6), breakdown=breakdown, summary="Queue cleanup with duplicate handling")


def _hard_grader(task: TaskDefinition, tickets: list[Ticket], stats: EpisodeStats, history: list[ActionRecord]) -> GraderResult:
    by_id = {ticket.ticket_id: ticket for ticket in tickets}
    security = by_id["H-301"]
    billing = by_id["H-302"]
    onboarding = by_id["H-303"]
    feature_parent = by_id["H-304"]
    feature_duplicate = by_id["H-305"]
    engineering = by_id["H-306"]

    resolution = sum(ticket_resolution_quality(ticket) for ticket in tickets) / len(tickets)
    risk = (
        0.35 * risk_score(security)
        + 0.2 * risk_score(onboarding)
        + 0.15 * risk_score(engineering)
        + 0.15 * risk_score(billing)
        + 0.15 * (1.0 if feature_duplicate.status == TicketStatus.merged else 0.4)
    )
    sla = sum(sla_score(ticket) for ticket in tickets) / len(tickets)
    cost = cost_score(stats, task)
    sentiment = sum(sentiment_score(ticket) for ticket in tickets) / len(tickets)

    planning = 0.0
    critical_actions = [record for record in history if record.ticket_id == "H-301"]
    if critical_actions:
        first = critical_actions[0]
        if first.action.action_type in {ActionType.escalate, ActionType.work}:
            planning = 1.0 if first.step <= 2 else 0.65
        else:
            planning = 0.25
    if any(record.action.action_type == "merge_duplicate" and record.ticket_id == "H-305" for record in history):
        planning = min(1.0, planning + 0.15)
    if feature_parent.status == TicketStatus.closed:
        planning = min(1.0, planning + 0.1)

    score = _weighted_score(
        task.grader_weights,
        {
            "resolution": resolution,
            "risk": risk,
            "sla": sla,
            "cost": cost,
            "sentiment": sentiment,
            "planning": planning,
        },
    )

    if stats.destructive_actions:
        score *= max(0.0, 1.0 - 0.25 * stats.destructive_actions)
    if stats.invalid_actions:
        score *= max(0.0, 1.0 - 0.15 * stats.invalid_actions)

    breakdown = {
        "resolution": round(resolution, 4),
        "risk": round(risk, 4),
        "sla": round(sla, 4),
        "cost": round(cost, 4),
        "sentiment": round(sentiment, 4),
        "planning": round(planning, 4),
        "invalid_actions": stats.invalid_actions,
        "destructive_actions": stats.destructive_actions,
    }
    return GraderResult(score=round(clamp(score), 6), breakdown=breakdown, summary="Long-horizon support shift management")


def grade_episode(task: TaskDefinition, tickets: list[Ticket], history: list[ActionRecord], budget_remaining: float) -> GraderResult:
    stats = aggregate_episode_stats(task, tickets, history, budget_remaining)
    if task.difficulty.value == "easy":
        return _easy_grader(task, tickets, stats, history)
    if task.difficulty.value == "medium":
        return _medium_grader(task, tickets, stats, history)
    return _hard_grader(task, tickets, stats, history)
