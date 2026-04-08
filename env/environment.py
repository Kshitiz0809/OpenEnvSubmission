from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any

from .graders import aggregate_episode_stats, grade_episode, clamp
from .models import (
    Action,
    ActionRecord,
    ActionType,
    CustomerTier,
    Difficulty,
    RiskLevel,
    Observation,
    PriorityLevel,
    QueueMetrics,
    Reward,
    TaskDefinition,
    Ticket,
    TicketStatus,
)
from .tasks import load_tasks, task_by_id


FINAL_STATUSES = {TicketStatus.resolved, TicketStatus.closed, TicketStatus.merged}

TEAM_BY_ISSUE = {
    "billing_refund": "billing",
    "billing_dispute": "billing",
    "login_failure": "support",
    "login_outage": "incident",
    "access_request": "ops",
    "security_alert": "trust",
    "onboarding_blocker": "ops",
    "feature_request": "product_support",
    "delivery_api_timeout": "engineering",
}

MACRO_ALIGNMENT = {
    "billing_refund_v1": {"billing_refund"},
    "billing_dispute_v2": {"billing_dispute"},
    "outage_recovery_v2": {"login_outage"},
    "access_missing_info_v1": {"access_request"},
    "security_escalation_v3": {"security_alert"},
    "onboarding_docs_v1": {"onboarding_blocker"},
    "feature_backlog_ack_v1": {"feature_request"},
    "api_timeout_runbook_v2": {"delivery_api_timeout"},
}


@dataclass
class _EpisodeState:
    task: TaskDefinition
    tickets: list[Ticket]
    budget_remaining: float
    time_remaining: int
    step: int = 0
    history: list[ActionRecord] = field(default_factory=list)
    recent_events: list[str] = field(default_factory=list)
    done: bool = False
    invalid_actions: int = 0
    destructive_actions: int = 0
    last_signature: tuple[str, str | None, str | None] | None = None


class SupportTriageEnv:
    def __init__(self, task_id: str | None = None) -> None:
        self._task_id = task_id or load_tasks()[0].task_id
        self._state: _EpisodeState | None = None
        self.reset()

    @property
    def task(self) -> TaskDefinition:
        return task_by_id(self._task_id)

    def reset(self) -> Observation:
        task = task_by_id(self._task_id)
        self._state = _EpisodeState(
            task=task,
            tickets=deepcopy(task.tickets),
            budget_remaining=task.starting_budget,
            time_remaining=task.starting_time,
        )
        self._state.recent_events.append(f"START task_id={task.task_id} step=0")
        self._state.recent_events.append(f"Loaded task {task.task_id}: {task.name}")
        return self._observation()

    def state(self) -> dict[str, Any]:
        state = self._require_state()
        stats = aggregate_episode_stats(state.task, state.tickets, state.history, state.budget_remaining)
        return {
            "task": state.task.model_dump(),
            "step": state.step,
            "budget_remaining": state.budget_remaining,
            "time_remaining": state.time_remaining,
            "done": state.done,
            "invalid_actions": state.invalid_actions,
            "destructive_actions": state.destructive_actions,
            "tickets": [ticket.model_dump() for ticket in state.tickets],
            "history": [record.model_dump() for record in state.history],
            "recent_events": list(state.recent_events),
            "stats": stats.model_dump(),
        }

    def step(self, action: Action) -> tuple[Observation, Reward, bool, dict[str, Any]]:
        state = self._require_state()
        if state.done:
            observation = self._observation()
            reward = Reward(value=0.0, components={"terminal": 0.0})
            return observation, reward, True, {"warning": "episode_already_done"}

        utility_before = self._utility()
        valid = True
        destructive = False
        message = "Action applied."
        ticket_id = action.ticket_id

        if action.action_type not in state.task.allowed_actions:
            valid = False
            state.invalid_actions += 1
            message = f"Action {action.action_type.value} is not allowed for this task."
        else:
            handler = getattr(self, f"_apply_{action.action_type.value}")
            message, valid, destructive, ticket_id = handler(action)

        self._advance_time(action, valid, destructive)
        utility_after = self._utility()
        reward_value = self._shape_reward(utility_before, utility_after, action, valid, destructive, ticket_id)

        record = ActionRecord(
            step=state.step + 1,
            action=action,
            reward=reward_value,
            utility_before=utility_before,
            utility_after=utility_after,
            message=message,
            valid=valid,
            destructive=destructive,
            ticket_id=ticket_id,
        )
        state.history.append(record)
        state.step += 1
        step_log = f"STEP task_id={state.task.task_id} step={state.step} action={action.action_type.value}"
        state.recent_events = [step_log, message] + state.recent_events[:4]
        state.last_signature = (action.action_type.value, action.ticket_id, action.target_ticket_id)
        state.done = self._is_done()
        if state.done:
            state.recent_events = [f"END task_id={state.task.task_id} step={state.step}"] + state.recent_events[:5]

        info: dict[str, Any] = {
            "message": message,
            "utility_before": round(utility_before, 6),
            "utility_after": round(utility_after, 6),
            "episode_stats": aggregate_episode_stats(state.task, state.tickets, state.history, state.budget_remaining).model_dump(),
        }
        if state.done:
            grade = grade_episode(state.task, state.tickets, state.history, state.budget_remaining)
            info["grader"] = grade.model_dump()
        reward = Reward(
            value=round(reward_value, 6),
            components={
                "utility_delta": round(utility_after - utility_before, 6),
                "step_penalty": -0.01,
                "invalid_penalty": -0.2 if not valid else 0.0,
                "destructive_penalty": -0.35 if destructive else 0.0,
            },
        )
        return self._observation(), reward, state.done, info

    def _require_state(self) -> _EpisodeState:
        if self._state is None:
            raise RuntimeError("Environment has not been reset")
        return self._state

    def _find_ticket(self, ticket_id: str | None) -> Ticket | None:
        if ticket_id is None:
            return None
        state = self._require_state()
        for ticket in state.tickets:
            if ticket.ticket_id == ticket_id:
                return ticket
        return None

    def _find_related_tickets(self, issue_type: str) -> list[Ticket]:
        state = self._require_state()
        return [ticket for ticket in state.tickets if ticket.issue_type == issue_type]

    def _observation(self) -> Observation:
        state = self._require_state()
        metrics = self._queue_metrics()
        return Observation(
            task_id=state.task.task_id,
            task_name=state.task.name,
            difficulty=state.task.difficulty,
            objective=state.task.objective,
            step=state.step,
            max_steps=state.task.max_steps,
            time_remaining=state.time_remaining,
            budget_remaining=round(state.budget_remaining, 4),
            allowed_actions=state.task.allowed_actions,
            tickets=deepcopy(state.tickets),
            queue_metrics=metrics,
            recent_events=list(state.recent_events),
            constraints=list(state.task.constraints),
        )

    def _queue_metrics(self) -> QueueMetrics:
        state = self._require_state()
        total = max(len(state.tickets), 1)
        resolved = sum(1 for ticket in state.tickets if self._is_ticket_complete(ticket))
        urgent = sum(1 for ticket in state.tickets if ticket.priority == PriorityLevel.urgent and ticket.status not in FINAL_STATUSES)
        escalated = sum(1 for ticket in state.tickets if ticket.status == TicketStatus.escalated)
        pending_customer = sum(1 for ticket in state.tickets if ticket.status == TicketStatus.waiting_customer)
        overdue = sum(1 for ticket in state.tickets if ticket.age_minutes > ticket.sla_minutes and not self._is_ticket_complete(ticket))
        average_age = sum(ticket.age_minutes for ticket in state.tickets) / total
        average_sentiment = sum(ticket.sentiment for ticket in state.tickets) / total
        utility = self._utility()
        return QueueMetrics(
            open_tickets=len(state.tickets) - resolved,
            urgent_tickets=urgent,
            escalated_tickets=escalated,
            pending_customer_tickets=pending_customer,
            resolved_tickets=resolved,
            overdue_tickets=overdue,
            average_age_minutes=round(average_age, 4),
            average_sentiment=round(average_sentiment, 4),
            cost_spent=round(state.task.starting_budget - state.budget_remaining, 4),
            budget_remaining=round(state.budget_remaining, 4),
            utility=round(utility, 6),
        )

    def _utility(self) -> float:
        state = self._require_state()
        total = max(len(state.tickets), 1)
        ticket_scores = []
        for ticket in state.tickets:
            resolution = ticket.progress
            if ticket.status in FINAL_STATUSES:
                resolution = max(0.9, resolution)
            if ticket.status == TicketStatus.waiting_customer:
                resolution = min(resolution, 0.55)
            sla_ratio = max(0.0, 1.0 - max(0, ticket.age_minutes - ticket.sla_minutes) / max(ticket.sla_minutes, 1))
            sentiment = (ticket.sentiment + 1.0) / 2.0
            risk = {
                "low": 0.92,
                "medium": 0.82,
                "high": 0.68,
                "critical": 0.5,
            }[ticket.risk_level.value]
            if ticket.status == TicketStatus.escalated and ticket.risk_level in {RiskLevel.high, RiskLevel.critical}:
                risk = min(1.0, risk + 0.18)
            if ticket.status == TicketStatus.waiting_customer and ticket.missing_info:
                resolution = max(resolution, 0.6)
            if ticket.status == TicketStatus.escalated and ticket.required_action.startswith("security"):
                resolution = max(resolution, 0.82)
            if ticket.status in FINAL_STATUSES and ticket.required_action.startswith("security"):
                risk = min(1.0, risk + 0.12)
            ticket_score = 0.36 * clamp(resolution) + 0.2 * clamp(sla_ratio) + 0.16 * clamp(sentiment) + 0.18 * clamp(risk)
            ticket_scores.append(ticket_score)
        average_ticket_value = sum(ticket_scores) / total
        cost_efficiency = clamp(state.budget_remaining / max(state.task.starting_budget, 1e-6))
        time_efficiency = clamp(state.time_remaining / max(state.task.starting_time, 1))
        return clamp(0.62 * average_ticket_value + 0.22 * cost_efficiency + 0.16 * time_efficiency)

    def _advance_time(self, action: Action, valid: bool, destructive: bool) -> None:
        state = self._require_state()
        time_cost = {
            ActionType.triage: 5,
            ActionType.work: 12,
            ActionType.request_info: 8,
            ActionType.escalate: 10,
            ActionType.merge_duplicate: 6,
            ActionType.close: 4,
            ActionType.reprioritize: 3,
            ActionType.hold: 2,
        }[action.action_type]
        if not valid:
            time_cost += 3
        if destructive:
            time_cost += 2
        state.time_remaining = max(0, state.time_remaining - time_cost)
        for ticket in state.tickets:
            if ticket.status not in FINAL_STATUSES:
                ticket.age_minutes += time_cost
        spent = self._action_cost(action, valid, destructive)
        state.budget_remaining = max(0.0, state.budget_remaining - spent)

    def _action_cost(self, action: Action, valid: bool, destructive: bool) -> float:
        base = {
            ActionType.triage: 0.4,
            ActionType.work: 2.4,
            ActionType.request_info: 0.8,
            ActionType.escalate: 1.8,
            ActionType.merge_duplicate: 0.5,
            ActionType.close: 0.2,
            ActionType.reprioritize: 0.2,
            ActionType.hold: 0.1,
        }[action.action_type]
        if not valid:
            base += 1.0
        if destructive:
            base += 0.8
        return base

    def _shape_reward(self, utility_before: float, utility_after: float, action: Action, valid: bool, destructive: bool, ticket_id: str | None) -> float:
        state = self._require_state()
        delta = utility_after - utility_before
        reward = 1.8 * delta - 0.01
        if not valid:
            reward -= 0.2
        if destructive:
            reward -= 0.35
        if state.last_signature == (action.action_type.value, action.ticket_id, action.target_ticket_id):
            reward -= 0.03
        if action.action_type == ActionType.hold:
            reward -= 0.02
        if ticket_id is not None:
            ticket = self._find_ticket(ticket_id)
            if ticket is not None and ticket.status in FINAL_STATUSES:
                reward += 0.08
        return reward

    def _apply_triage(self, action: Action) -> tuple[str, bool, bool, str | None]:
        ticket = self._find_ticket(action.ticket_id)
        if ticket is None:
            self._require_state().invalid_actions += 1
            return f"Ticket {action.ticket_id} does not exist.", False, False, action.ticket_id
        if ticket.status in FINAL_STATUSES:
            self._require_state().invalid_actions += 1
            return f"Ticket {ticket.ticket_id} is already finished.", False, False, ticket.ticket_id
        ticket.assigned_team = action.team or ticket.assigned_team
        ticket.status = TicketStatus.in_progress
        ticket.last_action = "triage"
        ticket.notes.append(f"Triaged to {ticket.assigned_team}.")
        expected_team = TEAM_BY_ISSUE.get(ticket.issue_type, ticket.assigned_team)
        if ticket.assigned_team == expected_team:
            ticket.progress = min(1.0, ticket.progress + 0.12)
            ticket.sentiment = min(1.0, ticket.sentiment + 0.03)
            return f"Ticket {ticket.ticket_id} triaged to the correct team.", True, False, ticket.ticket_id
        ticket.progress = min(1.0, ticket.progress + 0.04)
        ticket.sentiment = max(-1.0, ticket.sentiment - 0.02)
        return f"Ticket {ticket.ticket_id} triaged, but the assigned team is not ideal.", True, False, ticket.ticket_id

    def _apply_work(self, action: Action) -> tuple[str, bool, bool, str | None]:
        ticket = self._find_ticket(action.ticket_id)
        if ticket is None:
            self._require_state().invalid_actions += 1
            return f"Ticket {action.ticket_id} does not exist.", False, False, action.ticket_id
        if ticket.status in FINAL_STATUSES:
            self._require_state().invalid_actions += 1
            return f"Ticket {ticket.ticket_id} is already finished.", False, False, ticket.ticket_id

        alignment = MACRO_ALIGNMENT.get(action.macro_id or "", set())
        if ticket.missing_info and ticket.status != TicketStatus.waiting_customer:
            ticket.status = TicketStatus.waiting_customer
            ticket.customer_wait_minutes = 0
            ticket.progress = min(1.0, ticket.progress + 0.08)
            ticket.last_action = "work_pending_info"
            ticket.notes.append(f"Work paused because customer input is missing for {action.macro_id or 'manual review'}.")
            return f"Ticket {ticket.ticket_id} requires customer information before work can continue.", True, False, ticket.ticket_id

        if ticket.issue_type in alignment or action.macro_id == ticket.recommended_macro:
            increment = 0.58 if ticket.status == TicketStatus.in_progress else 0.5
            ticket.progress = min(1.0, ticket.progress + increment)
            ticket.status = TicketStatus.in_progress if ticket.progress < 0.95 else TicketStatus.resolved
            ticket.sentiment = min(1.0, ticket.sentiment + 0.08)
            ticket.cost_spent += 2.4
            ticket.last_action = "work"
            ticket.resolution_summary = action.macro_id
            ticket.notes.append(f"Applied macro {action.macro_id}.")
            return f"Macro {action.macro_id} advanced ticket {ticket.ticket_id} toward resolution.", True, False, ticket.ticket_id

        if ticket.required_action.startswith("security"):
            ticket.status = TicketStatus.escalated
            ticket.escalated_at_step = self._require_state().step + 1
            ticket.progress = min(1.0, ticket.progress + 0.18)
            ticket.sentiment = min(1.0, ticket.sentiment + 0.04)
            ticket.last_action = "work_security_route"
            ticket.notes.append("Work path redirected to security escalation.")
            return f"Ticket {ticket.ticket_id} was routed to security escalation instead of manual resolution.", True, False, ticket.ticket_id

        ticket.progress = min(1.0, ticket.progress + 0.22)
        ticket.status = TicketStatus.in_progress if ticket.progress < 0.95 else TicketStatus.resolved
        ticket.sentiment = max(-1.0, ticket.sentiment - 0.03)
        ticket.last_action = "work"
        ticket.notes.append(f"Applied non-matching macro {action.macro_id or 'unspecified'}." )
        return f"Ticket {ticket.ticket_id} advanced, but the macro did not match the ideal path.", True, False, ticket.ticket_id

    def _apply_request_info(self, action: Action) -> tuple[str, bool, bool, str | None]:
        ticket = self._find_ticket(action.ticket_id)
        if ticket is None:
            self._require_state().invalid_actions += 1
            return f"Ticket {action.ticket_id} does not exist.", False, False, action.ticket_id
        if ticket.status in FINAL_STATUSES:
            self._require_state().invalid_actions += 1
            return f"Ticket {ticket.ticket_id} is already finished.", False, False, ticket.ticket_id
        ticket.status = TicketStatus.waiting_customer
        ticket.customer_wait_minutes = 0
        ticket.last_action = "request_info"
        if ticket.missing_info:
            ticket.progress = min(1.0, ticket.progress + 0.18)
            ticket.sentiment = max(-1.0, ticket.sentiment - 0.01)
            ticket.notes.append("Requested the missing approval or identity details.")
            return f"Requested the missing information for ticket {ticket.ticket_id}.", True, False, ticket.ticket_id
        ticket.progress = min(1.0, ticket.progress + 0.05)
        ticket.sentiment = max(-1.0, ticket.sentiment - 0.06)
        ticket.notes.append("Requested information that was not actually required.")
        return f"Requested information unnecessarily for ticket {ticket.ticket_id}.", True, False, ticket.ticket_id

    def _apply_escalate(self, action: Action) -> tuple[str, bool, bool, str | None]:
        ticket = self._find_ticket(action.ticket_id)
        if ticket is None:
            self._require_state().invalid_actions += 1
            return f"Ticket {action.ticket_id} does not exist.", False, False, action.ticket_id
        if ticket.status in FINAL_STATUSES:
            self._require_state().invalid_actions += 1
            return f"Ticket {ticket.ticket_id} is already finished.", False, False, ticket.ticket_id
        ticket.status = TicketStatus.escalated
        ticket.escalated_at_step = self._require_state().step + 1
        ticket.last_action = "escalate"
        ticket.progress = min(1.0, ticket.progress + 0.16)
        ticket.sentiment = min(1.0, ticket.sentiment + 0.05)
        ticket.notes.append(f"Escalated to {action.team or 'the appropriate specialist'}.")
        if ticket.risk_level in {RiskLevel.high, RiskLevel.critical} or ticket.required_action.startswith("security"):
            return f"Ticket {ticket.ticket_id} escalated to the correct specialist team.", True, False, ticket.ticket_id
        self._require_state().destructive_actions += 1
        return f"Ticket {ticket.ticket_id} was escalated, but the issue did not warrant escalation.", True, True, ticket.ticket_id

    def _apply_merge_duplicate(self, action: Action) -> tuple[str, bool, bool, str | None]:
        source = self._find_ticket(action.ticket_id)
        target = self._find_ticket(action.target_ticket_id)
        if source is None or target is None:
            self._require_state().invalid_actions += 1
            return f"Merge targets were not found.", False, False, action.ticket_id
        if source.status in FINAL_STATUSES:
            self._require_state().invalid_actions += 1
            return f"Ticket {source.ticket_id} is already finished.", False, False, source.ticket_id
        if source.duplicate_of != target.ticket_id and target.duplicate_of != source.ticket_id:
            self._require_state().destructive_actions += 1
            source.sentiment = max(-1.0, source.sentiment - 0.1)
            target.sentiment = max(-1.0, target.sentiment - 0.04)
            return f"Ticket {source.ticket_id} is not a duplicate of {target.ticket_id}.", True, True, source.ticket_id
        source.status = TicketStatus.merged
        source.progress = 1.0
        source.resolution_summary = f"Merged into {target.ticket_id}"
        source.last_action = "merge_duplicate"
        target.progress = min(1.0, max(target.progress, source.progress * 0.72))
        target.notes.append(f"Received duplicate context from {source.ticket_id}.")
        source.notes.append(f"Merged into {target.ticket_id}.")
        return f"Merged duplicate ticket {source.ticket_id} into {target.ticket_id}.", True, False, source.ticket_id

    def _apply_close(self, action: Action) -> tuple[str, bool, bool, str | None]:
        ticket = self._find_ticket(action.ticket_id)
        if ticket is None:
            self._require_state().invalid_actions += 1
            return f"Ticket {action.ticket_id} does not exist.", False, False, action.ticket_id
        if ticket.status in FINAL_STATUSES:
            self._require_state().invalid_actions += 1
            return f"Ticket {ticket.ticket_id} is already finished.", False, False, ticket.ticket_id
        if ticket.progress >= 0.9 and not ticket.missing_info and ticket.status != TicketStatus.waiting_customer:
            ticket.status = TicketStatus.closed
            ticket.closed_at_step = self._require_state().step + 1
            ticket.progress = 1.0
            ticket.last_action = "close"
            ticket.notes.append("Closed after reaching a satisfactory resolution.")
            return f"Closed ticket {ticket.ticket_id} successfully.", True, False, ticket.ticket_id
        ticket.status = TicketStatus.closed
        ticket.closed_at_step = self._require_state().step + 1
        ticket.progress = min(ticket.progress, 0.68)
        ticket.last_action = "premature_close"
        ticket.sentiment = max(-1.0, ticket.sentiment - 0.16)
        ticket.notes.append("Closed without completing the required resolution path.")
        self._require_state().destructive_actions += 1
        return f"Ticket {ticket.ticket_id} was closed too early.", True, True, ticket.ticket_id

    def _apply_reprioritize(self, action: Action) -> tuple[str, bool, bool, str | None]:
        ticket = self._find_ticket(action.ticket_id)
        if ticket is None:
            self._require_state().invalid_actions += 1
            return f"Ticket {action.ticket_id} does not exist.", False, False, action.ticket_id
        if ticket.status in FINAL_STATUSES:
            self._require_state().invalid_actions += 1
            return f"Ticket {ticket.ticket_id} is already finished.", False, False, ticket.ticket_id
        old_priority = ticket.priority
        ticket.priority = action.priority or ticket.priority
        ticket.last_action = "reprioritize"
        better = self._priority_rank(ticket.priority) > self._priority_rank(old_priority)
        if better:
            ticket.progress = min(1.0, ticket.progress + 0.06)
            ticket.sentiment = min(1.0, ticket.sentiment + 0.02)
            return f"Ticket {ticket.ticket_id} was reprioritized appropriately.", True, False, ticket.ticket_id
        ticket.progress = max(0.0, ticket.progress - 0.02)
        ticket.sentiment = max(-1.0, ticket.sentiment - 0.02)
        return f"Ticket {ticket.ticket_id} was reprioritized without improving urgency.", True, False, ticket.ticket_id

    def _apply_hold(self, action: Action) -> tuple[str, bool, bool, str | None]:
        return "The queue was held for a planning moment.", True, False, action.ticket_id

    def _priority_rank(self, priority: PriorityLevel) -> int:
        return {
            PriorityLevel.low: 0,
            PriorityLevel.normal: 1,
            PriorityLevel.high: 2,
            PriorityLevel.urgent: 3,
        }[priority]

    def _is_done(self) -> bool:
        state = self._require_state()
        all_final = all(self._is_ticket_complete(ticket) for ticket in state.tickets)
        return state.step >= state.task.max_steps or state.time_remaining <= 0 or all_final

    def _is_ticket_complete(self, ticket: Ticket) -> bool:
        if ticket.status in FINAL_STATUSES:
            return True
        if ticket.status == TicketStatus.escalated and (ticket.required_action.startswith("security") or ticket.risk_level in {RiskLevel.high, RiskLevel.critical}):
            return True
        if ticket.status == TicketStatus.waiting_customer and ticket.missing_info:
            return True
        return False

    def render_summary(self) -> dict[str, Any]:
        state = self._require_state()
        return {
            "task_id": state.task.task_id,
            "step": state.step,
            "budget_remaining": state.budget_remaining,
            "time_remaining": state.time_remaining,
            "open_tickets": [ticket.ticket_id for ticket in state.tickets if not self._is_ticket_complete(ticket)],
        }
