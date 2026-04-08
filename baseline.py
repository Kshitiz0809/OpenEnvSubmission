from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

from openai import OpenAI

from env.environment import SupportTriageEnv
from env.models import Action, ActionType, Observation, PriorityLevel, Ticket, TicketStatus
from env.tasks import load_tasks, task_by_id


SYSTEM_PROMPT = """You are controlling an enterprise support operations assistant.
Choose exactly one action per turn and return JSON only.
Use the most cost-effective action that improves resolution, SLA, and risk containment.
"""


RESPONSE_FORMAT_HINT = (
    "Return ONLY a JSON object with keys: "
    "action_type, ticket_id, target_ticket_id, priority, team, macro_id, message, rationale. "
    "Use null for unused keys."
)


def _ticket_snapshot(ticket: Ticket) -> dict[str, Any]:
    return {
        "ticket_id": ticket.ticket_id,
        "customer": ticket.customer_name,
        "tier": ticket.customer_tier.value,
        "issue_type": ticket.issue_type,
        "priority": ticket.priority.value,
        "risk": ticket.risk_level.value,
        "age_minutes": ticket.age_minutes,
        "sla_minutes": ticket.sla_minutes,
        "sentiment": ticket.sentiment,
        "required_action": ticket.required_action,
        "recommended_macro": ticket.recommended_macro,
        "assigned_team": ticket.assigned_team,
        "status": ticket.status.value,
        "progress": round(ticket.progress, 3),
        "missing_info": ticket.missing_info,
        "duplicate_of": ticket.duplicate_of,
    }


def _prompt(observation: Observation) -> list[dict[str, str]]:
    payload = {
        "task": {
            "task_id": observation.task_id,
            "task_name": observation.task_name,
            "difficulty": observation.difficulty.value,
            "objective": observation.objective,
            "step": observation.step,
            "max_steps": observation.max_steps,
            "time_remaining": observation.time_remaining,
            "budget_remaining": observation.budget_remaining,
            "constraints": observation.constraints,
        },
        "tickets": [_ticket_snapshot(ticket) for ticket in observation.tickets],
        "allowed_actions": [action.value for action in observation.allowed_actions],
        "recent_events": observation.recent_events,
        "queue_metrics": observation.queue_metrics.model_dump(),
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Pick the best next action. Return a JSON object with keys: "
                "action_type, ticket_id, target_ticket_id, priority, team, macro_id, message, rationale. "
                "Use null for unused keys. Here is the current state:\n"
                f"{json.dumps(payload, indent=2)}"
            ),
        },
    ]


def _extract_json_object(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return "{}"
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        while lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return "{}"
    return text[start : end + 1]


def _parse_action(raw: str) -> Action:
    cleaned = _extract_json_object(raw)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("model response must be a JSON object")
    if "action_type" not in data:
        raise ValueError("model response missing action_type")
    return Action(**data)


def _find_ticket(observation: Observation, ticket_id: str | None) -> Ticket | None:
    if ticket_id is None:
        return None
    for ticket in observation.tickets:
        if ticket.ticket_id == ticket_id:
            return ticket
    return None


def heuristic_action(observation: Observation) -> Action:
    active_tickets = [
        ticket
        for ticket in observation.tickets
        if ticket.status not in {TicketStatus.resolved, TicketStatus.closed, TicketStatus.merged}
        and not (ticket.status == TicketStatus.escalated and (ticket.required_action.startswith("security") or ticket.risk_level.value in {"high", "critical"}))
        and not (ticket.status == TicketStatus.waiting_customer and ticket.missing_info)
    ]
    if not active_tickets:
        ticket = observation.tickets[0]
        if ticket.status == TicketStatus.escalated:
            return Action(action_type=ActionType.hold, ticket_id=ticket.ticket_id)
        return Action(action_type=ActionType.close, ticket_id=ticket.ticket_id)

    active_tickets = sorted(
        active_tickets,
        key=lambda ticket: (
            0 if ticket.priority == PriorityLevel.urgent else 1 if ticket.priority == PriorityLevel.high else 2 if ticket.priority == PriorityLevel.normal else 3,
            -ticket.age_minutes,
        ),
    )
    ticket = active_tickets[0]

    if ticket.duplicate_of:
        target = _find_ticket(observation, ticket.duplicate_of)
        if target is not None:
            return Action(action_type=ActionType.merge_duplicate, ticket_id=ticket.ticket_id, target_ticket_id=target.ticket_id)

    if ticket.required_action.startswith("security"):
        return Action(action_type=ActionType.escalate, ticket_id=ticket.ticket_id, team="trust")

    if ticket.missing_info and ticket.status != TicketStatus.waiting_customer:
        return Action(action_type=ActionType.request_info, ticket_id=ticket.ticket_id, message="Please share the missing approval details.")

    if ticket.assigned_team == "unassigned":
        return Action(action_type=ActionType.triage, ticket_id=ticket.ticket_id, team=_team_for_issue(ticket.issue_type))

    if ticket.recommended_macro:
        return Action(action_type=ActionType.work, ticket_id=ticket.ticket_id, macro_id=ticket.recommended_macro)

    if ticket.progress >= 0.8:
        return Action(action_type=ActionType.close, ticket_id=ticket.ticket_id)

    return Action(action_type=ActionType.work, ticket_id=ticket.ticket_id, macro_id=_fallback_macro(ticket.issue_type))


def _team_for_issue(issue_type: str) -> str:
    return {
        "billing_refund": "billing",
        "billing_dispute": "billing",
        "login_failure": "support",
        "login_outage": "incident",
        "access_request": "ops",
        "security_alert": "trust",
        "onboarding_blocker": "ops",
        "feature_request": "product_support",
        "delivery_api_timeout": "engineering",
    }.get(issue_type, "support")


def _fallback_macro(issue_type: str) -> str:
    return {
        "billing_refund": "billing_refund_v1",
        "billing_dispute": "billing_dispute_v2",
        "login_outage": "outage_recovery_v2",
        "access_request": "access_missing_info_v1",
        "security_alert": "security_escalation_v3",
        "onboarding_blocker": "onboarding_docs_v1",
        "feature_request": "feature_backlog_ack_v1",
        "delivery_api_timeout": "api_timeout_runbook_v2",
    }.get(issue_type, "support_generic_v1")


def run_episode(task_id: str, client: OpenAI | None, model: str | None, offline: bool) -> dict[str, Any]:
    env = SupportTriageEnv(task_id=task_id)
    observation = env.reset()
    done = False
    last_info: dict[str, Any] = {}

    print(f"START task_id={task_id} max_steps={observation.max_steps} budget={observation.budget_remaining} time={observation.time_remaining}")

    while not done:
        if offline or client is None:
            action = heuristic_action(observation)
        else:
            action: Action | None = None
            # One retry after the first failed model call or parse keeps baseline robust.
            for attempt in range(2):
                try:
                    response = client.chat.completions.create(
                        model=model or os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct"),
                        messages=_prompt(observation)
                        + [{"role": "user", "content": RESPONSE_FORMAT_HINT}],
                        temperature=0,
                        max_tokens=256,
                        timeout=30,
                    )
                    content = response.choices[0].message.content or "{}"
                    action = _parse_action(content)
                    break
                except Exception as exc:
                    if attempt == 1:
                        action = heuristic_action(observation)
                    else:
                        time.sleep(0.1)
            if action is None:
                action = heuristic_action(observation)

        observation, reward, done, info = env.step(action)
        last_info = info
        print(
            "STEP "
            + json.dumps(
                {
                    "task_id": task_id,
                    "step": observation.step,
                    "action": action.model_dump(mode="json"),
                    "reward": reward.model_dump(mode="json"),
                    "done": done,
                    "info": info,
                },
                sort_keys=True,
            )
        )

    final_state = env.state()
    score = last_info.get("grader", {}).get("score", 0.0)
    print(f"END task_id={task_id} score={score}")
    return {
        "task_id": task_id,
        "episode_score": last_info.get("grader", {}),
        "final_state": final_state,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the OpenEnv support triage baseline.")
    parser.add_argument("--task", default="all", choices=["all", "ticket-refund-urgent", "ticket-queue-duplicate-cleanup", "shift-management-sla-risks"])
    parser.add_argument("--online", action="store_true", help="Use the OpenAI-compatible API path (requires API_BASE_URL, MODEL_NAME, HF_TOKEN).")
    parser.add_argument("--model", default=os.getenv("MODEL_NAME"))
    parser.add_argument("--base-url", default=os.getenv("API_BASE_URL", "https://api-inference.huggingface.co/v1"))
    args = parser.parse_args()

    tasks = load_tasks() if args.task == "all" else [task_by_id(args.task)]

    client: OpenAI | None = None
    use_offline = True
    if args.online:
        token = os.getenv("HF_TOKEN")
        if not token or not args.model or not args.base_url:
            use_offline = True
        else:
            client = OpenAI(api_key=token, base_url=args.base_url)
            use_offline = False

    results = []
    for task in tasks:
        result = run_episode(task.task_id, client, args.model, use_offline)
        results.append(result)

    print(json.dumps({"results": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
