---
title: OpenEnv Support Env
emoji: "🤖"
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# OpenEnv Support Triage

A deterministic, production-style OpenEnv environment for enterprise support operations. The agent acts as a support ops coordinator handling a live queue of tickets, with SLAs, budget pressure, risk containment, and customer sentiment all competing at once.

## Why This Environment Matters

Enterprise support teams spend a large amount of effort on ticket triage, escalation, deduplication, and customer communication. This is a high-utility workflow because it sits at the boundary between customer experience, engineering interruption, and operating cost.

This environment fills a gap that many RL-style benchmarks miss:

- It models a real business process instead of a game.
- It requires sequential decision-making over a live queue.
- It rewards cost-aware choices, not just correctness.
- It has deterministic transitions and deterministic graders, making it suitable for reproducible evaluation.

The domain chosen here is customer support ticket resolution pipelines. It is intentionally realistic: ticket priority, customer tier, duplicate tickets, incomplete requests, escalation policy, SLA pressure, and budget consumption all affect the best action.

## Project Layout

- [env/environment.py](env/environment.py)
- [env/models.py](env/models.py)
- [env/tasks.py](env/tasks.py)
- [env/graders.py](env/graders.py)
- [openenv.yaml](openenv.yaml)
- [baseline.py](baseline.py)
- [app.py](app.py)
- [Dockerfile](Dockerfile)
- [requirements.txt](requirements.txt)

## OpenEnv Interface

The environment exposes the required OpenEnv methods:

- `reset() -> Observation`
- `step(action) -> (observation, reward, done, info)`
- `state() -> current state`

### Observation

The observation is a structured Pydantic model containing:

- task metadata
- current step and remaining horizon
- remaining budget and time
- allowed actions
- the live ticket queue
- queue-level metrics
- recent events and constraints

### Action

The action is a structured Pydantic model with deterministic semantics. Supported action types are:

- `triage`
- `work`
- `request_info`
- `escalate`
- `merge_duplicate`
- `close`
- `reprioritize`
- `hold`

### Reward

Reward is a dense float signal with incremental shaping:

- positive reward for moving tickets toward valid completion
- positive reward for correct routing, escalation, or deduplication
- penalties for invalid actions
- penalties for destructive actions such as premature closing
- penalties for looping on the same action repeatedly
- small step penalty to discourage idle behavior

The reward is derived from the change in a continuous utility function, so agents get signal throughout the episode rather than only at the end.

## Tasks

Exactly three tasks are included.

### Task 1: Easy

**VIP refund triage**

A single high-value billing ticket arrives after a failed renewal. The agent should route it correctly, apply the right macro, and close it without wasting budget.

Why it is easy:

- one primary ticket
- limited action space
- clear best path
- minimal ambiguity

### Task 2: Medium

**Duplicate queue cleanup**

A small queue contains a duplicate login issue, a premium outage ticket, and a missing-information access request. The agent must merge duplicates, prioritize the outage, and request information only where needed.

Why it is medium:

- multiple tickets compete for attention
- duplicate handling matters
- there is a real tradeoff between speed and cost
- one ticket is intentionally blocked on customer input

### Task 3: Hard

**Shift management under SLA pressure**

A longer support shift includes a critical security alert, a billing dispute, an onboarding blocker, a feature request duplicate, and an engineering timeout ticket. The agent must balance risk, SLA, budget, and long-horizon planning.

Why it is hard:

- long-horizon queue management
- conflicting objectives
- critical-risk ticket handling
- duplicate consolidation
- cost-aware prioritization

## Reward Design

The reward function is shaped around a continuous queue utility score.

It tracks:

- resolution progress
- SLA health
- sentiment recovery
- risk containment
- budget efficiency
- time efficiency

This makes the signal smoother than a terminal-only grader and better suited for learning agents. The environment also applies penalties for:

- invalid actions
- destructive actions
- repeated looping on the same ticket
- unnecessary holds

## Deterministic Graders

Each task has a deterministic grader in [env/graders.py](env/graders.py).

Scoring is always in `[0.0, 1.0]` and depends on the task shape:

- Task 1 emphasizes correct resolution, SLA, cost, and sentiment.
- Task 2 emphasizes duplicate handling, customer input handling, SLA, and cost.
- Task 3 emphasizes planning, critical risk handling, SLA, and cost efficiency.

Because the transitions are deterministic, the graders are reproducible.

## Baseline Inference Script

[baseline.py](baseline.py) supports two modes:

- API mode: uses an OpenAI-compatible client and reads credentials from `HF_TOKEN`
- offline mode: uses a deterministic heuristic policy for local smoke tests and reproducible reference scores

API mode can be configured with:

- `HF_TOKEN` required
- `HF_BASE_URL` optional, defaulting to Hugging Face's OpenAI-compatible inference endpoint
- `HF_MODEL` optional

Example:

```bash
python baseline.py --task all
```

Offline smoke test:

```bash
python baseline.py --offline
```

## Reference Baseline Scores

These were produced with the deterministic offline policy:

- Task 1, `ticket-refund-urgent`: `0.868000`
- Task 2, `ticket-queue-duplicate-cleanup`: `0.837988`
- Task 3, `shift-management-sla-risks`: `0.746782`

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the FastAPI entrypoint locally:

```bash
uvicorn app:app --host 0.0.0.0 --port 7860
```

Reset to a specific task and inspect state:

```bash
curl -X POST http://localhost:7860/reset/ticket-refund-urgent
curl http://localhost:7860/state
```

Step the environment:

```bash
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action_type":"triage","ticket_id":"E-101","team":"billing"}'
```

## Docker Usage

Build:

```bash
docker build -t openenv-support-triage .
```

Run:

```bash
docker run --rm -p 7860:7860 openenv-support-triage
```

## Hugging Face Spaces Compatibility

This project is container-ready for HF Spaces:

- `Dockerfile` exposes a FastAPI app on port `7860`
- `requirements.txt` contains the runtime dependencies
- `app.py` is the entrypoint for the container
- `openenv.yaml` includes the `openenv` tag and difficulty metadata

## Example Usage

Reset, step, and inspect the environment programmatically:

```python
from env.environment import SupportTriageEnv
from env.models import Action, ActionType

env = SupportTriageEnv(task_id="ticket-queue-duplicate-cleanup")
obs = env.reset()
obs, reward, done, info = env.step(
    Action(action_type=ActionType.merge_duplicate, ticket_id="M-201", target_ticket_id="M-202")
)
print(reward.value, done, info)
```

## Notes

- The environment is deterministic.
- The grader is deterministic.
- The baseline script is reproducible in offline mode.
- The domain is chosen to feel like a real enterprise workflow rather than a synthetic puzzle.
