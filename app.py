from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from env.environment import SupportTriageEnv
from env.models import Action
from env.tasks import load_tasks, task_by_id

app = FastAPI(title="OpenEnv Support Triage", version="1.0.0")
_env = SupportTriageEnv(task_id=load_tasks()[0].task_id)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "name": "OpenEnv Support Triage",
        "status": "ready",
        "task": _env.task.task_id,
        "description": "Deterministic enterprise support triage environment.",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/tasks")
def tasks() -> list[dict[str, Any]]:
    return [task.model_dump() for task in load_tasks()]


@app.post("/reset/{task_id}")
def reset_task(task_id: str) -> dict[str, Any]:
    try:
        task_by_id(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    global _env
    _env = SupportTriageEnv(task_id=task_id)
    observation = _env.reset()
    return observation.model_dump()


@app.get("/state")
def state() -> dict[str, Any]:
    return _env.state()


@app.post("/step")
def step(action: Action) -> dict[str, Any]:
    observation, reward, done, info = _env.step(action)
    return {
        "observation": observation.model_dump(),
        "reward": reward.model_dump(),
        "done": done,
        "info": info,
    }
