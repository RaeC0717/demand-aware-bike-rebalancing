"""Train vanilla and demand-aware DQN on resampled training days."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from bike_rebalancing.config import Config
from bike_rebalancing.constants import N_STEPS
from bike_rebalancing.dqn import DQNAgent, ReplayBuffer, epsilon_at
from bike_rebalancing.rollout import make_env, mean_daily_cost, run_episode
from bike_rebalancing.study import Study

ROOT = Path(__file__).resolve().parents[2]


def _repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def training_day_indices(seed: int, n_days: int, episodes: int) -> np.ndarray:
    """With-replacement day draws. A fresh generator keeps this sequence independent of network RNG."""
    return np.random.default_rng(seed).integers(0, n_days, size=episodes)


class GreedyPolicy:
    def __init__(self, agent: DQNAgent) -> None:
        self.agent = agent

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        return self.agent.greedy(obs, mask)


def _append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def train_dqn(
    study: Study,
    cfg: Config,
    model_name: str,
    seed: int,
    results_dir: Path,
    episodes: int | None = None,
    val_every: int | None = None,
    resume: bool = True,
    halt_after: int | None = None,
) -> dict:
    episodes = cfg.episodes if episodes is None else int(episodes)
    val_every = cfg.val_every if val_every is None else int(val_every)
    include_forecast = model_name == "demand_dqn"
    if model_name not in {"vanilla_dqn", "demand_dqn"}:
        raise ValueError(model_name)
    results_dir.mkdir(parents=True, exist_ok=True)
    model_dir = results_dir / "models"
    resume_dir = results_dir / "resume"
    model_dir.mkdir(parents=True, exist_ok=True)
    resume_dir.mkdir(parents=True, exist_ok=True)
    resume_path = resume_dir / f"{model_name}_seed{seed}.pt"
    best_path = model_dir / f"{model_name}_seed{seed}.pt"
    log_path = results_dir / "logs" / f"{model_name}_seed{seed}.csv"
    val_path = results_dir / "logs" / f"{model_name}_seed{seed}_val.csv"
    train_days = study.days["train"]
    val_days = study.days["val"]
    day_indices = training_day_indices(seed, len(train_days), episodes)
    total_steps = episodes * N_STEPS

    env = make_env(study, cfg, include_forecast=include_forecast)
    val_env = make_env(study, cfg, include_forecast=include_forecast)
    start_episode = 0
    agent: DQNAgent
    replay: ReplayBuffer
    explore_rng: np.random.Generator
    best_cost = float("inf")
    best_episode = None
    best_state = None
    env_steps = 0

    if resume and resume_path.exists():
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if checkpoint["model_name"] != model_name or int(checkpoint["seed"]) != int(seed):
            raise ValueError(f"Resume file {resume_path} does not match this run.")
        saved_days = np.asarray(checkpoint["day_indices"])
        if len(saved_days) > len(day_indices) or not np.array_equal(saved_days[: len(day_indices)], day_indices[: len(saved_days)]):
            raise ValueError("Training-day sequence in the resume file does not match the seed.")
        agent = DQNAgent(env.obs_dim, env.n_actions, cfg.hidden, cfg.lr, cfg.gamma, cfg.grad_clip)
        agent.net.load_state_dict(checkpoint["net"])
        agent.target.load_state_dict(checkpoint["target"])
        agent.opt.load_state_dict(checkpoint["optimizer"])
        agent.opt_steps = int(checkpoint["opt_steps"])
        replay = ReplayBuffer(cfg.replay_capacity, env.obs_dim, env.n_actions)
        replay.load_state_dict(checkpoint["replay"])
        explore_rng = np.random.default_rng()
        explore_rng.bit_generator.state = checkpoint["explore_rng"]
        random.setstate(checkpoint["py_rng"])
        np.random.set_state(checkpoint["np_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        start_episode = int(checkpoint["episode"])
        env_steps = int(checkpoint["env_steps"])
        best_cost = float(checkpoint["best_cost"])
        best_episode = checkpoint["best_episode"]
        best_state = checkpoint["best_state"]
    else:
        if log_path.exists():
            log_path.unlink()
        if val_path.exists():
            val_path.unlink()
        set_seed(seed)
        agent = DQNAgent(env.obs_dim, env.n_actions, cfg.hidden, cfg.lr, cfg.gamma, cfg.grad_clip)
        replay = ReplayBuffer(cfg.replay_capacity, env.obs_dim, env.n_actions)
        explore_rng = np.random.default_rng(seed)
        best_state = {key: value.detach().cpu().clone() for key, value in agent.net.state_dict().items()}
        index_path = results_dir / "day_indices" / f"seed{seed}.npy"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        if index_path.exists():
            existing = np.load(index_path)
            if not np.array_equal(existing, day_indices):
                raise ValueError(f"Saved day indices in {index_path} do not match seed {seed}.")
        else:
            np.save(index_path, day_indices)

    def save_resume(episode_done: int) -> None:
        torch.save(
            {
                "model_name": model_name,
                "seed": seed,
                "episodes": episodes,
                "episode": episode_done,
                "env_steps": env_steps,
                "opt_steps": agent.opt_steps,
                "net": agent.net.state_dict(),
                "target": agent.target.state_dict(),
                "optimizer": agent.opt.state_dict(),
                "replay": replay.state_dict(),
                "explore_rng": explore_rng.bit_generator.state,
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "best_cost": best_cost,
                "best_episode": best_episode,
                "best_state": best_state,
                "day_indices": day_indices,
                "include_forecast": include_forecast,
                "obs_dim": env.obs_dim,
            },
            resume_path,
        )

    def save_best() -> None:
        torch.save(
            {
                "model_name": model_name,
                "seed": seed,
                "episode": best_episode,
                "val_mean_daily_cost": best_cost,
                "state_dict": best_state,
                "obs_dim": env.obs_dim,
                "n_actions": env.n_actions,
                "include_forecast": include_forecast,
                "hidden": cfg.hidden,
            },
            best_path,
        )

    if start_episode >= episodes:
        if best_episode is None or best_state is None:
            raise RuntimeError(f"{resume_path} finished without a selected checkpoint.")
        save_best()
        result = {
            "model": model_name,
            "seed": seed,
            "episodes": episodes,
            "best_episode": best_episode,
            "best_val_mean_daily_cost": best_cost,
            "optimizer_steps": agent.opt_steps,
            "env_steps": env_steps,
            "weights": _repo_path(best_path),
            "include_forecast": include_forecast,
        }
        (results_dir / "logs").mkdir(parents=True, exist_ok=True)
        (results_dir / "logs" / f"{model_name}_seed{seed}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    greedy = GreedyPolicy(agent)
    for episode in range(start_episode, episodes):
        day = train_days[int(day_indices[episode])]
        obs, mask = env.reset(day)
        losses = []
        last_eps = None
        done = False
        while not done:
            last_eps = epsilon_at(env_steps, total_steps, cfg.eps_decay_frac, cfg.eps_start, cfg.eps_end)
            action = agent.act(obs, mask, last_eps, explore_rng)
            next_obs, reward, done, info, next_mask = env.step(action)
            replay.add(obs, action, reward, next_obs, done, next_mask)
            env_steps += 1
            if replay.size >= cfg.batch_size and env_steps >= cfg.warmup_steps and env_steps % cfg.update_every == 0:
                losses.append(agent.update(replay.sample(cfg.batch_size, explore_rng)))
                if agent.opt_steps % cfg.target_every == 0:
                    agent.sync_target()
            obs, mask = next_obs, next_mask
        summary = info["summary"]
        if not np.isfinite(summary["cost"]) or any(not np.isfinite(loss) for loss in losses):
            raise RuntimeError(f"Non-finite training signal at episode {episode + 1}.")
        val_cost = ""
        if (episode + 1) % val_every == 0 or episode + 1 == episodes:
            if (episode + 1) % val_every == 0:
                rows = [run_episode(val_env, val_day, greedy) for val_day in val_days]
                val_cost_value = mean_daily_cost(rows)
                val_cost = f"{val_cost_value:.10f}"
                selected = 0
                if val_cost_value < best_cost:
                    best_cost = val_cost_value
                    best_episode = episode + 1
                    best_state = {key: value.detach().cpu().clone() for key, value in agent.net.state_dict().items()}
                    selected = 1
                    save_best()
                _append_row(
                    val_path,
                    {
                        "model": model_name,
                        "seed": seed,
                        "episode": episode + 1,
                        "val_mean_daily_cost": val_cost_value,
                        "selected_running": selected,
                    },
                )
        _append_row(
            log_path,
            {
                "model": model_name,
                "seed": seed,
                "episode": episode + 1,
                "train_cost": summary["cost"],
                "train_unmet": summary["unmet"],
                "train_diversions": summary["diversions"],
                "train_moves": summary["moves"],
                "train_requests": summary["requests"],
                "mean_loss": float(np.mean(losses)) if losses else "",
                "epsilon": last_eps,
                "val_mean_daily_cost": val_cost,
            },
        )
        should_save = (episode + 1) % val_every == 0 or episode + 1 == episodes
        if halt_after is not None and episode + 1 >= halt_after:
            should_save = True
        if should_save:
            save_resume(episode + 1)
        if halt_after is not None and episode + 1 >= halt_after:
            return {
                "model": model_name,
                "seed": seed,
                "episodes": episodes,
                "halted_at": episode + 1,
                "optimizer_steps": agent.opt_steps,
                "env_steps": env_steps,
                "include_forecast": include_forecast,
            }

    if best_episode is None:
        raise RuntimeError("Training finished without a validation checkpoint.")
    save_best()
    result = {
        "model": model_name,
        "seed": seed,
        "episodes": episodes,
        "best_episode": best_episode,
        "best_val_mean_daily_cost": best_cost,
        "optimizer_steps": agent.opt_steps,
        "env_steps": env_steps,
        "weights": _repo_path(best_path),
        "include_forecast": include_forecast,
    }
    (results_dir / "logs" / f"{model_name}_seed{seed}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
