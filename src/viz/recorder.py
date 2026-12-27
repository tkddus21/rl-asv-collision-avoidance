"""학습된 정책을 굴려 EpisodeRecord를 만든다.

evaluate.py와 같은 규칙(결정론적 정책, 같은 결말 판정)을 쓰되, 지표 대신 그리기에
필요한 전체 상태를 남긴다. 그래야 나중에 되감기·정책 비교·프레임 단위 분석이 가능하다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.algos import resolve_algo
from src.envs.discretize import DiscretizeActionWrapper
from src.utils import checkpoint_path, load_config, make_env, resolve_run
from src.viz.record import (BREAKDOWN_KEYS, EpisodeRecord, classify_outcome,
                            save_episode, write_index)

DEFAULT_GRID_N = 16


def _continuous_action(env, action) -> np.ndarray:
    """패널에 표시할 실제 러더·스로틀 명령.

    이산 설정에서 정책이 내는 것은 행동 인덱스(0~20)라 그대로 보여주면 의미가 없다.
    래퍼의 변환표를 통과시켜 연속값으로 되돌린다.

    **래퍼 사슬 전체를 뒤진다.** 바깥쪽만 보면 ActionRepeat이 위에 얹힌 순간
    이산화 래퍼를 못 찾아 행동 인덱스가 그대로 (1,) 배열로 기록된다 — 상태 패널의
    스로틀 표시가 IndexError로 죽는다.
    """
    node = env
    while isinstance(node, gym.Wrapper):
        if isinstance(node, DiscretizeActionWrapper):
            return np.asarray(node.action(action), dtype=np.float32)
        node = node.env
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    if a.size < 2:
        raise ValueError(
            f"연속 행동이 (러더, 스로틀) 2개여야 하는데 {a.size}개입니다: {action!r}. "
            "이산 설정이라면 DiscretizeActionWrapper가 사슬에 있어야 합니다."
        )
    return a[:2]


def _min_obstacle_distance(snapshot: dict[str, Any]) -> float:
    """출발 시점의 안전 여유. reset()의 info에는 이 값이 없어 스냅샷에서 계산한다.

    환경과 같은 규약(중심 간 거리)을 쓴다 — 타선박과 정적 위험물 중 가까운 쪽.
    """
    own = snapshot["own"][:2]
    dists = []
    tr = snapshot["traffic"]
    if len(tr):
        dists.append(float(np.min(np.linalg.norm(tr[:, :2] - own, axis=1))))
    hz = snapshot["hazards"]
    if len(hz):
        dists.append(float(np.min(np.linalg.norm(hz - own, axis=1))))
    return min(dists) if dists else float("inf")


def _unwrap_action_repeat(env):
    """행동 반복 래퍼가 있으면 (안쪽 env, 반복 수)를, 없으면 (env, 1)을 돌려준다.

    기록은 **환경 스텝 단위**로 남겨야 한다. 래퍼를 통해 그대로 기록하면 한 프레임이
    5스텝이 되어 항적이 성기게 남고, 다른 조건과 나란히 놓았을 때 해상도가 달라
    비교가 어긋난다. 그래서 안쪽 env를 직접 굴리며 매 스텝을 찍는다.
    행동을 k번 반복하는 것은 래퍼와 동일하므로 정책이 보는 관측은 달라지지 않는다.
    """
    from src.envs.control import ActionRepeatWrapper

    node = env
    while isinstance(node, gym.Wrapper):
        if isinstance(node, ActionRepeatWrapper):
            return node.env, node.repeat
        node = node.env
    return env, 1


def record_episode(model, env, episode_seed: int, *, grid_n: int = DEFAULT_GRID_N,
                   extra_meta: dict[str, Any] | None = None) -> EpisodeRecord:
    """에피소드 하나를 끝까지 굴리며 기록."""
    base = env.unwrapped
    discrete = isinstance(env.action_space, spaces.Discrete)
    # 필드는 update_interval_s마다만 바뀐다 — 그 주기로만 스냅샷을 뜬다
    field_every = max(1, int(round(base.ocean_field_cfg["update_interval_s"] / base.dt_s)))
    inner, repeat = _unwrap_action_repeat(env)

    obs, info = env.reset(seed=episode_seed)
    start_snapshot = base.state_snapshot()

    own, actions, rewards, breakdowns, traffic, min_dists = [], [], [], [], [], []
    field_step, f_current, f_wind, f_wave = [], [], [], []

    def snap_fields(at: int) -> None:
        fs = base.field_snapshot(grid_n)
        field_step.append(at)
        f_current.append(fs["current"])
        f_wind.append(fs["wind"])
        f_wave.append(fs["wave"])

    # 프레임 0 = 출발 순간 (행동을 취하기 전). 이것이 없으면 기록의 첫 점이 이미
    # 한 번 움직인 뒤라, 같은 시드라도 정책마다 시작점이 조금씩 달라 보인다.
    # 이 시뮬레이터는 정지 상태에서 출발하므로 '어떻게 가속하는가'가 진단의 핵심이다.
    own.append(start_snapshot["own"])
    traffic.append(start_snapshot["traffic"])
    actions.append(np.zeros(2, dtype=np.float32))       # 아직 행동 없음
    rewards.append(0.0)
    breakdowns.append([0.0] * len(BREAKDOWN_KEYS))
    min_dists.append(_min_obstacle_distance(start_snapshot))
    snap_fields(0)

    step = 0
    done = False
    truncated = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        cont = _continuous_action(env, action)
        for _ in range(repeat):                      # repeat=1이면 기존과 동일
            obs, reward, terminated, truncated, info = inner.step(
                int(action) if discrete else action)
            done = terminated or truncated
            step += 1

            if step % field_every == 0:
                snap_fields(step)

            snap = base.state_snapshot()
            own.append(snap["own"])
            traffic.append(snap["traffic"])
            actions.append(cont)
            rewards.append(reward)
            bd = info.get("reward_breakdown", {})
            breakdowns.append([bd.get(k, 0.0) for k in BREAKDOWN_KEYS])
            min_dists.append(info.get("min_obstacle_distance", np.inf))
            if done:
                break

    if not field_step:                       # 0스텝 에피소드 방어
        fs = base.field_snapshot(grid_n)
        field_step, f_current, f_wind, f_wave = [0], [fs["current"]], [fs["wind"]], [fs["wave"]]

    meta: dict[str, Any] = {
        "episode_seed": int(episode_seed),
        "world_size_m": float(base.world_size_m),
        "goal": start_snapshot["goal"].tolist(),
        "hazards": start_snapshot["hazards"].tolist(),
        "climate": start_snapshot["climate"],
        "goal_radius_m": float(base.goal_radius_m),
        "dt_s": float(base.dt_s),
        "outcome": classify_outcome(info, bool(truncated)),
        "steps": int(step),
        "total_reward": float(np.sum(rewards)),
        "breakdown_keys": list(BREAKDOWN_KEYS),
    }
    meta.update(extra_meta or {})

    # min_obstacle_distance는 장애물이 없으면 inf가 될 수 있다 — 그리기 전에 정리한다
    md = np.asarray(min_dists, dtype=np.float32)
    md[~np.isfinite(md)] = float(base.world_size_m)

    return EpisodeRecord(
        own=np.asarray(own, dtype=np.float32),
        action=np.asarray(actions, dtype=np.float32),
        reward=np.asarray(rewards, dtype=np.float32),
        breakdown=np.asarray(breakdowns, dtype=np.float32),
        traffic=np.asarray(traffic, dtype=np.float32),
        min_obstacle_distance=md,
        field_step=np.asarray(field_step, dtype=np.int32),
        field_current=np.asarray(f_current, dtype=np.float32),
        field_wind=np.asarray(f_wind, dtype=np.float32),
        field_wave=np.asarray(f_wave, dtype=np.float32),
        meta=meta,
    )


def record_episodes(config_path: str | Path, *, out_dir: str | Path,
                    episode_seeds: Iterable[int] | None = None,
                    n_episodes: int = 10, train_seed: int | None = None,
                    at_step: int | None = None, model_path: str | Path | None = None,
                    grid_n: int = DEFAULT_GRID_N,
                    progress: bool = True) -> Path:
    """설정 파일의 정책으로 여러 에피소드를 기록하고 폴더 경로를 돌려준다."""
    config = load_config(config_path)
    seed, run_name, default_model, _ = resolve_run(config, config_path, train_seed)

    if at_step is not None:
        default_model = checkpoint_path(default_model, at_step)
        run_name = f"{run_name}_at{at_step}"

    path = Path(model_path) if model_path is not None else default_model
    if not path.exists():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {path}\n"
            "--train-seed 값이 학습에 쓴 것과 같은지 확인하세요."
        )
    model = resolve_algo(config["algo"]).load(str(path), device="cpu")

    seeds: Sequence[int] = (list(episode_seeds) if episode_seeds is not None
                            else list(range(n_episodes)))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, ep_seed in enumerate(seeds):
        env = make_env(config.get("env", {}))
        rec = record_episode(model, env, ep_seed, grid_n=grid_n, extra_meta={
            "run_name": run_name, "algo": config["algo"], "config": str(config_path),
            "model_path": str(path), "train_seed": seed, "episode_index": i,
        })
        env.close()
        save_episode(out_dir / f"ep{i:03d}.npz", rec)
        # algo·run_name을 항목마다 넣어 두면 뷰어가 npz를 열지 않고도 실행 이름을 만든다
        entries.append({"ep": i, "file": f"ep{i:03d}.npz", "seed": int(ep_seed),
                        "outcome": rec.meta["outcome"], "steps": rec.meta["steps"],
                        "total_reward": round(rec.meta["total_reward"], 2),
                        "algo": config["algo"], "run_name": run_name})
        if progress:
            print(f"  ep{i:03d}  {rec.meta['outcome']:<5} {rec.meta['steps']:>5}스텝  "
                  f"보상 {rec.meta['total_reward']:+.1f}")

    write_index(out_dir, entries)
    if progress:
        print(f"기록 {len(entries)}개 저장: {out_dir}")
    return out_dir


def record_runs(config_paths: Sequence[str | Path], *, root: str | Path,
                n_episodes: int = 8, train_seed: int | None = None,
                at_step: int | None = None, grid_n: int = DEFAULT_GRID_N,
                rerecord: bool = False, progress: bool = True) -> list[Path]:
    """여러 설정을 **같은 에피소드 시드**로 기록하고 폴더 목록을 돌려준다.

    시드를 맞추는 것이 핵심이다. 에피소드 시드가 같으면 출발점·목표·위험물·타선박이
    모두 동일해지므로, 뷰어에서 알고리즘만 바꿔가며 **같은 상황에서 누가 어떻게 가는지**를
    직접 비교할 수 있다. 시드가 다르면 지도 자체가 달라져 비교가 무의미해진다.
    """
    from src.viz.record import INDEX_NAME, load_index

    seeds = list(range(n_episodes))
    root = Path(root)
    dirs: list[Path] = []
    for cfg_path in config_paths:
        config = load_config(cfg_path)
        _, run_name, _, _ = resolve_run(config, cfg_path, train_seed)
        if at_step is not None:
            run_name = f"{run_name}_at{at_step}"
        out_dir = root / run_name

        if not rerecord and (out_dir / INDEX_NAME).exists():
            # 시드가 다른 기록을 재사용하면 서로 다른 시나리오를 비교하게 된다.
            # 비교의 전제가 조용히 깨지는 지점이라 반드시 확인하고 넘어간다.
            existing = [e.get("seed") for e in load_index(out_dir)]
            if existing[:len(seeds)] == seeds:
                if progress:
                    print(f"[{run_name}] 기존 기록 사용 (시드 {seeds[0]}~{seeds[-1]} 일치)")
                dirs.append(out_dir)
                continue
            if progress:
                print(f"[{run_name}] 기존 기록의 시드가 다릅니다 ({existing[:len(seeds)]}) — 다시 기록합니다")

        if progress:
            print(f"[{run_name}] 기록 중 ({n_episodes} 에피소드, 시드 {seeds[0]}~{seeds[-1]})")
        dirs.append(record_episodes(cfg_path, out_dir=out_dir, episode_seeds=seeds,
                                    train_seed=train_seed, at_step=at_step,
                                    grid_n=grid_n, progress=progress))
    return dirs
