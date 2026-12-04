"""벡터 환경: TFTEnv n개를 배치로 step. 끝난 env는 자동 reset.

공통 인터페이스 (DummyVecEnv, SubprocVecEnv):
  reset() -> (obs[n, OBS_DIM] float32, masks[n, ACTION_DIM] bool)
  step(actions[n]) -> (obs, masks, rewards[n] float32, dones[n] bool, infos: list[dict])
  close()
끝난 env의 obs/mask는 이미 다음 에피소드의 첫 관측이다. 그 env의 info에는
"placement", "episode_log", "terminal_obs"(종료 시점 관측)가 들어 있고, 나머지 info는 빈 dict.

시드: env i의 k번째 에피소드는 seed = base_seed + i + k * n_envs (env끼리 겹치지 않고 결정적).
"""
import multiprocessing as mp

import numpy as np

from tftrl.env import TFTEnv


class _AutoResetEnv:
    def __init__(self, env_kwargs: dict, first_seed: int, seed_stride: int):
        self.env = TFTEnv(**env_kwargs)
        self.next_seed = first_seed
        self.seed_stride = seed_stride

    def reset(self):
        obs, info = self.env.reset(seed=self.next_seed)
        self.next_seed += self.seed_stride
        return obs, info["action_mask"]

    def step(self, action: int):
        obs, reward, done, _, info = self.env.step(action)
        if not done:
            return obs, info["action_mask"], reward, False, {}
        terminal = {"placement": info["placement"], "episode_log": info["episode_log"], "terminal_obs": obs}
        obs, mask = self.reset()
        return obs, mask, reward, True, terminal


def _collate(results):
    obs, masks, rewards, dones, infos = zip(*results)
    return (np.stack(obs), np.stack(masks), np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=bool), list(infos))


class DummyVecEnv:
    """in-process 구현 (디버깅, n_envs=1)."""

    def __init__(self, n_envs: int = 1, env_kwargs: dict | None = None, base_seed: int = 0):
        self.n_envs = n_envs
        self.envs = [_AutoResetEnv(env_kwargs or {}, base_seed + i, n_envs) for i in range(n_envs)]

    def reset(self):
        obs, masks = zip(*(e.reset() for e in self.envs))
        return np.stack(obs), np.stack(masks)

    def step(self, actions):
        return _collate([e.step(int(a)) for e, a in zip(self.envs, actions)])

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _worker(remote, env_kwargs: dict, first_seed: int, seed_stride: int):
    env = _AutoResetEnv(env_kwargs, first_seed, seed_stride)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "close":
                break
            try:
                result = env.step(data) if cmd == "step" else env.reset()
            except Exception as e:  # 부모에서 같은 예외를 다시 던진다
                remote.send(("err", e))
            else:
                remote.send(("ok", result))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        remote.close()


class SubprocVecEnv:
    """env 하나당 프로세스 하나. multiprocessing "spawn" (Windows 호환).
    spawn 자식은 실행 스크립트를 다시 import하므로 호출 스크립트는 `if __name__ == "__main__":`
    가드가 필요하고, torch 같은 무거운 import는 가드 안(또는 함수 안)에 두는 편이 좋다."""

    def __init__(self, n_envs: int, env_kwargs: dict | None = None, base_seed: int = 0):
        self.n_envs = n_envs
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for i in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, env_kwargs or {}, base_seed + i, n_envs), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
        self.closed = False

    def _recv_all(self):
        msgs = [r.recv() for r in self.remotes]
        for status, payload in msgs:
            if status == "err":
                raise payload
        return [payload for _, payload in msgs]

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        obs, masks = zip(*self._recv_all())
        return np.stack(obs), np.stack(masks)

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", int(a)))
        return _collate(self._recv_all())

    def close(self):
        if self.closed:
            return
        self.closed = True
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        for r in self.remotes:
            r.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_vec_env(n_envs: int, env_kwargs: dict | None = None, base_seed: int = 0):
    """n_envs=1이면 DummyVecEnv, 아니면 SubprocVecEnv."""
    cls = DummyVecEnv if n_envs == 1 else SubprocVecEnv
    return cls(n_envs, env_kwargs, base_seed)
