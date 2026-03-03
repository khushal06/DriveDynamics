import os
import gymnasium as gym
import numpy as np
from tqdm import tqdm


def extract_features(obs: np.ndarray) -> np.ndarray:
    """
    obs: (96,96,3) uint8
    Return compact features for MVP:
    - mean RGB in 3 regions: top, middle, bottom (road/horizon cues)
    - overall mean + std per channel
    """
    obs = obs.astype(np.float32) / 255.0
    h = obs.shape[0]
    thirds = [obs[: h // 3], obs[h // 3 : 2 * h // 3], obs[2 * h // 3 :]]
    region_means = [r.mean(axis=(0, 1)) for r in thirds]  # 3x3
    overall_mean = obs.mean(axis=(0, 1))
    overall_std = obs.std(axis=(0, 1))
    feat = np.concatenate(region_means + [overall_mean, overall_std], axis=0)  # 3*3 + 3 + 3 = 15
    return feat


def main(
    out_path: str = "data/rollouts.npz",
    episodes: int = 50,
    max_steps: int = 1000,
    seed: int = 42,
) -> None:
    os.makedirs("data", exist_ok=True)

    env = gym.make("CarRacing-v3", continuous=True)
    rng = np.random.default_rng(seed)

    obs_list, act_list, rew_list, next_obs_list, done_list = [], [], [], [], []

    for ep in tqdm(range(episodes), desc="Collecting episodes"):
        obs, info = env.reset(seed=seed + ep)
        s = extract_features(obs)

        for t in range(max_steps):
            # Random-but-reasonable action distribution for driving:
            # steering in [-1,1], gas in [0,1], brake in [0,1]
            steer = rng.uniform(-1, 1)
            gas = rng.uniform(0, 1) if rng.random() < 0.8 else 0.0
            brake = rng.uniform(0, 1) if rng.random() < 0.1 else 0.0
            a = np.array([steer, gas, brake], dtype=np.float32)

            next_obs, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated

            s2 = extract_features(next_obs)

            obs_list.append(s)
            act_list.append(a)
            rew_list.append([r])
            next_obs_list.append(s2)
            done_list.append([1.0 if done else 0.0])

            s = s2
            if done:
                break

    env.close()

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    act_arr = np.asarray(act_list, dtype=np.float32)
    rew_arr = np.asarray(rew_list, dtype=np.float32)
    next_obs_arr = np.asarray(next_obs_list, dtype=np.float32)
    done_arr = np.asarray(done_list, dtype=np.float32)

    np.savez_compressed(
        out_path,
        obs=obs_arr,
        actions=act_arr,
        rewards=rew_arr,
        next_obs=next_obs_arr,
        dones=done_arr,
    )
    print("Saved:", out_path)
    print("Shapes:", obs_arr.shape, act_arr.shape, rew_arr.shape, next_obs_arr.shape, done_arr.shape)


if __name__ == "__main__":
    main()
