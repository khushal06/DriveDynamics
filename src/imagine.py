import os
import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt

from world_model import WorldModel


def extract_features(obs: np.ndarray) -> np.ndarray:
    obs = obs.astype(np.float32) / 255.0
    h = obs.shape[0]
    thirds = [obs[: h // 3], obs[h // 3 : 2 * h // 3], obs[2 * h // 3 :]]
    region_means = [r.mean(axis=(0, 1)) for r in thirds]
    overall_mean = obs.mean(axis=(0, 1))
    overall_std = obs.std(axis=(0, 1))
    return np.concatenate(region_means + [overall_mean, overall_std], axis=0)


def main(
    model_path: str = "models/world_model.pt",
    steps: int = 50,
    seed: int = 0,
) -> None:
    ckpt = torch.load(model_path, map_location="cpu")
    state_dim = ckpt["state_dim"]
    action_dim = ckpt["action_dim"]

    model = WorldModel(state_dim, action_dim)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    env = gym.make("CarRacing-v3", continuous=True)
    obs, info = env.reset(seed=seed)
    s = extract_features(obs).astype(np.float32)

    # Simple “policy”: random actions (you can replace later)
    rng = np.random.default_rng(seed)

    pred_rewards = []
    pred_done_probs = []

    s_t = torch.tensor(s).unsqueeze(0)

    for _ in range(steps):
        a = np.array(
            [rng.uniform(-1, 1), rng.uniform(0, 1), rng.uniform(0, 0.2)],
            dtype=np.float32,
        )
        a_t = torch.tensor(a).unsqueeze(0)

        with torch.no_grad():
            s_next, r_pred, done_logit = model(s_t, a_t)
            done_prob = torch.sigmoid(done_logit).item()

        pred_rewards.append(float(r_pred.item()))
        pred_done_probs.append(float(done_prob))

        s_t = s_next  # imagination step

        if done_prob > 0.5:
            break

    env.close()

    os.makedirs("results", exist_ok=True)

    plt.figure()
    plt.plot(pred_rewards)
    plt.title("Imagination Rollout: Predicted Reward")
    plt.xlabel("Step")
    plt.ylabel("Predicted reward")
    plt.savefig("results/imagination_reward.png", dpi=200)

    plt.figure()
    plt.plot(pred_done_probs)
    plt.title("Imagination Rollout: Predicted Done Probability")
    plt.xlabel("Step")
    plt.ylabel("P(done)")
    plt.savefig("results/imagination_done_prob.png", dpi=200)

    print("Saved results/imagination_reward.png and results/imagination_done_prob.png")


if __name__ == "__main__":
    main()
