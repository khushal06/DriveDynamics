import os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.nn.functional as F
from tqdm import tqdm
from world_model import WorldModel


def main(
    data_path: str = "data/rollouts.npz",
    out_model: str = "models/world_model.pt",
    epochs: int = 15,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 42,
) -> None:
    os.makedirs("models", exist_ok=True)

    data = np.load(data_path)
    obs = torch.tensor(data["obs"], dtype=torch.float32)        # (N, 15)
    actions = torch.tensor(data["actions"], dtype=torch.float32)  # (N, 3)
    rewards = torch.tensor(data["rewards"], dtype=torch.float32)  # (N, 1)
    next_obs = torch.tensor(data["next_obs"], dtype=torch.float32)  # (N, 15)
    dones = torch.tensor(data["dones"], dtype=torch.float32)    # (N, 1)

    dataset = TensorDataset(obs, actions, rewards, next_obs, dones)

    torch.manual_seed(seed)
    n_total = len(dataset)
    n_val = int(0.1 * n_total)
    n_train = n_total - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    state_dim = obs.shape[1]
    action_dim = actions.shape[1]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WorldModel(state_dim, action_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_state_mse": [],
        "val_reward_mae": [],
        "val_done_acc": [],
    }

    for ep in range(1, epochs + 1):
        model.train()
        train_losses = []

        for s, a, r, s2, d in tqdm(train_loader, desc=f"Epoch {ep}/{epochs}", leave=False):
            s, a, r, s2, d = s.to(device), a.to(device), r.to(device), s2.to(device), d.to(device)

            pred_s2, pred_r, pred_done_logit = model(s, a)

            state_loss = F.mse_loss(pred_s2, s2)
            reward_loss = F.mse_loss(pred_r, r)
            done_loss = F.binary_cross_entropy_with_logits(pred_done_logit, d)

            loss = state_loss + 0.5 * reward_loss + 0.5 * done_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            train_losses.append(loss.item())

        # Validation
        model.eval()
        val_losses, state_mses, reward_maes, done_accs = [], [], [], []
        with torch.no_grad():
            for s, a, r, s2, d in val_loader:
                s, a, r, s2, d = s.to(device), a.to(device), r.to(device), s2.to(device), d.to(device)
                pred_s2, pred_r, pred_done_logit = model(s, a)

                state_mse = F.mse_loss(pred_s2, s2).item()
                reward_mae = F.l1_loss(pred_r, r).item()
                done_pred = (torch.sigmoid(pred_done_logit) > 0.5).float()
                done_acc = (done_pred == d).float().mean().item()

                state_loss = F.mse_loss(pred_s2, s2)
                reward_loss = F.mse_loss(pred_r, r)
                done_loss = F.binary_cross_entropy_with_logits(pred_done_logit, d)
                loss = (state_loss + 0.5 * reward_loss + 0.5 * done_loss).item()

                val_losses.append(loss)
                state_mses.append(state_mse)
                reward_maes.append(reward_mae)
                done_accs.append(done_acc)

        history["train_loss"].append(float(np.mean(train_losses)))
        history["val_loss"].append(float(np.mean(val_losses)))
        history["val_state_mse"].append(float(np.mean(state_mses)))
        history["val_reward_mae"].append(float(np.mean(reward_maes)))
        history["val_done_acc"].append(float(np.mean(done_accs)))

        print(
            f"Epoch {ep}: "
            f"train_loss={history['train_loss'][-1]:.4f} "
            f"val_loss={history['val_loss'][-1]:.4f} "
            f"state_mse={history['val_state_mse'][-1]:.4f} "
            f"reward_mae={history['val_reward_mae'][-1]:.4f} "
            f"done_acc={history['val_done_acc'][-1]:.4f}"
        )

    torch.save(
        {
            "model_state": model.state_dict(),
            "state_dim": state_dim,
            "action_dim": action_dim,
            "history": history,
        },
        out_model,
    )
    print("Saved model:", out_model)

    os.makedirs("results", exist_ok=True)
    np.save("results/history.npy", history, allow_pickle=True)
    print("Saved results/history.npy")


if __name__ == "__main__":
    main()