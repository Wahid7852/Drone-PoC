import argparse
import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import classification_report, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Config:
    seed: int
    seq_len: int
    n_nodes: int
    in_channels: int
    n_normal: int
    n_attack: int
    hidden_channels: int
    kernel_size: int
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    decision_threshold: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _symmetrize_zero_diag(m: np.ndarray) -> np.ndarray:
    m = 0.5 * (m + np.transpose(m, (0, 2, 1)))
    diag = np.arange(m.shape[-1])
    m[:, diag, diag] = 0.0
    return m


def generate_fanet_sequences(
    *,
    rng: np.random.Generator,
    n: int,
    seq_len: int,
    n_nodes: int,
    attack: bool,
) -> np.ndarray:
    x = np.zeros((n, seq_len, 3, n_nodes, n_nodes), dtype=np.float32)

    for i in range(n):
        a = rng.uniform(0.2, 1.0, size=(n_nodes,))
        b = rng.uniform(0.2, 1.0, size=(n_nodes,))
        base = np.outer(a, b)
        base = base / (base.max() + 1e-6)
        base = base.astype(np.float32)

        throughput = np.zeros((seq_len, n_nodes, n_nodes), dtype=np.float32)
        delay = np.zeros((seq_len, n_nodes, n_nodes), dtype=np.float32)
        loss = np.zeros((seq_len, n_nodes, n_nodes), dtype=np.float32)

        drift = rng.normal(0.0, 0.01, size=(n_nodes, n_nodes)).astype(np.float32)
        for t in range(seq_len):
            noise = rng.normal(0.0, 0.03, size=(n_nodes, n_nodes)).astype(np.float32)
            m = np.clip(base + drift * t + noise, 0.0, 1.0)
            m = _symmetrize_zero_diag(m[None, ...])[0]
            throughput[t] = m
            delay[t] = np.clip(0.25 + 0.9 * (1.0 - m) + rng.normal(0.0, 0.03, size=(n_nodes, n_nodes)), 0.0, 2.0)
            delay[t] = _symmetrize_zero_diag(delay[t][None, ...])[0]
            loss[t] = np.clip(0.05 + 0.6 * (1.0 - m) + rng.normal(0.0, 0.03, size=(n_nodes, n_nodes)), 0.0, 1.0)
            loss[t] = _symmetrize_zero_diag(loss[t][None, ...])[0]

        if attack:
            t0 = int(rng.integers(low=seq_len // 4, high=seq_len - seq_len // 5))
            victim = int(rng.integers(low=0, high=n_nodes))
            attacker = int(rng.integers(low=0, high=n_nodes))
            while attacker == victim:
                attacker = int(rng.integers(low=0, high=n_nodes))

            jam_strength = float(rng.uniform(0.25, 0.65))
            wormhole_strength = float(rng.uniform(0.2, 0.7))

            throughput[t0:, victim, :] *= 1.0 - jam_strength
            throughput[t0:, :, victim] *= 1.0 - jam_strength
            delay[t0:, victim, :] += 0.35 + jam_strength
            delay[t0:, :, victim] += 0.35 + jam_strength
            loss[t0:, victim, :] = np.clip(loss[t0:, victim, :] + 0.35 + jam_strength, 0.0, 1.0)
            loss[t0:, :, victim] = np.clip(loss[t0:, :, victim] + 0.35 + jam_strength, 0.0, 1.0)

            t1 = min(seq_len - 1, t0 + int(rng.integers(low=2, high=max(3, seq_len // 4))))
            throughput[t1:, attacker, victim] = np.clip(throughput[t1:, attacker, victim] + wormhole_strength, 0.0, 1.0)
            throughput[t1:, victim, attacker] = np.clip(throughput[t1:, victim, attacker] + wormhole_strength, 0.0, 1.0)
            delay[t1:, attacker, victim] = np.clip(delay[t1:, attacker, victim] - 0.2 * wormhole_strength, 0.0, 2.0)
            delay[t1:, victim, attacker] = np.clip(delay[t1:, victim, attacker] - 0.2 * wormhole_strength, 0.0, 2.0)

            spike_t = int(rng.integers(low=t0, high=seq_len))
            edges = rng.choice(n_nodes * n_nodes, size=min(3, n_nodes), replace=False)
            for e in edges:
                r0 = int(e // n_nodes)
                c0 = int(e % n_nodes)
                if r0 == c0:
                    continue
                throughput[spike_t, r0, c0] = np.clip(throughput[spike_t, r0, c0] + 0.8, 0.0, 1.0)

            throughput = np.clip(throughput + rng.normal(0.0, 0.05, size=throughput.shape), 0.0, 1.0).astype(np.float32)
            delay = np.clip(delay + rng.normal(0.0, 0.06, size=delay.shape), 0.0, 2.0).astype(np.float32)
            loss = np.clip(loss + rng.normal(0.0, 0.06, size=loss.shape), 0.0, 1.0).astype(np.float32)

        x[i, :, 0] = throughput
        x[i, :, 1] = delay
        x[i, :, 2] = loss

    return x


class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, c = state
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTMClassifier(nn.Module):
    def __init__(self, *, in_channels: int, hidden_channels: int, kernel_size: int):
        super().__init__()
        self.cell = ConvLSTMCell(in_channels, hidden_channels, kernel_size)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        h_t = torch.zeros((b, self.cell.hidden_channels, h, w), device=x.device, dtype=x.dtype)
        c_t = torch.zeros((b, self.cell.hidden_channels, h, w), device=x.device, dtype=x.dtype)
        for i in range(t):
            h_t, c_t = self.cell(x[:, i], (h_t, c_t))
        logits = self.head(h_t).squeeze(-1)
        return logits


class LSTMVectorBaseline(nn.Module):
    def __init__(self, *, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        xf = x.reshape(b, t, c * h * w)
        out, _ = self.lstm(xf)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_y = []
    all_p = []
    total_loss = 0.0
    loss_fn = nn.BCEWithLogitsLoss()

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        total_loss += float(loss.item()) * xb.shape[0]
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_p.append(probs)
        all_y.append(yb.detach().cpu().numpy())

    y = np.concatenate(all_y, axis=0)
    p = np.concatenate(all_p, axis=0)
    pred = (p >= 0.5).astype(np.int64)

    metrics = {
        "loss": total_loss / max(1, y.shape[0]),
        "roc_auc": float(roc_auc_score(y_true=y, y_score=p)),
        "report": classification_report(y, pred, digits=4, output_dict=True, zero_division=0),
        "y": y,
        "p": p,
    }
    return metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    total = 0.0
    n = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * xb.shape[0]
        n += xb.shape[0]

    return total / max(1, n)


def split_indices(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(n)
    rng.shuffle(idx)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]
    return train_idx, val_idx, test_idx


def _hash_obj(obj: object) -> str:
    b = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def build_ledger(events: list[dict]) -> list[dict]:
    ledger: list[dict] = []
    prev = "0" * 64
    for idx, event in enumerate(events):
        block = {
            "index": idx,
            "timestamp": int(time.time()),
            "prev_hash": prev,
            "event": event,
        }
        h = _hash_obj(block)
        block["hash"] = h
        ledger.append(block)
        prev = h
    return ledger


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--n-nodes", type=int, default=8)
    parser.add_argument("--n-normal", type=int, default=900)
    parser.add_argument("--n-attack", type=int, default=900)
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--artifacts-dir", type=str, default=os.path.join("project", "artifacts"))
    args = parser.parse_args()

    cfg = Config(
        seed=args.seed,
        seq_len=args.seq_len,
        n_nodes=args.n_nodes,
        in_channels=3,
        n_normal=args.n_normal,
        n_attack=args.n_attack,
        hidden_channels=args.hidden_channels,
        kernel_size=args.kernel_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        decision_threshold=args.decision_threshold,
    )

    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    x0 = generate_fanet_sequences(rng=rng, n=cfg.n_normal, seq_len=cfg.seq_len, n_nodes=cfg.n_nodes, attack=False)
    x1 = generate_fanet_sequences(rng=rng, n=cfg.n_attack, seq_len=cfg.seq_len, n_nodes=cfg.n_nodes, attack=True)
    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([np.zeros((cfg.n_normal,), dtype=np.float32), np.ones((cfg.n_attack,), dtype=np.float32)])

    train_idx, val_idx, test_idx = split_indices(x.shape[0], rng)
    train_ds = SequenceDataset(x[train_idx], y[train_idx])
    val_ds = SequenceDataset(x[val_idx], y[val_idx])
    test_ds = SequenceDataset(x[test_idx], y[test_idx])

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clstm = ConvLSTMClassifier(in_channels=cfg.in_channels, hidden_channels=cfg.hidden_channels, kernel_size=cfg.kernel_size).to(
        device
    )
    lstm = LSTMVectorBaseline(
        input_size=cfg.in_channels * cfg.n_nodes * cfg.n_nodes,
        hidden_size=64,
        num_layers=1,
        dropout=0.0,
    ).to(device)

    models = {
        "clstm": clstm,
        "lstm": lstm,
    }

    best_states: dict[str, dict] = {}
    best_val_auc: dict[str, float] = {}

    for name, model in models.items():
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        best_val_auc[name] = -1.0
        best_states[name] = {}

        for epoch in range(1, cfg.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, opt, device)
            val_metrics = evaluate(model, val_loader, device)
            val_auc = float(val_metrics["roc_auc"])
            print(
                json.dumps(
                    {
                        "model": name,
                        "epoch": epoch,
                        "train_loss": round(train_loss, 6),
                        "val_loss": round(float(val_metrics["loss"]), 6),
                        "val_roc_auc": round(val_auc, 6),
                    },
                    ensure_ascii=False,
                )
            )

            if val_auc > best_val_auc[name]:
                best_val_auc[name] = val_auc
                best_states[name] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_states[name])

    test_metrics = {name: evaluate(model, test_loader, device) for name, model in models.items()}
    out = {}
    for name, m in test_metrics.items():
        report = m["report"]
        out[name] = {
            "device": str(device),
            "test_loss": float(m["loss"]),
            "test_roc_auc": float(m["roc_auc"]),
            "test_accuracy": float(report["accuracy"]),
            "test_precision_attack": float(report["1.0"]["precision"]),
            "test_recall_attack": float(report["1.0"]["recall"]),
            "test_f1_attack": float(report["1.0"]["f1-score"]),
        }

    out["delta_auc_clstm_minus_lstm"] = float(out["clstm"]["test_roc_auc"] - out["lstm"]["test_roc_auc"])
    print(json.dumps({"final": out}, ensure_ascii=False))

    probs = test_metrics["clstm"]["p"]
    labels = test_metrics["clstm"]["y"]
    flagged = np.where(probs >= cfg.decision_threshold)[0]
    events = []
    for idx in flagged[:60]:
        events.append(
            {
                "sample_id": int(idx),
                "predicted_prob_attack": float(probs[idx]),
                "true_label": int(labels[idx]),
                "type": "fanet_ids_alert",
            }
        )

    ledger = build_ledger(events)

    os.makedirs(args.artifacts_dir, exist_ok=True)
    torch.save({"model_state_dict": clstm.state_dict(), "config": asdict(cfg)}, os.path.join(args.artifacts_dir, "clstm_poc.pt"))
    with open(os.path.join(args.artifacts_dir, "clstm_poc_config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.artifacts_dir, "clstm_poc_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.artifacts_dir, "clstm_poc_ledger.json"), "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
