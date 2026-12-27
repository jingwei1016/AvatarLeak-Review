from __future__ import annotations

import numpy as np
import torch
import random
from geometry import POINTS
from sklearn.preprocessing import RobustScaler


POINT_STATISTICS = (
    "mean_abs",
    "std",
    "iqr",
    "vel_mean_abs",
    "vel_std",
    "acc_mean_abs",
    "zero_cross",
    "spec_low",
    "spec_mid",
    "spec_high",
    "spec_dom",
)
NODE_FEATURES = 2 * len(POINT_STATISTICS)


def adjacency() -> torch.Tensor:
    # Semantic order: five jaw/face points, four left-eye points, four
    # right-eye points, nose, and four mouth points.
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 5),
        (9, 10),
        (10, 11),
        (11, 12),
        (12, 9),
        (14, 15),
        (15, 16),
        (16, 17),
        (17, 14),
        (1, 5),
        (3, 11),
        (6, 13),
        (10, 13),
        (13, 15),
        (13, 17),
        (2, 17),
    ]
    graph = np.eye(18, dtype=np.float32)
    for left, right in edges:
        graph[left, right] = graph[right, left] = 1.0
    degree = np.maximum(graph.sum(1), 1.0)
    graph /= np.sqrt(degree[:, None] * degree[None, :])
    return torch.from_numpy(graph)


def common18_feature_indices(base_names: list[str]) -> np.ndarray:
    expected = [
        f"point:{point}:{coordinate}:{statistic}"
        for point in POINTS
        for coordinate in ("x", "y")
        for statistic in POINT_STATISTICS
    ]
    lookup = {name: index for index, name in enumerate(base_names)}
    missing = [name for name in expected if name not in lookup]
    if missing:
        raise RuntimeError(
            f"universal Base bank lacks {len(missing)} common-18 features; "
            f"first missing={missing[0]}"
        )
    indices = np.asarray([lookup[name] for name in expected], dtype=int)
    if len(set(indices.tolist())) != 18 * NODE_FEATURES:
        raise RuntimeError("common-18 point feature mapping is not one-to-one")
    return indices


def prepare_common18(base_values, indices, feature_indices) -> np.ndarray:
    selected = np.asarray(
        base_values[np.asarray(indices, dtype=int)][:, :, feature_indices],
        dtype=np.float32,
    )
    expected = len(indices) * selected.shape[1] * 18 * NODE_FEATURES
    if selected.size != expected:
        raise RuntimeError(f"unexpected common-18 tensor shape: {selected.shape}")
    return selected.reshape(len(selected), selected.shape[1], 18, NODE_FEATURES)


def robust_scale(train: np.ndarray, test: np.ndarray):
    """Fit one pooled, type-agnostic scaler using Session-1 only."""
    scaler = RobustScaler(quantile_range=(10, 90)).fit(train.reshape(-1, train.shape[-1]))
    output = tuple(
        np.clip(scaler.transform(array.reshape(-1, array.shape[-1])), -10, 10)
        .reshape(array.shape)
        .astype(np.float32)
        for array in (train, test)
    )
    return output, scaler


class CNNEncoder(torch.nn.Module):
    output_dim = 128

    def __init__(self):
        super().__init__()
        self.input = torch.nn.Linear(18 * NODE_FEATURES, 128)
        self.temporal = torch.nn.Sequential(
            torch.nn.Conv1d(128, 128, 3, padding=1),
            torch.nn.GELU(),
            torch.nn.Conv1d(128, 128, 3, padding=1),
            torch.nn.GELU(),
        )

    def forward(self, values):
        hidden = self.input(values.flatten(2)).transpose(1, 2)
        return self.temporal(hidden).mean(2)


class CNNLSTMEncoder(torch.nn.Module):
    output_dim = 128

    def __init__(self):
        super().__init__()
        self.input = torch.nn.Linear(18 * NODE_FEATURES, 96)
        self.conv = torch.nn.Conv1d(96, 96, 3, padding=1)
        self.lstm = torch.nn.LSTM(96, 64, batch_first=True, bidirectional=True)

    def forward(self, values):
        hidden = torch.nn.functional.gelu(self.input(values.flatten(2)))
        hidden = torch.nn.functional.gelu(self.conv(hidden.transpose(1, 2)).transpose(1, 2))
        return self.lstm(hidden)[0].mean(1)


class TransformerEncoder(torch.nn.Module):
    output_dim = 128

    def __init__(self):
        super().__init__()
        self.input = torch.nn.Linear(18 * NODE_FEATURES, 128)
        self.position = torch.nn.Parameter(torch.zeros(1, 12, 128))
        layer = torch.nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(layer, num_layers=2)
        self.norm = torch.nn.LayerNorm(128)

    def forward(self, values):
        hidden = self.input(values.flatten(2))
        hidden = hidden + self.position[:, : hidden.shape[1]]
        return self.norm(self.encoder(hidden)).mean(1)


class STGCNEncoder(torch.nn.Module):
    output_dim = 128

    def __init__(self):
        super().__init__()
        self.register_buffer("graph", adjacency())
        self.node1 = torch.nn.Linear(NODE_FEATURES, 64)
        self.node2 = torch.nn.Linear(64, 128)
        self.temporal = torch.nn.Sequential(
            torch.nn.Conv1d(128, 128, 3, padding=1),
            torch.nn.GELU(),
            torch.nn.Conv1d(128, 128, 3, padding=1),
            torch.nn.GELU(),
        )

    def forward(self, values):
        hidden = torch.nn.functional.gelu(self.node1(values))
        hidden = torch.einsum("vw,btwf->btvf", self.graph, hidden)
        hidden = torch.nn.functional.gelu(self.node2(hidden))
        hidden = torch.einsum("vw,btwf->btvf", self.graph, hidden)
        hidden = hidden.mean(2).transpose(1, 2)
        return self.temporal(hidden).mean(2)


def backbone_encoder(name: str):
    classes = {
        "stgcn": STGCNEncoder,
        "cnn": CNNEncoder,
        "cnn_lstm": CNNLSTMEncoder,
        "transformer": TransformerEncoder,
    }
    return classes[name]()


class BackboneClassifier(torch.nn.Module):
    def __init__(self, architecture: str, classes: int = 45):
        super().__init__()
        self.encoder = backbone_encoder(architecture)
        self.classifier = torch.nn.Sequential(
            torch.nn.LayerNorm(self.encoder.output_dim),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(self.encoder.output_dim, classes),
        )

    def forward(self, values):
        return self.classifier(self.encoder(values))


def seed_all(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def fit_backbone(
    architecture: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int,
    learning_rate: float,
):
    seed_all(seed, device)
    model = BackboneClassifier(architecture, 45).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(train_x),
            torch.from_numpy(train_y.astype(np.int64)),
        ),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    model.train()
    for _ in range(epochs):
        for values, labels in loader:
            values = values.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(values)
            loss = torch.nn.functional.cross_entropy(logits, labels, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()
    return model


def predict_backbone(model, values: np.ndarray, device: torch.device):
    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(values), 128):
            batch = torch.from_numpy(values[start : start + 128]).to(device)
            rows.append(model(batch).cpu().numpy())
    return np.concatenate(rows)


class TwoLevelHead(torch.nn.Module):
    def __init__(self, dimension: int, classes: int, kind: str):
        super().__init__()

        def branch():
            if kind == "linear":
                return torch.nn.Linear(dimension, classes)
            return torch.nn.Sequential(
                torch.nn.LayerNorm(dimension),
                torch.nn.Linear(dimension, 128),
                torch.nn.GELU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(128, classes),
            )

        self.source = branch()
        self.window = branch()


def train_head(train_rep, train_y, kind, learning_rate, epochs, seed, device):
    seed_all(seed, device)
    source, windows = train_rep
    classes = len(np.unique(train_y))
    model = TwoLevelHead(source.shape[1], classes, kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(source.astype(np.float32)),
            torch.from_numpy(windows.astype(np.float32)),
            torch.from_numpy(train_y.astype(np.int64)),
        ),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    generator = torch.Generator(device=device).manual_seed(seed + 1000)
    model.train()
    for _ in range(epochs):
        for source_batch, window_batch, labels in loader:
            source_batch = source_batch.to(device, non_blocking=True)
            window_batch = window_batch.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            source_logits = model.source(source_batch)
            chosen = torch.randint(
                0,
                window_batch.shape[1],
                (len(window_batch), 2),
                generator=generator,
                device=device,
            )
            selected = window_batch[
                torch.arange(len(window_batch), device=device)[:, None], chosen
            ].reshape(len(window_batch) * 2, -1)
            window_logits = model.window(selected)
            loss = torch.nn.functional.cross_entropy(
                source_logits, labels, label_smoothing=0.05
            ) + 0.5 * torch.nn.functional.cross_entropy(
                window_logits, labels.repeat_interleave(2), label_smoothing=0.05
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()
    return model


def row_z(score):
    return (score - score.mean(1, keepdims=True)) / (score.std(1, keepdims=True) + 1e-6)


def predict(model, representation, device):
    source, windows = representation
    source_parts, window_parts = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(source), 256):
            current_source = torch.from_numpy(
                source[start : start + 256].astype(np.float32)
            ).to(device)
            current_windows = torch.from_numpy(
                windows[start : start + 256].astype(np.float32)
            ).to(device)
            source_parts.append(model.source(current_source).cpu().numpy())
            window_parts.append(
                model.window(current_windows.reshape(-1, current_windows.shape[-1]))
                .reshape(len(current_windows), current_windows.shape[1], -1)
                .mean(1)
                .cpu()
                .numpy()
            )
    source_score = np.concatenate(source_parts)
    window_score = np.concatenate(window_parts)
    return (row_z(source_score) + 3.0 * row_z(window_score)) / 4.0
