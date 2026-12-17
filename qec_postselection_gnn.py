"""
Distance-5 Spatiotemporal GNN-Based Post-selection
for Rotated Surface-Code Memory.

Stim + PyMatching + PyTorch GNN

The GNN predicts PyMatching logical failures and ranks shots
for post-selection. It is not a standalone QEC decoder.
"""

import os
import json
import random
import warnings

import numpy as np
import matplotlib.pyplot as plt
import stim
import pymatching
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
     precision_recall_curve,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
DISTANCE = 5
ROUNDS = 3
NOISE = 0.003
N_SHOTS = 20_000

EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

HIDDEN_DIM = 64
K_NEIGHBORS = 4

MIN_RETENTION = 0.50
N_THRESHOLDS = 199

OUTPUT_DIR = "d5_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "qec_postselection_gnn_d5.pth"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)
print("Distance:", DISTANCE)
print("Rounds:", ROUNDS)
print("Noise:", NOISE)
print("Shots:", N_SHOTS)


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def save_figure(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def safe_auc(y_true, scores, metric="roc"):

    if len(np.unique(y_true)) < 2:
        return float("nan")

    if metric == "roc":
        return float(
            roc_auc_score(y_true, scores)
        )

    return float(
        average_precision_score(y_true, scores)
    )


def evaluate_selection(y_true, risks, threshold):

    accepted = risks < threshold

    n_accepted = int(accepted.sum())

    retention = (
        float(accepted.mean())
        if len(accepted)
        else 0.0
    )

    conditional_ler = (
        float(y_true[accepted].mean())
        if n_accepted > 0
        else float("nan")
    )

    return {
        "threshold": float(threshold),
        "accepted": n_accepted,
        "rejected": int(len(y_true) - n_accepted),
        "retention": retention,
        "rejection": 1.0 - retention,
        "conditional_ler": conditional_ler,
    }


# ============================================================
# 3. GENERATE ROTATED SURFACE CODE
# ============================================================

print("\nGenerating quantum circuit...")

circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z",
    distance=DISTANCE,
    rounds=ROUNDS,
    after_clifford_depolarization=NOISE,
    after_reset_flip_probability=NOISE,
    before_measure_flip_probability=NOISE,
    before_round_data_depolarization=NOISE,
)
print("Number of qubits:", circuit.num_qubits)
print("Number of detectors:", circuit.num_detectors)
print("Circuit generated successfully.")
print("Qubits:", circuit.num_qubits)
print("Detectors:", circuit.num_detectors)
print("Observables:", circuit.num_observables)

# Save circuit text

circuit_text_path = os.path.join(
    OUTPUT_DIR,
    "d5_quantum_circuit.stim"
)

with open(circuit_text_path, "w", encoding="utf-8") as f:
    f.write(str(circuit))

# Save circuit diagram

circuit_svg_path = os.path.join(
    OUTPUT_DIR,
    "d5_quantum_circuit.svg"
)

try:

    diagram = circuit.diagram("timeline-svg")

    with open(circuit_svg_path, "w", encoding="utf-8") as f:
        f.write(str(diagram))

    print("Circuit SVG saved.")

    try:

        import cairosvg

        cairosvg.svg2png(
            url=circuit_svg_path,
            write_to=os.path.join(
                OUTPUT_DIR,
                "d5_quantum_circuit.png"
            )
        )

    except ImportError:

        print("Install CairoSVG for PNG conversion.")

except Exception as exc:

    warnings.warn(
        f"Circuit diagram generation failed: {exc}"
    )


# ============================================================
# 4. GENERATE SYNDROME DATASET
# ============================================================

print("\nGenerating syndrome dataset...")

sampler = circuit.compile_detector_sampler()

detector_data, observable_data = sampler.sample(
    shots=N_SHOTS,
    separate_observables=True
)

detector_data = detector_data.astype(np.float32)

observable_data = observable_data.astype(np.uint8)

if observable_data.ndim == 1:
    observable_data = observable_data[:, None]

print("Detector data:", detector_data.shape)
print("Observable data:", observable_data.shape)


# ============================================================
# 5. PYMATCHING DECODER
# ============================================================

print("\nBuilding PyMatching decoder...")

dem = circuit.detector_error_model(
    decompose_errors=True
)

matching = pymatching.Matching.from_detector_error_model(
    dem
)

predicted_observables = matching.decode_batch(
    detector_data
)

predicted_observables = np.asarray(
    predicted_observables,
    dtype=np.uint8
)

if predicted_observables.ndim == 1:
    predicted_observables = predicted_observables[:, None]

if predicted_observables.shape != observable_data.shape:
    raise RuntimeError(
        "Predicted and actual observable shapes do not match."
    )

# Logical failure labels

labels = np.logical_xor(
    predicted_observables,
    observable_data
).any(axis=1).astype(np.float32)

baseline_ler = float(labels.mean())

print("Logical failures:", int(labels.sum()))

print("Baseline LER:", baseline_ler)

if labels.sum() == 0 or labels.sum() == len(labels):
    raise RuntimeError(
        "Only one class was generated. Increase shots or adjust noise."
    )


# ============================================================
# 6. SPATIOTEMPORAL DETECTOR GRAPH
# ============================================================

print("\nBuilding spatiotemporal graph...")

coords = circuit.get_detector_coordinates()

n_detectors = circuit.num_detectors

# Keep x, y and time coordinates

coord_matrix = np.zeros(
    (n_detectors, 3),
    dtype=np.float32
)

for detector_id in range(n_detectors):

    c = list(coords.get(detector_id, []))

    for dim in range(min(3, len(c))):

        coord_matrix[detector_id, dim] = float(c[dim])

# Normalize coordinates

coord_min = coord_matrix.min(axis=0)

coord_max = coord_matrix.max(axis=0)

coord_range = coord_max - coord_min

coord_range[coord_range == 0] = 1.0

normalized_coords = (
    coord_matrix - coord_min
) / coord_range

# KNN graph using spatial and temporal information

diff = (
    normalized_coords[:, None, :]
    - normalized_coords[None, :, :]
)

distances = np.sqrt(
    np.sum(diff * diff, axis=2)
)

np.fill_diagonal(distances, np.inf)

adjacency = np.zeros(
    (n_detectors, n_detectors),
    dtype=np.float32
)

k = min(
    K_NEIGHBORS,
    n_detectors - 1
)

for i in range(n_detectors):

    neighbors = np.argsort(distances[i])[:k]

    adjacency[i, neighbors] = 1.0

# Symmetric graph

adjacency = np.maximum(
    adjacency,
    adjacency.T
)

# Self loops

adjacency += np.eye(
    n_detectors,
    dtype=np.float32
)

# Symmetric normalization

degree = adjacency.sum(axis=1)

degree_inv_sqrt = np.power(
    degree,
    -0.5
)

degree_inv_sqrt[
    ~np.isfinite(degree_inv_sqrt)
] = 0.0

adjacency_norm = (
    degree_inv_sqrt[:, None]
    * adjacency
    * degree_inv_sqrt[None, :]
).astype(np.float32)

# Node features:
# detector event + x + y + time

coordinate_features = np.broadcast_to(
    normalized_coords[None, :, :],
    (N_SHOTS, n_detectors, 3)
).copy()

node_features = np.concatenate(
    [
        detector_data[:, :, None],
        coordinate_features
    ],
    axis=2
).astype(np.float32)

print("Node features:", node_features.shape)
print("Adjacency:", adjacency_norm.shape)


# ============================================================
# 7. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\nSplitting dataset...")

indices = np.arange(N_SHOTS)

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=SEED,
    stratify=labels[temp_idx]
)

print("Training:", len(train_idx))
print("Validation:", len(val_idx))
print("Testing:", len(test_idx))

X = torch.from_numpy(node_features)

Y = torch.from_numpy(
    labels.astype(np.float32)
)

A = torch.from_numpy(adjacency_norm)

A = A.to(DEVICE)


# ============================================================
# 8. GRAPH CONVOLUTION
# ============================================================

class GraphConv(nn.Module):

    def __init__(self, in_features, out_features):

        super().__init__()

        self.linear = nn.Linear(
            in_features,
            out_features
        )

    def forward(self, x, adjacency_matrix):

        aggregated = torch.einsum(
            "ij,bjf->bif",
            adjacency_matrix,
            x
        )

        return self.linear(aggregated)


# ============================================================
# 9. SPATIOTEMPORAL GNN
# ============================================================

class SpatiotemporalPostSelectionGCN(nn.Module):

    def __init__(
        self,
        input_dim=4,
        hidden_dim=64,
        dropout=0.2
    ):

        super().__init__()

        self.gc1 = GraphConv(
            input_dim,
            hidden_dim
        )

        self.gc2 = GraphConv(
            hidden_dim,
            hidden_dim
        )

        self.gc3 = GraphConv(
            hidden_dim,
            hidden_dim
        )

        self.norm1 = nn.LayerNorm(hidden_dim)

        self.norm2 = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, adjacency_matrix):

        x = F.relu(
            self.norm1(
                self.gc1(x, adjacency_matrix)
            )
        )

        x = self.dropout(x)

        residual = x

        x = F.relu(
            self.norm2(
                self.gc2(x, adjacency_matrix)
            )
        )

        x = self.dropout(
            x + residual
        )

        x = F.relu(
            self.gc3(x, adjacency_matrix)
        )

        # Mean pooling

        mean_pool = x.mean(dim=1)

        # Max pooling

        max_pool = x.max(dim=1).values

        graph_embedding = torch.cat(
            [mean_pool, max_pool],
            dim=1
        )

        return self.classifier(
            graph_embedding
        ).squeeze(-1)


model = SpatiotemporalPostSelectionGCN(
    input_dim=4,
    hidden_dim=HIDDEN_DIM
).to(DEVICE)


# ============================================================
# 10. LOSS AND OPTIMIZER
# ============================================================

n_positive = int(
    labels[train_idx].sum()
)

n_negative = (
    len(train_idx) - n_positive
)

if n_positive == 0:
    raise RuntimeError(
        "No logical failures in training data."
    )

pos_weight = torch.tensor(
    [np.sqrt(n_negative / max(n_positive, 1))],
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# 11. VALIDATION LOSS
# ============================================================

def evaluate_loss(index_array):

    model.eval()

    total_loss = 0.0

    total_count = 0

    with torch.no_grad():

        for start in range(
            0,
            len(index_array),
            BATCH_SIZE
        ):

            batch_indices = index_array[
                start:start + BATCH_SIZE
            ]

            batch_x = X[
                batch_indices
            ].to(DEVICE)

            batch_y = Y[
                batch_indices
            ].to(DEVICE)

            logits = model(batch_x, A)

            loss = criterion(
                logits,
                batch_y
            )

            count = len(batch_indices)

            total_loss += (
                loss.item() * count
            )

            total_count += count

    return total_loss / max(total_count, 1)



# ============================================================
# 12. TRAINING WITH ADAPTIVE LEARNING RATE
# ============================================================

print("\nStarting GNN training...")

training_losses = []
validation_losses = []

best_val_loss = float("inf")
best_state = None

patience = 7
epochs_without_improvement = 0

# Reduce learning rate when validation loss stops improving
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2,
    min_lr=1e-5
)

for epoch in range(EPOCHS):

    model.train()

    shuffled = np.random.permutation(train_idx)

    total_loss = 0.0
    total_count = 0

    for start in range(0, len(shuffled), BATCH_SIZE):

        batch_indices = shuffled[
            start:start + BATCH_SIZE
        ]

        batch_x = X[batch_indices].to(DEVICE)
        batch_y = Y[batch_indices].to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(batch_x, A)

        loss = criterion(logits, batch_y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        count = len(batch_indices)

        total_loss += loss.item() * count
        total_count += count

    train_loss = total_loss / max(total_count, 1)

    val_loss = evaluate_loss(val_idx)

    # Adjust learning rate based on validation loss
    scheduler.step(val_loss)

    training_losses.append(train_loss)
    validation_losses.append(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Train loss: {train_loss:.6f} "
        f"- Val loss: {val_loss:.6f} "
        f"- LR: {current_lr:.6f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:

        print("Early stopping.")

        break

if best_state is not None:

    model.load_state_dict(best_state)

print("\nTraining completed.")
print(f"Best validation loss: {best_val_loss:.6f}")

# ============================================================
# 13. TRAINING LOSS GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    training_losses,
    label="Training loss"
)

plt.plot(
    validation_losses,
    label="Validation loss"
)

plt.xlabel("Epoch")

plt.ylabel("BCE Loss")

plt.title("Spatiotemporal GNN Training")

plt.grid(True, alpha=0.3)

plt.legend()

save_figure(
    os.path.join(
        OUTPUT_DIR,
        "d5_training_loss.png"
    )
)



# ============================================================
# 14. PREDICTION
# ============================================================

def predict_probabilities(index_array):

    model.eval()

    outputs = []

    with torch.no_grad():

        for start in range(
            0,
            len(index_array),
            BATCH_SIZE
        ):

            batch_indices = index_array[
                start:start + BATCH_SIZE
            ]

            batch_x = X[
                batch_indices
            ].to(DEVICE)

            logits = model(
                batch_x,
                A
            )

            outputs.append(
                torch.sigmoid(
                    logits
                ).cpu().numpy()
            )

    if not outputs:

        return np.array([])

    return np.concatenate(
        outputs
    ).astype(np.float32)


val_prob = predict_probabilities(
    val_idx
)

test_prob = predict_probabilities(
    test_idx
)

y_val = labels[val_idx].astype(np.uint8)

y_test = labels[test_idx].astype(np.uint8)


# ------------------------------------------------------------
# Prediction Probability Analysis
# ------------------------------------------------------------

print("\n--- Prediction Probability Analysis ---")

print("\nValidation:")
print(f"Mean risk: {val_prob.mean():.6f}")
print(f"Minimum risk: {val_prob.min():.6f}")
print(f"Maximum risk: {val_prob.max():.6f}")

print("\nTest:")
print(f"Mean risk: {test_prob.mean():.6f}")
print(f"Minimum risk: {test_prob.min():.6f}")
print(f"Maximum risk: {test_prob.max():.6f}")

failure_probs = test_prob[y_test == 1]
success_probs = test_prob[y_test == 0]

print("\nRisk comparison:")

if len(failure_probs) > 0:
    print(f"Mean failure risk: {failure_probs.mean():.6f}")
    print(f"Mean success risk: {success_probs.mean():.6f}")
else:
    print("No failures found in the test set.")

# ============================================================
# 15. THRESHOLD SELECTION
# ============================================================

print("\nSelecting threshold using validation data...")

candidate_thresholds = np.quantile(
    val_prob,
    np.linspace(0.5, 1.0, 199)
)


best_threshold = None

best_val_ler = float("inf")

best_val_retention = 0.0

for threshold in candidate_thresholds:

    metrics = evaluate_selection(
        y_val,
        val_prob,
        threshold
    )

    if metrics["retention"] < MIN_RETENTION:
        continue

    if metrics["accepted"] == 0:
        continue

    candidate_ler = metrics["conditional_ler"]

    if (
        candidate_ler < best_val_ler
        or (
            np.isclose(
                candidate_ler,
                best_val_ler
            )
            and metrics["retention"] > best_val_retention
        )
    ):

        best_val_ler = candidate_ler

        best_val_retention = metrics["retention"]

        best_threshold = float(threshold)

if best_threshold is None:

    warnings.warn(
        "No threshold met the minimum retention constraint. "
        "Accepting all shots."
    )

    best_threshold = 1.0

    validation_metrics = evaluate_selection(
        y_val,
        val_prob,
        best_threshold
    )

    best_val_ler = validation_metrics["conditional_ler"]

    best_val_retention = validation_metrics["retention"]

print("Selected threshold:", best_threshold)

print("Validation retention:", best_val_retention)

print("Validation conditional LER:", best_val_ler)


# ============================================================
# 16. CLASSIFICATION METRICS
# ============================================================

print("\nSelecting classification threshold using validation data...")

# Find the best F1 threshold using validation predictions only

p, r, thresholds = precision_recall_curve(
    y_val,
    val_prob
)

f1_scores = (
    2 * p * r /
    (p + r + 1e-12)
)

best_f1_idx = np.argmax(f1_scores[:-1])

best_f1_threshold = float(
    thresholds[best_f1_idx]
)

print(
    "Best F1 threshold:",
    best_f1_threshold
)

# Apply the selected threshold to test predictions

test_pred_f1 = (
    test_prob >= best_f1_threshold
).astype(np.uint8)


# Calculate classification metrics

classification_metrics = {

    "accuracy": float(
        accuracy_score(
            y_test,
            test_pred_f1
        )
    ),

    "precision": float(
        precision_score(
            y_test,
            test_pred_f1,
            zero_division=0
        )
    ),

    "recall": float(
        recall_score(
            y_test,
            test_pred_f1,
            zero_division=0
        )
    ),

    "f1": float(
        f1_score(
            y_test,
            test_pred_f1,
            zero_division=0
        )
    ),

    "roc_auc": safe_auc(
        y_test,
        test_prob,
        metric="roc"
    ),

    "pr_auc": safe_auc(
        y_test,
        test_prob,
        metric="pr"
    )
}


# Display classification metrics

print("\nClassification metrics:")

for name, value in classification_metrics.items():

    print(
        f"{name}: {value:.6f}"
    )

# ============================================================
# 17. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    test_pred_f1,
    labels=[0, 1]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Decoder success",
        "Decoder failure"
    ]
)

fig, ax = plt.subplots(figsize=(7, 6))

disp.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False,
    values_format="d"
)

ax.set_title(
    f"Test Confusion Matrix (Threshold = {best_f1_threshold:.4f})"
)

ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")

save_figure(
    os.path.join(
        OUTPUT_DIR,
        "d5_confusion_matrix.png"
    )
)

# ============================================================
# 18. CLASSIFICATION METRICS GRAPH
# ============================================================

metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1"
]

metric_values = [
    classification_metrics["accuracy"],
    classification_metrics["precision"],
    classification_metrics["recall"],
    classification_metrics["f1"]
]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    metric_names,
    metric_values
)

plt.ylim(0, 1.05)

plt.ylabel("Score")

plt.title("Test Classification Metrics")

plt.grid(
    axis="y",
    alpha=0.3
)

for bar, value in zip(
    bars,
    metric_values
):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.3f}",
        ha="center",
        va="bottom"
    )

save_figure(
    os.path.join(
        OUTPUT_DIR,
        "d5_classification_metrics.png"
    )
)


# ============================================================
# 19. POST-SELECTION EVALUATION
# ============================================================

test_selection = evaluate_selection(
    y_test,
    test_prob,
    best_threshold
)

original_test_ler = float(
    y_test.mean()
)

print("\nPost-selection evaluation")

print("Original test LER:", original_test_ler)

print("Retained shots:", test_selection["accepted"])

print("Rejected shots:", test_selection["rejected"])

print("Retention rate:", test_selection["retention"])

print("Rejection rate:", test_selection["rejection"])

print(
    "Conditional post-selection LER:",
    test_selection["conditional_ler"]
)

if (
    test_selection["accepted"] > 0
    and int(
        y_test[
            test_prob < best_threshold
        ].sum()
    ) == 0
):

    upper_bound = (
        3.0 / test_selection["accepted"]
    )

    print(
        "Zero failures observed. "
        f"Approximate 95% upper bound: {upper_bound:.8f}"
    )


# ============================================================
# 20. POST-SELECTION CURVE
# ============================================================

order = np.argsort(test_prob)

sorted_labels = y_test[order]

retention_values = np.linspace(
    0.10,
    1.00,
    19
)

curve_lers = []

actual_retentions = []

for retention in retention_values:

    n_keep = max(
        1,
        int(round(
            retention * len(test_idx)
        ))
    )

    selected_labels = sorted_labels[:n_keep]

    curve_lers.append(
        float(selected_labels.mean())
    )

    actual_retentions.append(
        n_keep / len(test_idx)
    )

plt.figure(figsize=(8, 5))

plt.plot(
    actual_retentions,
    curve_lers,
    marker="o",
    label="GNN risk-based selection"
)

plt.axhline(
    original_test_ler,
    linestyle="--",
    label="No post-selection baseline"
)

if test_selection["accepted"] > 0:

    plt.scatter(
        [test_selection["retention"]],
        [test_selection["conditional_ler"]],
        marker="*",
        s=180,
        label="Validation-selected threshold"
    )

plt.xlabel("Retention rate")

plt.ylabel("Conditional logical error rate")

plt.title("Distance-5 GNN Post-selection Curve")

plt.grid(True, alpha=0.3)

plt.legend()

save_figure(
    os.path.join(
        OUTPUT_DIR,
        "d5_postselection_curve.png"
    )
)


# ============================================================
# 21. RANDOM-SELECTION BASELINE
# ============================================================

rng = np.random.default_rng(SEED)

random_baseline_lers = []

for retention in retention_values:

    n_keep = max(
        1,
        int(round(
            retention * len(y_test)
        ))
    )

    sample_lers = []

    for _ in range(200):

        chosen = rng.choice(
            len(y_test),
            size=n_keep,
            replace=False
        )

        sample_lers.append(
            float(y_test[chosen].mean())
        )

    random_baseline_lers.append(
        float(np.mean(sample_lers))
    )

plt.figure(figsize=(8, 5))

plt.plot(
    actual_retentions,
    curve_lers,
    marker="o",
    label="GNN selection"
)

plt.plot(
    actual_retentions,
    random_baseline_lers,
    linestyle="--",
    marker="s",
    label="Random selection"
)

plt.axhline(
    original_test_ler,
    linestyle=":",
    label="No selection"
)

plt.xlabel("Retention rate")

plt.ylabel("Conditional logical error rate")

plt.title("GNN vs Random Post-selection")

plt.grid(True, alpha=0.3)

plt.legend()

save_figure(
    os.path.join(
        OUTPUT_DIR,
        "d5_gnn_vs_random_selection.png"
    )
)


# ============================================================
# 22. PREDICTED RISK DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

if np.any(y_test == 0):

    plt.hist(
        test_prob[y_test == 0],
        bins=30,
        alpha=0.65,
        density=True,
        label="Decoder-success shots"
    )

if np.any(y_test == 1):

    plt.hist(
        test_prob[y_test == 1],
        bins=30,
        alpha=0.65,
        density=True,
        label="Decoder-failure shots"
    )

plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Threshold = {best_threshold:.3f}"
)

plt.xlabel("Predicted logical-failure risk")

plt.ylabel("Density")

plt.title("GNN Risk Distribution")

plt.grid(True, alpha=0.3)

plt.legend()

save_figure(
    os.path.join(
        OUTPUT_DIR,
        "d5_gnn_postselection.png"
    )
)


# ============================================================
# 23. LER COMPARISON GRAPH
# ============================================================

postselected_ler = test_selection["conditional_ler"]

plot_postselected_ler = (
    postselected_ler
    if np.isfinite(postselected_ler)
    else 0.0
)

plt.figure(figsize=(7, 5))

bars = plt.bar(
    [
        "Baseline test LER",
        "Post-selected conditional LER"
    ],
    [
        original_test_ler,
        plot_postselected_ler
    ]
)

plt.ylabel("Logical error rate")

plt.title("Baseline vs GNN Post-selection")

plt.grid(
    axis="y",
    alpha=0.3
)

for bar, value in zip(
    bars,
    [
        original_test_ler,
        plot_postselected_ler
    ]
):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.6f}",
        ha="center",
        va="bottom"
    )

save_figure(
    os.path.join(
        OUTPUT_DIR,
        "d5_original_vs_postselection_ler.png"
    )
)


# ============================================================
# 24. SAVE MODEL
# ============================================================

checkpoint = {

    "model_state_dict": model.state_dict(),

    "distance": DISTANCE,

    "rounds": ROUNDS,

    "noise": NOISE,

    "threshold": best_threshold,

    "hidden_dim": HIDDEN_DIM,

    "knn_neighbors": K_NEIGHBORS,

    "input_features": [
        "detector_event",
        "normalized_x",
        "normalized_y",
        "normalized_time"
    ],

    "coordinate_min": coord_min.tolist(),

    "coordinate_max": coord_max.tolist(),

    "classification_metrics": classification_metrics,

    "test_selection_metrics": test_selection
}

torch.save(
    checkpoint,
    MODEL_PATH
)


# ============================================================
# 25. SAVE EXPERIMENT RESULTS
# ============================================================

n_failures = int(labels.sum())

n_train_failures = int(labels[train_idx].sum())
n_val_failures = int(labels[val_idx].sum())
n_test_failures = int(y_test.sum())

results = {
    "configuration": {
        "seed": SEED,
        "distance": DISTANCE,
        "rounds": ROUNDS,
        "noise": NOISE,
        "shots": N_SHOTS
    },

    "dataset": {
        "detectors": int(n_detectors),
        "logical_failures": n_failures,
        "baseline_ler": baseline_ler,

        "train_shots": int(len(train_idx)),
        "validation_shots": int(len(val_idx)),
        "test_shots": int(len(test_idx)),

        "train_failures": n_train_failures,
        "validation_failures": n_val_failures,
        "test_failures": n_test_failures
    },

    "classification_metrics": classification_metrics,

    "validation_threshold": {
        "threshold": float(best_threshold),
        "retention": float(best_val_retention),
        "conditional_ler": float(best_val_ler)
    },

    "test_postselection": {
        key: (
            float(value)
            if isinstance(value, (np.floating, float))
            else int(value)
            if isinstance(value, (np.integer, int))
            else value
        )
        for key, value in test_selection.items()
    },

    "interpretation": (
        "The GNN predicts PyMatching logical failures "
        "and ranks shots for post-selection. "
        "It is not a standalone QEC decoder."
    )
}

results_path = os.path.join(
    OUTPUT_DIR,
    "d5_experiment_results.json"
)

with open(
    results_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4,
        allow_nan=True
    )

print("\nExperiment results saved:", results_path)


# ============================================================
# 26. FINISH
# ============================================================

print("\nExperiment completed.")

print("Model saved:", MODEL_PATH)

print("Results saved:", results_path)

print("Output directory:", os.path.abspath(OUTPUT_DIR))

print("\nGenerated outputs:")

output_files = [

    "d5_training_loss.png",

    "d5_postselection_curve.png",

    "d5_confusion_matrix.png",

    "d5_classification_metrics.png",

    "d5_gnn_postselection.png",

    "d5_original_vs_postselection_ler.png",

    "d5_gnn_vs_random_selection.png",

    "d5_quantum_circuit.stim",

    "d5_quantum_circuit.svg",

    "d5_quantum_circuit.png",

    "qec_postselection_gnn_d5.pth",

    "d5_experiment_results.json"
]

for filename in output_files:

    print(" -", filename)
