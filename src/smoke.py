"""Exercise the classifiers and matching rule without using participant data."""

import numpy as np
import torch
from classification import BackboneClassifier, TwoLevelHead
from encoder import score_variants
from roc import roc_metrics

torch.manual_seed(7)
torch.set_num_threads(1)
x = torch.randn(3, 12, 18, 22)
for backbone in ["stgcn", "cnn", "cnn_lstm", "transformer"]:
    logits = BackboneClassifier(backbone)(x)
    assert logits.shape == (3, 45) and logits.isfinite().all()
    logits.mean().backward()
head = TwoLevelHead(300, 45, "mlp")
assert head.source(torch.randn(3, 300)).shape == (3, 45)
for k in (1, 12):
    z = np.eye(3, dtype=np.float32)
    w = np.repeat(z[:, None, :], k, axis=1)
    result, _ = score_variants(
        {"test": (z, w)}, np.array([0, 1, 2]), np.array([0, 2, 2]), torch.device("cpu")
    )
    np.testing.assert_allclose(result["test"], [1, 0, 1])
assert roc_metrics([1, 0], [0.0, 0.0])["eer"] == 50.0
print("Classifier, matching and tied-score checks passed.")
