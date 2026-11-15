"""Turn GET gradients into one motif vector per gene."""

import numpy as np


def gradient_times_input(jacobian, model_input):
    if tuple(jacobian.shape) != tuple(model_input.shape):
        raise ValueError(f"Jacobian and input shapes differ: {jacobian.shape}, {model_input.shape}")
    return jacobian * model_input


def reduce_records(contribution):
    # Row 100 is the selected promoter peak. Accessibility is the last column.
    if contribution.ndim not in (2, 3):
        raise ValueError("Expected [regions, features] or [batch, regions, features]")
    if contribution.shape[-2] <= 100 or contribution.shape[-1] < 2:
        raise ValueError("Need row 100 and motif columns followed by Accessibility")
    return abs(contribution[..., 100, :-1])


class GeneMatrix:
    """Collect the selected records. Genes without a record stay NaN."""

    def __init__(self, gene_count, motif_count):
        if gene_count <= 0 or motif_count <= 0:
            raise ValueError("Gene and motif counts must be positive")
        self.values = np.full((gene_count, motif_count), np.nan, dtype=np.float32)
        self.counts = np.zeros(gene_count, dtype=np.uint64)
        self.prediction = np.full(gene_count, np.nan, dtype=np.float32)
        self.observation = np.full(gene_count, np.nan, dtype=np.float32)

    def update(self, gene_indices, vectors, predictions, observations):
        indices = np.asarray(gene_indices, dtype=np.int64).reshape(-1)
        vectors = np.asarray(vectors, dtype=float)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        if vectors.shape != (len(indices), self.values.shape[1]):
            raise ValueError("Expected one motif vector per gene index")
        if np.any(indices < 0) or np.any(indices >= len(self.values)):
            raise ValueError("Gene index is outside the gene list")
        if not np.isfinite(vectors).all() or np.any(vectors < 0):
            raise ValueError("Motif values must be finite and nonnegative")

        predictions = np.asarray(predictions, dtype=float).reshape(-1)
        observations = np.asarray(observations, dtype=float).reshape(-1)
        if len(predictions) != len(indices) or len(observations) != len(indices):
            raise ValueError("Expected one prediction and observation per record")
        if not np.isfinite(predictions).all() or not np.isfinite(observations).all():
            raise ValueError("Predictions and observations must be finite")

        # A second record usually means the peak-selection step was skipped.
        if len(set(indices)) != len(indices) or np.any(self.counts[indices] != 0):
            raise ValueError("A gene has more than one selected record")
        self.values[indices] = vectors
        self.prediction[indices] = predictions
        self.observation[indices] = observations
        self.counts[indices] = 1

    def arrays(self):
        valid = self.counts > 0
        # Check after the float32 conversion too, in case anything overflowed.
        if not np.isfinite(self.values[valid]).all():
            raise ValueError("Nonfinite values in the finished matrix")
        if not np.isnan(self.values[~valid]).all():
            raise ValueError("Missing genes should have NaN rows")
        return {
            "regulatory_strength": self.values,
            "gene_valid": valid,
            "focus_record_count": self.counts,
            "prediction": self.prediction,
            "observation": self.observation,
        }
