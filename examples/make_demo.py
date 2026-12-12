"""Make some fake data to try out the scripts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", default="data/demo")
args = parser.parse_args()
output = Path(args.output)
output.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(17)
# small enough to run locally without the real dataset
genes = np.array([f"demo_gene_{i:03d}" for i in range(160)])
motifs = np.array([f"demo_motif_{i}" for i in range(6)])
features = np.concatenate([motifs, ["Accessibility"]])
manifest, samples, counts = [], [], {}
for patient in range(5):
    for cell_type in ("Malignant", "Oligodendrocyte"):
        sample = f"demo_{patient}_{cell_type}"
        values = rng.gamma(2, 1, size=(len(genes), len(motifs)))
        if cell_type == "Malignant":
            # add a difference for the tests to pick up
            values[:40, 0] *= 3
        np.savez_compressed(output / f"{sample}.npz", schema_version=np.array(1),
                            gene_ids=genes, motif_names=motifs, regulatory_strength=values,
                            gene_valid=np.ones(len(genes), dtype=bool))
        manifest.append({"patient_id": f"demo_{patient}", "cell_type": cell_type,
                         "matrix": f"{sample}.npz"})
        samples.append({"patient_id": f"demo_{patient}", "cell_type": cell_type, "sample_id": sample})
        mean = np.full(len(genes), 40.0)
        if cell_type == "Malignant":
            mean[:40] *= 3
        counts[sample] = rng.negative_binomial(10, 10 / (10 + mean))
pd.DataFrame(manifest).to_csv(output / "views.tsv", sep="\t", index=False)
pd.DataFrame(samples).to_csv(output / "samples.tsv", sep="\t", index=False)
pd.DataFrame({"gene_id": genes, **counts}).to_csv(output / "counts.tsv", sep="\t", index=False)
# These scores just test the scripts, they dont tell us which model is better.
truth = rng.normal(size=len(genes))
pd.DataFrame({"gene_id": genes, "rna_log10_cpm1": truth + 3,
              "get_prediction_primary": truth + rng.normal(0, .4, len(genes)),
              "scarlink_prediction_mean": truth + rng.normal(0, .6, len(genes)),
              "archr_gene_score": truth + rng.normal(0, .8, len(genes)),
              }).to_csv(output / "benchmark.tsv", sep="\t", index=False)
# Leave the third gene out so we can check how missing records are handled.
np.savez_compressed(output / "records.npz", gene_ids=genes[:3], feature_names=features,
                    record_gene_ids=genes[:2], model_input=np.ones((2, 200, len(features))),
                    jacobian=rng.normal(size=(2, 200, len(features))),
                    prediction=np.ones(2), observation=np.ones(2))
print(f"Wrote synthetic inputs to {output}")
