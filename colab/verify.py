"""Compare rebuilt results with the submitted copies using the original Colab tolerances."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {
    "accuracy.csv": "results/hellaswag/accuracy.csv",
    "paired_contrasts.csv": "results/hellaswag/rotation_effects.csv",
    "mnli_aligned.csv": "results/mnli/accuracy.csv",
    "mnli_rotation_effects.csv": "results/mnli/rotation_effects.csv",
    "presentation_handoff.md": "colab/reference/original_summary.txt",
}
for name in ("answer_flips.png", "decision_margins.png", "cross_task_rotation.png"):
    REFERENCES[name] = "results/figures/" + name
for name in ("coverage", "flips", "mnli_per_channel_transforms", "mnli_reference_replay", "seed_draw_effects"):
    REFERENCES[name + ".csv"] = f"colab/reference/{name}.csv"
for name in ("scoring_sensitivity", "draw_intervals", "ending_likelihoods"):
    REFERENCES[name + ".csv"] = f"results/hellaswag/{name}.csv"


def verify(directory):
    import numpy as np
    import pandas as pd
    from PIL import Image

    if {p.name for p in directory.iterdir()} != set(REFERENCES):
        raise ValueError("The rebuilt file list differs from the submitted list.")
    allowed = {
        "mnli_aligned.csv": (["offset_neutral", "offset_contradiction"], 1e-12),
        "paired_contrasts.csv": (["lo95_pp"], 0.0001000001),
    }
    for name, relative in sorted(REFERENCES.items()):
        actual, expected = directory / name, ROOT / relative
        if actual.read_bytes() == expected.read_bytes():
            print(name, "— exact file")
        elif actual.suffix == ".png":
            with Image.open(actual) as new, Image.open(expected) as old:
                np.testing.assert_array_equal(np.asarray(new.convert("RGBA")), np.asarray(old.convert("RGBA")))
            print(name, "— identical pixels")
        elif name in allowed:
            columns, tolerance = allowed[name]
            options = dict(keep_default_na=False, float_precision="round_trip")
            new, old = pd.read_csv(actual, **options), pd.read_csv(expected, **options)
            if not new.drop(columns=columns).equals(old.drop(columns=columns)):
                raise ValueError(f"Other columns differ in {name}")
            np.testing.assert_allclose(new[columns], old[columns], rtol=0, atol=tolerance, equal_nan=False)
            print(name, "— maximum allowed-column difference", (new[columns] - old[columns]).abs().max().max())
        else:
            raise ValueError(f"Rebuilt file differs: {name}")
