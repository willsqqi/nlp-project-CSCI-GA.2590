"""The reviewed 106-condition HellaSwag matrix and interim reporting rule."""

SEED_NAMES=tuple(map(str,range(42,47)))
DRAWS=tuple(range(6))
SCALES=("g128","row")
RTN=tuple(f"{s}-{d}" for s in SCALES for d in ("off",*DRAWS))
FULL=("bf16",*RTN,"gptq")
SEPARATE=("g128-off","row-off")
MATRIX={"base":FULL,**{seed:FULL for seed in SEED_NAMES},
        **{"separate-"+seed:SEPARATE for seed in SEED_NAMES}}


def complete_prefix(keys):
    if not all(("base",cond) in keys for cond in FULL):
        return []
    seeds=[]
    for seed in SEED_NAMES:
        expected=[(seed,cond) for cond in FULL]+[("separate-"+seed,cond) for cond in SEPARATE]
        if not all(pair in keys for pair in expected):
            break
        seeds.append(seed)
    return seeds
