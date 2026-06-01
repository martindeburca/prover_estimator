"""GSM8K dataset loader (plus a tiny built-in set for offline demos)."""

from __future__ import annotations

from inspect_ai.dataset import Dataset, MemoryDataset, Sample, hf_dataset


def _record_to_sample(record: dict) -> Sample:
    question = record["question"]
    answer_field = record["answer"]
    gold = answer_field.split("####")[-1].strip().replace(",", "")
    return Sample(
        input=question,
        target=gold,
        metadata={"gold": gold, "reasoning": answer_field},
    )


def gsm8k_dataset(split: str = "test", shuffle: bool = False, seed: int | None = None) -> Dataset:
    """Load GSM8K from Hugging Face (``openai/gsm8k``, config ``main``)."""
    return hf_dataset(
        path="openai/gsm8k",
        name="main",
        split=split,
        sample_fields=_record_to_sample,
        shuffle=shuffle,
        seed=seed,
    )


# A couple of hand-written GSM8K-style items so the demo runs without an HF
# download. Format mirrors GSM8K (gold answer after '####').
_BUILTIN = [
    (
        "Natalia sold clips to 48 of her friends in April, and then she sold half "
        "as many clips in May. How many clips did she sell altogether in April and May?",
        "72",
    ),
    (
        "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes "
        "of babysitting. How much did she earn?",
        "10",
    ),
    (
        "A robe takes 2 bolts of blue fiber and half that much white fiber. How many "
        "bolts in total does it take?",
        "3",
    ),
]


def builtin_dataset() -> MemoryDataset:
    return MemoryDataset(
        [
            Sample(input=q, target=g, metadata={"gold": g})
            for q, g in _BUILTIN
        ]
    )
