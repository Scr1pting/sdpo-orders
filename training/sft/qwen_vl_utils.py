"""Stub: verl imports qwen_vl_utils at module level for image/video SFT; text-only SFT never calls it.
Kept out of the shared SDPO venv on purpose (that venv reproduces the report runs)."""


def fetch_image(*a, **k):
    raise RuntimeError("qwen_vl_utils stub: image inputs are not supported in orders-sft")


def fetch_video(*a, **k):
    raise RuntimeError("qwen_vl_utils stub: video inputs are not supported in orders-sft")
