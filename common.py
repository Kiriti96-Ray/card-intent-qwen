import json
from pathlib import Path

BASE_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LABELS = (
    "activate_my_card", "card_arrival", "card_payment_fee_charged", "card_swallowed",
    "compromised_card", "declined_card_payment", "lost_or_stolen_card", "pending_card_payment",
)
SYSTEM = "Classify this card-support message. Reply with exactly one label from this list: " + ", ".join(LABELS) + "."


def messages(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def read_split(name):
    return [json.loads(line) for line in Path(f".work/data/{name}.jsonl").read_text().splitlines()]


def device_and_dtype():
    import torch
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    return "cpu", torch.float32
