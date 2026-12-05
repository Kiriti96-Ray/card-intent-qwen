"""Route one English card-support message with the released model."""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from common import device_and_dtype, messages

MODEL_ID = "Kiriti-Ray/card-intent-qwen"


class Router:
    def __init__(self, model_id):
        self.device, dtype = device_and_dtype()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        self.decoding = GenerationConfig(
            do_sample=False, max_new_tokens=16,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

    @torch.inference_mode()
    def predict(self, texts):
        prompts = [self.tokenizer.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True)
                   for text in texts]
        inputs = self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.device)
        tokens = self.model.generate(**inputs, generation_config=self.decoding)
        generated = tokens[:, inputs["input_ids"].shape[1]:]
        return [value.strip() for value in self.tokenizer.batch_decode(generated, skip_special_tokens=True)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()
    print(Router(args.model).predict([args.text])[0])
