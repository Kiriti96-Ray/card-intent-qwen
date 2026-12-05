# Card Intent Qwen

A 494M-parameter English card-support router derived from Qwen2.5-0.5B-Instruct. Given a short message, it generates one of eight Banking77 intent labels. The merged model classified 298 of 320 held-out messages correctly, compared with 171 for the original model using the same prompt. [Model and weights](https://huggingface.co/Kiriti-Ray/card-intent-qwen) · [Code and results](https://github.com/Kiriti96-Ray/card-intent-qwen) · [Standalone model archive](https://github.com/Kiriti96-Ray/card-intent-qwen/releases/tag/v1.0.0)

## Try it

```bash
git clone https://github.com/Kiriti96-Ray/card-intent-qwen.git
cd card-intent-qwen
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py "The cash machine kept my card after I entered my PIN."
# card_swallowed
```

The first run downloads the merged model from Hugging Face. To use the GitHub release offline, extract the standalone archive and pass its directory to `predict.py --model`. The router automatically selects Apple Metal, CUDA, or CPU. The tokenizer uses Qwen's chat template with a system message listing the eight allowed labels. The exact prompt is in `common.py`.

| Example message | Output |
| --- | --- |
| I just got my new card. How do I activate it? | `activate_my_card` |
| The store says my payment was declined. | `declined_card_payment` |
| My card purchase has been pending since Monday. | `pending_card_payment` |

The adapter is also available separately in `adapter/` on both hosts. To load it from a GitHub checkout with PEFT:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM
from common import BASE_ID, REVISION

base = AutoModelForCausalLM.from_pretrained(BASE_ID, revision=REVISION, dtype="auto")
model = PeftModel.from_pretrained(base, "adapter").eval()
```

## Evaluation

| Model | Correct | Exact-match accuracy | Macro F1 | Outputs outside the label set |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 171 / 320 | 53.44% | 0.528 | 8 |
| Card Intent Qwen, merged | 298 / 320 | 93.13% | 0.931 | 0 |

Both models generated up to 16 new tokens with greedy decoding and the same listed-label prompt. Scoring trimmed surrounding whitespace and required the complete output to match a label. Every selected intent had 40 original test examples. The most frequent error was predicting `lost_or_stolen_card` for six of the 40 `card_swallowed` messages. The test covers English requests within the eight selected intents. The router has no out-of-scope label. [Per-intent scores and confusion counts](https://github.com/Kiriti96-Ray/card-intent-qwen/tree/main/results)

## Training

The run used PyTorch on an Apple M5 Max with 48 GB unified memory. The frozen base weights fit in BF16. LoRA trained 540,672 parameters across the query and value projections of all 24 transformer layers. Rank was 8, alpha 16, and dropout 0. AdamW used a constant learning rate of 0.0002, batch size 8, and gradient norm clipping at 1. Only the label and end-of-message token contributed to the loss.

We selected eight card-related intents from PolyAI's Banking77, removed normalized exact duplicates across and within splits, then used seed 42 to take 12 validation examples and up to 80 training examples per intent from the original training split. This produced 592 training and 96 validation examples. The 320 test examples came from the original test split. After 148 optimizer updates over two epochs, epoch 2 had the lowest validation token loss (0.0886). The published checkpoint merges that adapter into the original BF16 weights. [Pinned Banking77 source](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) · [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

To reproduce the run in the environment above:

```bash
python prepare_data.py
python train.py
python evaluate.py --model .work/base --output .work/base-test.json
python evaluate.py --model .work/model --output .work/finetuned-test.json
```

## Attribution

Qwen2.5-0.5B-Instruct is copyright Alibaba Cloud. The model weights were modified through LoRA fine-tuning and merging. The code and released weights use the Apache 2.0 license. [Upstream Qwen model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [License](https://github.com/Kiriti96-Ray/card-intent-qwen/blob/main/LICENSE)

Banking77 is distributed under CC BY 4.0. Dataset credit goes to Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson, and Ivan Vulić, authors of *Efficient Intent Detection with Dual Sentence Encoders* (2020). The preparation script filters, deduplicates, samples, and reformats their public data locally. [Paper](https://arxiv.org/abs/2003.04807) · [Dataset license](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/LICENSE)
