# Card Intent Qwen

A LoRA fine-tune of Qwen2.5-0.5B-Instruct that routes short English card-support messages to one of eight Banking77 intents. Trained on an Apple M5 Max, the released model classified **299 of 320** held-out messages correctly. Untuned Qwen got **171** right with the same prompt. A TF-IDF + linear SVM trained on the same data had the highest score at **307**.

[Try it locally](#try-it) · [Hugging Face weights](https://huggingface.co/Kiriti-Ray/card-intent-qwen) · [GitHub release](https://github.com/Kiriti96-Ray/card-intent-qwen/releases/tag/v1.0.0)

## Experiment results

All three methods saw the same 320 test messages, 40 per intent. The two supervised methods used the same 592 labeled training messages. Qwen received the list of allowed labels in the system prompt. The SVM learned from 3,130 word unigram and bigram features.

| Method | Correct / 320 | Exact-match accuracy | Macro F1 | Invalid outputs |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct, zero-shot | 171 | 53.44% | 0.528 | 8 |
| Qwen + LoRA, merged checkpoint | 299 | 93.44% | 0.935 | 0 |
| TF-IDF + linear SVM | 307 | 95.94% | 0.960 | 0 |

LoRA gained **40.00 percentage points** over zero-shot Qwen. Most of that gain came from choosing the right intent. Wrong predictions within the allowed label set fell from 141 to 21, and invalid outputs fell from eight to zero. On this balanced, eight-intent test, the SVM finished **2.50 points** ahead of LoRA. The experiment covers a single split and training seed. Every test message belongs to a supported intent. [Qwen evaluations](https://github.com/Kiriti96-Ray/card-intent-qwen/tree/main/results/penalty-1.0) · [SVM evaluation](https://github.com/Kiriti96-Ray/card-intent-qwen/blob/main/results/lexical.json)

### Which intents improved?

Each number is the count correctly routed out of 40. The largest improvement over zero-shot Qwen was for compromised cards. The base model sent 32 of those messages to the ATM-retained-card queue. The fine-tune correctly routed all 40.

| Banking77 intent | Zero-shot Qwen | Qwen + LoRA | Linear SVM |
| --- | ---: | ---: | ---: |
| `activate_my_card` | 34 | 39 | 38 |
| `card_arrival` | 12 | 36 | 37 |
| `card_payment_fee_charged` | 35 | 38 | 39 |
| `card_swallowed` | 25 | 33 | 38 |
| `compromised_card` | 1 | 40 | 38 |
| `declined_card_payment` | 28 | 40 | 39 |
| `lost_or_stolen_card` | 10 | 36 | 39 |
| `pending_card_payment` | 26 | 37 | 39 |

The most frequent LoRA error was treating a card retained by an ATM as lost or stolen. It made that mistake six times. On the test message “The ATM machine stole my card.” the SVM correctly chose `card_swallowed`. On “Can I freeze my card right now?” LoRA matched the annotated `compromised_card` intent while the SVM chose `lost_or_stolen_card`. [Banking77 test messages](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/test.csv)

![LoRA confusion matrix for 320 messages. Six ATM-retained cards were labeled lost or stolen, and three lost or stolen cards were labeled compromised.](./results/lora-confusion.png)

### Decoding and checkpoint selection

Both Qwen evaluations used greedy decoding, a 16-token output limit, and exact label matching after trimming surrounding whitespace. The table uses a repetition penalty of 1.0, the released checkpoint's default. With the original evaluation setting of 1.1, zero-shot Qwen again scored 171/320 and LoRA scored 298/320. The one additional correct prediction at 1.0 was a pending card payment. [Zero-shot run at 1.1](https://github.com/Kiriti96-Ray/card-intent-qwen/blob/main/results/base.json) · [LoRA run at 1.1](https://github.com/Kiriti96-Ray/card-intent-qwen/blob/main/results/finetuned.json)

Validation loss per target token fell from **0.1347** after epoch 1 (74 updates) to **0.0886** after epoch 2 (148 updates). The lower validation loss selected epoch 2 for release. The training and validation loop took **18.6 seconds** on the M5 Max with 48 GB unified memory. That timer started after model loading and stopped before merging and export. [Training record](https://github.com/Kiriti96-Ray/card-intent-qwen/blob/main/results/training.json)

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

The adapter is also available separately in `adapter/` on both hosts. From a GitHub checkout, load it with PEFT.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM
from common import BASE_ID, REVISION

base = AutoModelForCausalLM.from_pretrained(BASE_ID, revision=REVISION, dtype="auto")
model = PeftModel.from_pretrained(base, "adapter").eval()
```

## Reproduce the experiments

LoRA trained 540,672 parameters (0.109% of the model with adapters) across the query and value projections of all 24 transformer layers. The base weights were frozen in BF16. Rank was 8, alpha 16, and dropout 0. AdamW used a constant learning rate of 0.0002, batch size 8, and gradient norm clipping at 1. Only the label and end-of-message token contributed to the loss. The SVM used L2-normalized word TF-IDF and a fixed `C=1`. [LoRA configuration](https://github.com/Kiriti96-Ray/card-intent-qwen/blob/main/adapter/adapter_config.json) · [SVM implementation](https://github.com/Kiriti96-Ray/card-intent-qwen/blob/main/lexical_baseline.py)

The preparation script filters PolyAI's Banking77 to eight card-related intents and removes normalized exact duplicates across and within splits. Using seed 42, it reserves 12 validation messages and takes up to 80 training messages per intent from the original training split. That yields 592 training and 96 validation messages. All 320 test messages come from the original test split. [Split counts and source hashes](https://github.com/Kiriti96-Ray/card-intent-qwen/blob/main/results/data.json) · [Pinned Banking77 source](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) · [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

Run the following from the environment created under **Try it**. Set `--repetition-penalty 1.1` in the two evaluation commands to reproduce the original benchmark.

```bash
python prepare_data.py
python train.py
python evaluate.py --model .work/base --repetition-penalty 1.0 --output .work/base-test.json
python evaluate.py --model .work/model --repetition-penalty 1.0 --output .work/finetuned-test.json
python -m pip install scikit-learn==1.9.0
python lexical_baseline.py --output .work/svm-test.json
```

## Attribution

Qwen2.5-0.5B-Instruct is copyright Alibaba Cloud. The model weights were modified through LoRA fine-tuning and merging. The code and released weights use the Apache 2.0 license. [Upstream Qwen model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [License](https://github.com/Kiriti96-Ray/card-intent-qwen/blob/main/LICENSE)

Banking77 is distributed under CC BY 4.0. Dataset credit goes to Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson, and Ivan Vulić, authors of *Efficient Intent Detection with Dual Sentence Encoders* (2020). The preparation script filters, deduplicates, samples, and reformats their public data locally. [Paper](https://arxiv.org/abs/2003.04807) · [Dataset license](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/LICENSE)
