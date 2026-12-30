---
license: mit
language: [ar, en]
base_model: intfloat/multilingual-e5-small
pipeline_tag: text-classification
library_name: transformers
tags: [customer-support, routing, intent-classification, egyptian-arabic, arabizi]
---
# Routers and intent model of a support assistant for Arabic and English

Four small classifiers, each fine-tuned from [multilingual-E5-small](https://huggingface.co/intfloat/multilingual-e5-small) (118M parameters). They are parts of
[support-assistant](https://github.com/MahmoudOsama20/support-assistant): a router decides what the assistant does with a message, and no LLM picks a tool.
[Recorded demo](https://mahmoudosama20.github.io/support-assistant/).

| Folder | What it does | Labels |
|---|---|---|
| `router-v2-long` | **The router in use.** Also understands long, chatty messages | 7 |
| `router-v2-small` | The router before it | 7 |
| `route-e5small` | Router of the first version, for a wallet app. Kept to repeat old results | 4 |
| `e5-small-e15` | Intent of voice commands (MASSIVE, `ar-SA` and `en-US`) | 60 |

The seven labels: `rag` (a policy question), `sql` (order data), `rag+sql` (both), `handoff` (needs a person), `clarify` (unclear), `out_of_scope`, `unsafe_request`.

## Use

```python
from huggingface_hub import snapshot_download
from transformers import pipeline

path = snapshot_download("MahmoudOsama20/nile-wallet-classifiers", allow_patterns="router-v2-long/model/*")
router = pipeline("text-classification", model=f"{path}/router-v2-long/model")
print(router("Can I still return order 196692?"))  # rag+sql
```

The message goes in as it is, without the `query: ` of the base model. The assistant does more than this: it corrects the probabilities with `router_calibration.json`, asks back when two labels are possible, and refuses the wording of
attacks in code. Use `routing.router` of the repository for the same decisions.

## Results

| Router | Test | Right decisions |
|---|---|---|
| `router-v2-small`, whole router with an LLM for 2.1% of the messages | 162 frozen test questions | 90.7% (first version: 35.2%) |
| `router-v2-long`, without an LLM | 72 long messages that nobody trained on | 61 (`router-v2-small`: 25) |
| `router-v2-long`, without an LLM | 112 dev questions | 106 (`router-v2-small`: 102) |

`router-v2-long` was not run on the frozen test. `e5-small-e15` has 83.8% accuracy and 0.806 macro-F1 on the MASSIVE test (5,948 rows, both languages).

## Training data

The routers v2: 3,143 rows, of them 1,525 hand-written with an AI assistant (English, Standard Arabic, Egyptian Arabic, Arabizi, mixed), 1,218 from the Bitext customer-support dataset (CDLA-Sharing 1.0) and 400
from the first version. `router-v2-long` also saw the hand-written rows inside long messages, and rows with a question or an attack in two sentences. The intent model: MASSIVE 1.1 (CC BY 4.0).

## Limits

* Made for one shop with a certain set of policies. For another topic, train it again.
* The training and the test questions were written with an AI assistant. Messages of real customers will differ.
* Arabizi is the weakest: 9 of 12 long messages right. Gulf and Levantine Arabic were not trained.
* **Not a security filter.** 3 of 82 hand-written attacks on dev still reach a tool. The assistant limits what a tool can read.
