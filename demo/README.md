---
title: Delta Cart support assistant
emoji: 📦
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
short_description: Support in Arabic and English, with sources and SQL
models:
  - MahmoudOsama20/nile-wallet-classifiers
  - Xenova/bge-m3
  - onnx-community/bge-reranker-v2-m3-ONNX
  - Qwen/Qwen3-4B
---

# Delta Cart support assistant

The public demo of [support-assistant](https://github.com/MahmoudOsama20/support-assistant): the same code, with a simple page around it.

* **Who is asking?** A visitor picks one of the demo accounts. In the real service people sign in.
* **Models.** The router and the two search models run on the processor. The answers come from `openai/gpt-oss-120b` on Groq, with a
  limited number of free calls a day. After that `Qwen/Qwen3-4B` writes the policy answers on a GPU that Hugging Face lends for some seconds
  (ZeroGPU). It never writes SQL. Without any model the assistant shows the passage that fits best.
* **Data.** The shop is made up. The orders are from the
  [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), changed to places and prices
  in Egypt. They stay under the license of the original,
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
* **Privacy.** The page stores nothing that a visitor writes. The question goes to Groq. The page counts the questions of each address for
  a minute, in memory.

The files are put here by `scripts/demo_space.py` of the repository. Don't change them here.
