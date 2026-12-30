# Rule for the 8-bit search models (written before the results)

The search step runs two large models on the CPU: `bge-m3` (finds documents) and `bge-reranker-v2-m3` (sorts them). Together they take
several seconds for each question. The same models exist with 8-bit numbers in the ONNX format, 4 times smaller. Are they good enough?

**Candidate.** `Xenova/bge-m3` and `onnx-community/bge-reranker-v2-m3-ONNX`, file `model_uint8.onnx`, run with `onnxruntime`.
Why `uint8` and not `int8`: on processors without the VNNI instructions, products of unsigned inputs with signed weights can overflow, so
the results could differ between two PCs.

**Data.** The dev split of the shop suite and `shop_search_practice.jsonl`. Both are open data. The frozen test split is not used.

**The candidate becomes the default on a CPU when all of these hold:**

1. Dev: the search finds the document for at most 1 answerable question fewer than the full models.
2. Practice: at most 3 answerable questions fewer (of 175 questions in all).
3. No more unanswerable questions pass the evidence gate than before, in the two sets together. The limit of the gate stays 0.05.
4. The median time of a search is at most two thirds of the time now, on the same machine with the same number of threads.

A GPU keeps the full models in every case. If a check fails, the full models stay and the result is reported here.

## Change of the candidate, before any answer was looked at

A first time test (20 questions, no quality numbers yet) showed that `uint8` is as slow as the full models: 3.8 s against 4.1 s. ONNX
Runtime has fast kernels for `int8` weights only. So the candidate is now `model_int8.onnx` of the same two repositories, with the
option `session.x64quantprecision=1`, which avoids the overflow on processors without VNNI. Both arms also sort the passages by length
before they make batches. The four checks did not change.
