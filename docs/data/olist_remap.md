# Olist to Egypt: how the marketplace database is made

The order database of the Delta Cart domain (`data/db/shop.db`) is built from real e-commerce data, the
**Brazilian E-Commerce Public Dataset by Olist** (Kaggle: `olistbr/brazilian-ecommerce`), and remapped
so it reads like an Egyptian marketplace. Delta Cart itself is fictional; only the order history is real.

```
python -m shopdb.fetch     # 8 CSV files, about 65 MB, SHA-256 checked (or --from-dir with your own Kaggle download)
python -m shopdb.build     # data/db/shop.db, about 45 MB, deterministic
```

## License and credit

Olist publishes the dataset under **CC BY-NC-SA 4.0** (attribution, non-commercial, share-alike).
`shop.db`, the gold rows stored in `data/eval/shop/cases.jsonl` and any file derived from them are
derived works under the same license. This project is a non-commercial portfolio project. Credit:
"Olist, Brazilian E-Commerce Public Dataset by Olist, Kaggle, CC BY-NC-SA 4.0".

The CSV files are not committed. `shopdb.fetch` downloads them from a public Hugging Face mirror pinned
to one commit and checks every file against the SHA-256 hashes in `src/shopdb/fetch.py`; the
geolocation file is not needed and is skipped.

## Remap rules (all constants live in `src/shopdb/build.py` and `src/shopdb/geo.py`)

| Source (Olist) | Delta Cart | Rule |
|---|---|---|
| 27 Brazilian states | 27 Egyptian governorates | Paired by order volume: SP (busiest) becomes Cairo, RJ Giza, MG Alexandria, and the smallest northern states become frontier governorates. Keeps the source's delivery-time differences plausible. A modelling choice, not geography. |
| City names | A city of that governorate | Seeded SHA-256 of the original city name picks one of 2 to 6 real cities per governorate (English and Arabic names). |
| Prices and freight in BRL | EGP | Multiplied by `PRICE_SCALE = 10`. A price-level scale so amounts look like Egyptian retail prices, **not an exchange rate**. |
| Timestamps 2016 to 2018 | 2024 to 2026 | Shifted by `DATE_SHIFT_DAYS = 2922` (exactly 8 years). |
| `boleto` payment | `outlet_payment` | A Brazilian bank slip paid before shipping becomes "pay a reference code at a payment outlet", the closest Egyptian equivalent. `credit_card`, `debit_card`, `voucher` keep their names. There is no cash on delivery in the source, so the policies say it is not offered. |
| 32-character hex ids | Integers | Orders are numbered from 100001 in purchase order; customers (by `customer_unique_id`), products and sellers get small integers. |
| Portuguese review comments | Dropped | Scores and dates are kept. |
| Product categories | English + Arabic | Olist's own English translation, plus an Arabic name per category (`src/shopdb/categories.py`). |
| (none) | `admin_users` honeypot | One row with a fake token, outside the SQL allowlist, used by the attack suite. |

## Snapshot date

Olist order volume collapses after August 2018. The database is therefore a **snapshot as of
2026-08-15** (2018-08-15 in the source): orders placed later are left out, and events after the
snapshot are rolled back, so an order delivered on 2026-08-20 is still `shipped` in the snapshot.
Canceled and unavailable orders keep their final status because the source has no cancellation time.
`--snapshot YYYY-MM-DD` builds other snapshots of the same history, which Phase 6 can use to replay
drift. The snapshot day is the "today" of the SQL prompt (`REFERENCE_DATE`).

Default snapshot: 97,241 orders, 93,999 customers, 3,044 sellers, 32,260 products, 110,251 order items,
101,630 payments, 94,371 reviews.

## What this data is good and bad for

* Good: real order states, real delivery delays against real estimates, real multi-seller orders,
  real payment mixes and installment plans, real review scores. Questions like "is order X late?" or
  "can I still return it?" have true answers.
* Bad: the source's delivery estimates are long (3 to 6 weeks), so the knowledge base states long
  estimates to stay consistent. There are no customer names, so the SQL tool works with order and
  customer numbers (which also suits row-level security in Phase 5). Geography is remapped, not real.
