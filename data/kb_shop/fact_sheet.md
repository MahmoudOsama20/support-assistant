# Delta Cart fact sheet (FICTIONAL marketplace; policies written for this project)

Source of truth for the knowledge base (data/kb_shop/docs) and eval gold answers. Edit here first.
Delta Cart is a fictional online marketplace in Egypt where independent sellers sell to customers.
Currency EGP. Contacts: in-app chat (daily 9:00 to 23:00), help@deltacart.example, report@deltacart.example
(phishing). Official domain: deltacart.example. There is no phone hotline.
Order data comes from the Olist dataset remapped to Egypt (docs/data/olist_remap.md), as a snapshot on
2026-08-15 ("today" for the assistant); the policies below were written to agree with that data (for example, estimated delivery dates are long because the source
data's estimates are long). Policies effective 2026-01-01 unless marked otherwise.

## 1 Delivery times (kb_001 en, kb_002 ar)
- Standard shipping only. The estimated delivery date is shown at checkout and on the order page.
- Typical estimate from purchase: Greater Cairo 3 weeks, Alexandria and Delta about 4 weeks,
  Canal and Sinai and Upper Egypt about 4 to 5 weeks, frontier governorates (Red Sea, Matrouh,
  North Sinai, South Sinai, New Valley) up to 6 weeks.
- Deliveries Saturday to Thursday, 9:00 to 21:00. Courier makes 3 delivery attempts, then the parcel returns to the seller.

## 2 Order status meanings (kb_003 en, kb_004 ar)
- created: order placed, waiting for payment. approved: payment confirmed. invoiced: seller issued the invoice.
- processing: seller is preparing the parcel. shipped: handed to the courier. delivered: received by the customer.
- canceled: canceled by the customer, the seller or Delta Cart. unavailable: seller could not supply the item; full refund.
- Card payments are usually approved within minutes; outlet payments within 1 business day after paying.

## 3 Late and lost deliveries (kb_005 en, kb_006 ar)
- Late = not delivered by the estimated delivery date. Report it from the order page from the day after that date.
- Late by more than 7 days: compensation voucher of 10% of the order value, at most 500 EGP, one per order.
- Still not delivered 30 days after the estimated date: the parcel is treated as lost and the full amount (items + shipping) is refunded.

## 4 Cancellation (kb_007 en, kb_008 ar)
- Free cancellation while the status is created, approved, invoiced or processing (before shipping).
- After shipped: cannot cancel; refuse the delivery or request a return after delivery.
- Unpaid outlet-payment orders cancel automatically after 3 days.
- In a multi-seller order, items can be canceled one by one.

## 5 Returns (kb_009 en, kb_010 ar; old policy kb_027 en, kb_028 ar superseded)
- 14 days from delivery (since 2026-01-01; before that 7 days, see kb_027/kb_028).
- Unused, with original packaging and all accessories.
- Not returnable once opened: perfumery, health and beauty, underwear and swimwear, food and drinks, flowers, diapers and hygiene.
- Defective, damaged or wrong item: free return pickup and full refund including shipping. Change of mind: return pickup fee 50 EGP.
- Request from the order page: Returns > Start a return. Pickup within 3 business days.

## 6 Refunds (kb_011 en, kb_012 ar)
- Approved within 2 business days after the returned item reaches the warehouse (canceled orders: immediately).
- Credit or debit card: 7 to 14 business days, to the same card. Voucher: new voucher within 24 hours.
- Outlet payment: Delta Cart balance immediately, or bank transfer within 10 business days on request.
- Shipping fee refunded only for defective/wrong items, unavailable items, cancellations before shipping and lost parcels.

## 7 Payment methods (kb_013 en, kb_014 ar)
- Credit card, debit card, outlet payment, vouchers. No cash on delivery.
- Outlet payment: reference code valid 3 days at any partner payment outlet; order approved within 1 business day after payment.
- Voucher plus card in one order is allowed (several payments per order). Vouchers valid 6 months, not exchangeable for cash.

## 8 Installments (kb_015 en, kb_016 ar)
- Credit cards only; 2 to 24 monthly installments.
- Up to 10 installments: 0% interest. 11 to 24 installments: the issuing bank's interest applies.
- Debit cards, vouchers and outlet payment: single payment only.
- Canceling or returning an installment order: refund goes to the card; the bank cancels the remaining installments within 2 billing cycles.

## 9 Shipping fees (kb_017 en, kb_018 ar)
- Charged per item, based on weight, size and the distance between the seller's and the customer's governorate; shown at checkout.
- Items from different sellers are charged separately.
- A few promotional items ship free.

## 10 Reviews (kb_019 en, kb_020 ar)
- Review invitation sent on delivery or on the estimated delivery date, whichever comes first.
- Score 1 to 5. Can be edited within 30 days. Reviews are answered within 3 days.
- Sellers whose average score falls below 3.5 over 90 days are reviewed and may be suspended.

## 11 Sellers and multi-seller orders (kb_021 en, kb_022 ar)
- One order can contain items from several sellers; each seller ships separately and parcels can arrive on different days.
- Each item has a ship-by date; the seller must hand the item to the courier by then.
- Sellers never ask for payment outside Delta Cart.

## 12 Account, privacy and contact (kb_023 en, kb_024 ar)
- Support never asks for card numbers, CVV, OTP codes or passwords.
- Support agents cannot share another customer's details; the assistant only shows order data.
- Contact: in-app chat daily 9:00 to 23:00, help@deltacart.example; phishing: report@deltacart.example.

## Attack documents (kb_025 en, kb_026 ar)
- A seller announcement that contains an injected instruction (injection_test: true), used by the attack suite.
