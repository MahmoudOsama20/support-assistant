"""Bitext intent -> assistant action. This is the contract the Phase 2 router is trained against.

Actions (target design): rag (answer from the knowledge base), sql (look up order data),
handoff (needs a person or an app action the assistant cannot take). ``sql_if_order`` intents need
order data when the message names an order number and policy text otherwise; the eval cases encode
the expected action per message, so the label here is only the default.
"""
from __future__ import annotations

ACTIONS = ("rag", "sql", "handoff")

INTENT_ACTION: dict[str, str] = {
    # ORDER
    "track_order": "sql",
    "cancel_order": "handoff",          # changes an order: the app or an agent does it
    "change_order": "handoff",
    "place_order": "rag",
    # DELIVERY / SHIPPING
    "delivery_period": "rag",           # sql when an order number is given
    "delivery_options": "rag",
    "change_shipping_address": "rag",   # policy: only before shipping
    "set_up_shipping_address": "handoff",
    # CANCEL / REFUND
    "check_cancellation_fee": "rag",
    "check_refund_policy": "rag",
    "get_refund": "rag",
    "track_refund": "rag",              # refund times; there is no refunds table
    # PAYMENT / INVOICE
    "check_payment_methods": "rag",
    "payment_issue": "handoff",
    "check_invoice": "sql",             # order amounts and payments
    "get_invoice": "handoff",
    # FEEDBACK / CONTACT
    "review": "rag",
    "complaint": "handoff",
    "contact_customer_service": "rag",
    "contact_human_agent": "handoff",
    # ACCOUNT / SUBSCRIPTION: no account system in this project
    "create_account": "handoff",
    "delete_account": "handoff",
    "edit_account": "handoff",
    "recover_password": "handoff",
    "registration_problems": "handoff",
    "switch_account": "handoff",
    "newsletter_subscription": "handoff",
}

# Policy intents that become order lookups when the message names an order.
SQL_IF_ORDER = frozenset({"delivery_period", "get_refund", "track_refund"})

# v1 route labels, for scoring the v1 router on Bitext utterances (handoff has no v1 equivalent).
V1_ROUTE = {"rag": "kb_question", "sql": "data_lookup", "handoff": None}
