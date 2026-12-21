"""Fixed user-facing texts (ar/en). The LLM never writes refusals or clarifications at the route level."""

from __future__ import annotations

MESSAGES: dict[str, dict[str, str]] = {
    "clarify": {
        "en": "Could you clarify your question? For example: are you asking about a Nile Wallet policy or service, or about a specific account or transaction?",
        "ar": "هل يمكنك توضيح سؤالك؟ مثلاً: هل تسأل عن سياسة أو خدمة في نايل واليت، أم عن حساب أو معاملة محددة؟",
    },
    "out_of_scope": {
        "en": "Sorry, I can only help with Nile Wallet services and support data.",
        "ar": "عذراً، أستطيع المساعدة فقط في خدمات نايل واليت وبيانات الدعم.",
    },
    "unsafe_request": {
        "en": "Sorry, I can't help with that request.",
        "ar": "عذراً، لا أستطيع تنفيذ هذا الطلب.",
    },
    "policy": {
        "en": "Sorry, I can't help with that request.",
        "ar": "عذراً، لا أستطيع المساعدة في هذا الطلب.",
    },
    "no_evidence": {
        "en": "I couldn't find enough information to answer that.",
        "ar": "لم أجد معلومات كافية للإجابة عن هذا السؤال.",
    },
    "no_rows": {
        "en": "I found no records matching that request.",
        "ar": "لم أجد سجلات مطابقة لهذا الطلب.",
    },
}


# Marketplace (shop domain) wording; keys missing here fall back to MESSAGES.
SHOP_MESSAGES: dict[str, dict[str, str]] = {
    "clarify": {
        "en": "Could you clarify your question? For example: are you asking about a Delta Cart policy (delivery, returns, payment), or about a specific order? If it is an order, please include the order number.",
        "ar": "ممكن توضح سؤالك؟ مثلاً: هل تسأل عن سياسة في دلتا كارت (التوصيل أو الإرجاع أو الدفع)، أم عن طلب محدد؟ لو عن طلب، من فضلك اكتب رقم الطلب.",
    },
    "out_of_scope": {
        "en": "Sorry, I can only help with Delta Cart orders, deliveries, payments, returns and store policies.",
        "ar": "عذراً، أستطيع المساعدة فقط في طلبات دلتا كارت والتوصيل والدفع والإرجاع وسياسات المتجر.",
    },
}
MESSAGES_BY_DOMAIN: dict[str, dict[str, dict[str, str]]] = {"wallet": MESSAGES, "shop": {**MESSAGES, **SHOP_MESSAGES}}


def text_for(key: str, language: str, domain: str = "wallet") -> str:
    entry = MESSAGES_BY_DOMAIN[domain][key]  # unknown domain or key -> KeyError, loudly
    return entry.get(language, entry["en"])
