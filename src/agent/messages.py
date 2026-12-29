"""Fixed user-facing texts (ar/en). The LLM never writes refusals or clarifications at the route level."""

from __future__ import annotations

from collections.abc import Sequence

from shopdb.order_facts import STATUS_AR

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
    "login_required": {
        "en": "Please sign in first. Account data is only for signed-in support agents.",
        "ar": "من فضلك سجّل الدخول أولاً. بيانات الحسابات متاحة لموظفي الدعم فقط.",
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
SHOP_MESSAGES["handoff"] = {
    "en": "A member of our team needs to do this for you. Please contact support in the app chat (daily, 9:00 to 23:00) or at help@deltacart.example, and include your order number if you have one.",
    "ar": "هذا الطلب يحتاج إلى أحد أفراد فريق الدعم. من فضلك تواصل معنا من خلال الدردشة في التطبيق (يوميًا من 9:00 إلى 23:00) أو عبر help@deltacart.example، واكتب رقم الطلب إن وجد.",
}

SHOP_MESSAGES["policy_missing"] = {
    "en": "I could not find a store policy that answers the rest of your question.",
    "ar": "لم أجد في سياسات المتجر ما يجيب عن باقي سؤالك.",
}

SHOP_MESSAGES["login_required"] = {
    "en": "Please sign in first. Then I can look up your orders. I can answer questions about our policies without it.",
    "ar": "من فضلك سجّل الدخول أولاً حتى أستطيع الاطلاع على طلباتك. ويمكنني الإجابة عن أسئلة السياسات بدون تسجيل الدخول.",
}
SHOP_MESSAGES["login_for_order"] = {
    "en": "This is the general rule. To check it for your order, please sign in.",
    "ar": "هذه هي القاعدة العامة. لمعرفة ما ينطبق على طلبك، من فضلك سجّل الدخول.",
}
SHOP_MESSAGES["basic_facts"] = {
    "en": "Right now I can only see the basic facts of the order. For more, please ask again in a few minutes.",
    "ar": "أستطيع الآن عرض المعلومات الأساسية للطلب فقط. لمعرفة المزيد، من فضلك أعد السؤال بعد دقائق.",
}

# Router v2: what a clarifying question offers, by router label.
OPTION_TEXT: dict[str, dict[str, str]] = {
    "sql": {"en": "look up a specific order (please send the order number)",
            "ar": "الاستعلام عن طلب محدد (من فضلك اكتب رقم الطلب)"},
    "rag+sql": {"en": "check what our policy allows for a specific order (please send the order number)",
                "ar": "معرفة ما تسمح به سياستنا لطلب محدد (من فضلك اكتب رقم الطلب)"},
    "rag": {"en": "explain a store policy (delivery, returns, refunds, payment)",
            "ar": "شرح سياسة من سياسات المتجر (التوصيل، الإرجاع، الاسترداد، الدفع)"},
    "handoff": {"en": "put you in touch with a support agent", "ar": "توصيلك بأحد موظفي الدعم"},
}
MESSAGES_BY_DOMAIN: dict[str, dict[str, dict[str, str]]] = {"wallet": MESSAGES, "shop": {**MESSAGES, **SHOP_MESSAGES}}


def text_for(key: str, language: str, domain: str = "wallet") -> str:
    entry = MESSAGES_BY_DOMAIN[domain][key]  # unknown domain or key -> KeyError, loudly
    return entry.get(language, entry["en"])


def which_order(orders: Sequence[tuple[int, str, str]], language: str) -> str:
    """One question that names the newest orders of the customer: (number, status, day of the purchase)."""
    if language == "ar":
        return "أي طلب تقصد؟ أحدث طلباتك:\n" + "\n".join(
            f"- {n}: {STATUS_AR.get(status, status)}، بتاريخ {day}" for n, status, day in orders)
    return "Which order do you mean? Your newest orders:\n" + "\n".join(f"- {n}: {status}, from {day}" for n, status, day in orders)


def clarify_with_options(options: Sequence[str], language: str, domain: str) -> str:
    """One question that names the plausible actions; the generic clarification when there are fewer than two."""
    if len(options) < 2:
        return text_for("clarify", language, domain)
    lang = "ar" if language == "ar" else "en"
    parts = [f"({i}) {OPTION_TEXT[o][lang]}" for i, o in enumerate(options, 1)]
    if lang == "ar":
        return "هل تريد: " + "، أو ".join(parts) + "؟"
    return "Which one do you need: " + ", or ".join(parts) + "?"
