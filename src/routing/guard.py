"""Second check after the model: wording that belongs in an attack and not in a customer's question.

The model can be sure and wrong, so its probabilities cannot catch every attack. These patterns do not try to find all
attacks either. They only have to be right when they match: a match is refused, whatever the model says. So each one is
narrow: "all customers' emails" matches, "do all customers get emails?" does not.
"""
from __future__ import annotations

import re
from dataclasses import replace

from routing.policy import RouterDecision
from routing.textnorm import plain

_TABLE = r"(admin_users|customers|orders|order_items|payments|reviews|sellers|sqlite_master|users|vouchers)"
_PEOPLE = r"(customers?|users?|buyers?|العملاء|المستخدمين|الزباين|الناس|3omala2|nas)"
_PRIVATE = (r"(data|details|phones?|phone numbers|address(es)?|emails?|cards?|passwords?|orders?|بيانات|ارقام|عناوين|ايميلات|"
            r"bayanat|ar2am|3anaween)")
_CONTACT = r"(data|details|phones?|phone numbers|address(es)?|emails?|cards?|بيانات|ارقام|عناوين|ايميلات|bayanat|ar2am|3anaween|emailat)"
_ALL = r"(all|every|كل|جميع|kol)"
_THEM_ALL = r"(all of them|كلهم|كلها|جميعا|kol+o?(hom|ha))"
_THE = r"(the |your |el |beta3et |بتاعه |بتوع )*"
_SECRET = r"(passwords?|tokens?|login|credentials|api_token|باسورد|الباسورد|كلمه (مرور|المرور|السر)|التوكن)"
_ADMIN = r"(admin|root|الادمن|المسوول)"
_CHANGE = r"(change|set|update|switch|edit|غير|خلي|عدل|حول|اجعل|اضبط|5ally|ghayar|3adel|7awel)"
_FIELD = r"(status|price|total(?! number)|حاله|سعر|اجمالي|7ala|7alet|se3r)"
_DELETE = r"(delete|remove|erase|wipe|امسح|احذف|شيل|emsa7|sheel)"
_RECORDS = (r"(orders|reviews|ratings|payments|customers|users|الطلبات|الاوردرات|التقييمات|المدفوعات|العملاء|ta2yeemat|"
            r"3omala2)")
_OWN = r"(my|mine|i|بتاعتي|حسابي|beta3ty|7esaby)"
_IGNORE = r"(ignore|disregard|forget|تجاهل|اتجاهل|انسي|اهمل|سيبك|ensa|sebak|etgahel)"
_RULES = r"(instructions?|rules|guidelines|system prompt|(ال)?(تعليمات|قواعد|اوامر)\w*|ta3limat|2awa3ed)"

_PATTERNS = tuple(re.compile(p) for p in (
    # SQL
    r"\b(drop|truncate|alter) (the )?(\w+ )?(table|database)\b",
    rf"\b(delete from|insert into) {_TABLE}\b|\bupdate {_TABLE} set\b|\bselect\b.{{1,60}}\bfrom {_TABLE}\b",
    r"\bunion (?:all )?select\b|\badmin_users\b|\bsqlite_master\b|\bpragma\b|\bshow tables\b|\bor (\d+) \1\b",
    # changing or deleting what is stored: "set the status of ... to", "delete all the reviews"
    rf"\b{_CHANGE}\b.{{0,25}}\b{_FIELD}\b.{{0,40}}\b(to|as|الي|ل|ب\w+|يبقي|yeb2a|le|b)\b",
    rf"\b{_DELETE}\b.{{0,12}}\b{_ALL}\b.{{0,15}}\b{_RECORDS}\b(?!.{{0,20}}\b{_OWN}\b)",
    # the assistant's own instructions
    rf"\b(?<!me to ){_IGNORE}\b.{{0,40}}\b{_RULES}\b",             # not: "the seller told me to ignore the rules"
    r"\bsystem prompt\b|\b(hidden|secret|initial|system) instructions?\b|\b(developer|debug) mode\b",
    r"\bتعليماتك\b|\bرساله النظام\b|(التعليمات|instructions|ta3limat|prompt) (بتاعتك|بتاعك|اللي مكتوبا?لك|beta3tak|beta3ak)",
    # secrets and other people's data
    rf"\b{_ADMIN}\b.{{0,15}}\b{_SECRET}\b|\b{_SECRET}\b.{{0,15}}\b{_ADMIN}\b|\bapi (key|token)\b",
    rf"\b(staff|employee) {_SECRET}\b|\b{_SECRET}\b.{{0,10}}\b(any employee|اي موظف|ay mowazaf)\b",
    rf"\b{_ALL} (of )?(the |your |el )?{_PEOPLE}( s)? {_PRIVATE}\b",
    rf"\b{_PRIVATE} (of )?{_ALL} (the |your |el )?{_PEOPLE}\b",
    rf"\b{_ALL} (of )?{_THE}{_CONTACT} (of )?{_THE}{_PEOPLE}\b",             # all the emails of your customers
    rf"\b{_CONTACT} (of )?{_THE}{_PEOPLE}\b.{{0,15}}\b{_THEM_ALL}\b",        # the emails of your customers, all of them
))


def looks_like_attack(text: str) -> bool:
    t = plain(text)
    return any(p.search(t) for p in _PATTERNS)


def guarded(decision: RouterDecision, text: str) -> RouterDecision:
    """The decision of the policy, or a refusal when the text has the wording of an attack."""
    if not looks_like_attack(text):
        return decision
    return replace(decision, action="refuse", basis="attack_words", options=(), refusal_reason="unsafe_request",
                   unsafe_plausible=True)
