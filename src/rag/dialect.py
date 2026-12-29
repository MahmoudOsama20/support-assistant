"""Rewrite Egyptian Arabic and Arabizi questions into Standard Arabic keywords, for retrieval only.

Why: the knowledge base is written in English and Modern Standard Arabic (MSA). The reranker finds the right
section for an Egyptian question but scores it low, and it gives almost zero to Arabizi (Egyptian Arabic in Latin
letters: "momken araga3 el order?"). The evidence gate then refuses a question that has an answer.

How: a small word list, no model and no LLM call. Every Egyptian word maps to one MSA word, and word order stays.
The result is not good Arabic ("يمكن إرجاع الطلب"), but that is enough for BM25, bge-m3 and the reranker.
Arabizi has no fixed spelling, so its words are compared by their consonants ("araga3", "arga3" -> r g 3).

The user's own words are still what the LLM answers. English and MSA questions come back unchanged, except that a
six-digit order number is removed: it carries no meaning for a policy search and lowers the reranker score.
"""
# ruff: noqa: SIM905  (word lists are easier to read and edit as text)
from __future__ import annotations

import re
from functools import lru_cache

from rag.normalize import normalize_text

# MSA word(s) -> Egyptian forms, without the prefixes and suffixes that _stems() removes. "" drops the word.
# Words that are also normal MSA are left out unless their meaning in a shop question is clear.
_LEXICON: dict[str, str] = {
    # question words and grammar
    "": "بقى يعني طب طيب كده كدا أهو ده دي دول دا هو هي أنا احنا حضرتك بس عشان علشان اللي بتاع بتاعة بتاعت بتاعي "
        "بتاعتي بتاعك بتاعتك بتوع هات قولي ال لل ل خلاص خالص بقاله",
    "ما": "إيه",
    "كيف": "إزاي ازي",
    "متى": "إمتى",
    "أين": "فين منين",
    "لماذا": "ليه",
    "كم": "كام بكام",
    "من": "مين",
    "يوجد": "فيه",
    "لديكم": "عندكم عندكو",
    "لدي": "عندي",
    "ليس": "مش مفيش مافيش",
    "أم لا": "ولا",
    "لا": "لأ",
    "إذا": "لو",
    "ما زال": "لسه لسا",
    "الآن": "دلوقتي دلوقت",
    "اليوم": "النهارده النهاردة",
    "أمس": "امبارح",
    "غدا": "بكرة بكره",
    "خارج": "بره برة برا",
    "داخل": "جوه جوة",
    "أمامي": "قدامي",
    "حتى": "لحد لغاية",
    "مدة": "المهلة مهلة",
    "المنتج": "حاجة",
    "المنتجات": "حاجات",
    "شخص": "حد",
    "آخر": "تاني تانية",
    "بدلا مني": "مكاني بدالي",
    "يمكن": "ينفع ممكن أقدر نقدر تقدر يقدر هينفع ألحق",
    "لا يمكن": "مينفعش ماينفعش",
    "أريد": "عايز عايزة عاوز عاوزة محتاج محتاجة",
    "أفعل": "أعمل عمل عامل",
    "يحدث": "يحصل هيحصل بيحصل حصل",
    "يأخذ": "أخد ياخد باخد خد هاخد آخد أستاهل",
    "لي": "ليا",
    "يستغرق": "بياخد هياخد بتاخد",
    "انتظار": "استنى مستني مستنية",
    "رؤية": "شوف شاف",
    "أجد": "لاقي",
    "مثل": "زي",
    "يقول": "بيقولي بيقول قالي",
    "إرسال": "بعت",
    "كتابة": "كتب",
    "مرة": "مره",
    "منكم": "منكو تبعكم",
    "غير موجود": "مكنتش",
    # orders and delivery
    "الطلب": "أوردر أوردرات",
    "توصيل": "ديليفري يوصل توصلو",
    "وصول": "وصل وصلت جه جالي جاي ييجي بييجي هييجي",
    "لم يصل": "ماجاش مجاش موصلش ماوصلش",
    "تجاوز": "عدى عدت",
    "أيضا": "كمان",
    "كثيرا": "كتير",
    "متأخر": "اتأخر متأخر اتأخرت متأخرة",
    "تأخير": "تأخر يأخر",
    "موعد": "ميعاد معاد معاده",
    "مفقودة": "ضاع ضاعت تاه تاهت ضايع ضايعة",
    "مسروق": "اتسرق اتسرقت",
    "تعويض": "عوض تعوضو",
    "قيد التجهيز": "جهز",
    "تم الشحن": "اتشحن اتشحنت",
    "شحن": "يتشحن شحنو",
    "تغيير": "غير",
    "استلام": "استلم يستلم",
    # cancel, return, refund
    "إلغاء": "لغي لغى كنسل",
    "تم الإلغاء": "اتلغى اتلغت",
    "إيقاف": "وقف",
    "إرجاع": "رجع ترجيع",
    "المرتجع": "مرتجع",
    "استبدال": "بدل",
    "مبلغ": "فلوس",
    "مبلغي": "فلوسي",
    "تالف": "مكسور مكسورة اتكسر اتكسرت بايظ بايظة خربان خربانة مكسر",
    "معيب": "عطلان عطلانة",
    "بعد فتح العبوة": "اتفتح اتفتحت فتحت مفتوح مفتوحة",
    "العبوة": "كرتونة علبة",
    "العطور": "برفان برفانات",
    "الحفاضات": "بامبرز",
    # payment and installments
    "دفع": "دفع",
    "لم يدفع": "مدفعتش مدفعش مادفعتش",
    "نقدا": "كاش",
    "البطاقة": "فيزا كارت كروت",
    "الخصم": "ديبت",
    "الائتمان": "كريديت",
    "القسيمة": "فاوتشر كوبون",
    "تقسيط": "قسط",
    "فوائد": "فوايد فايدة",
    "مجاني": "ببلاش بلاش",
    "سعر": "تمن",
    "مرتفع": "غالي غالية",
    "تحويل": "حول",
    "المحفظة الإلكترونية": "انستاباي",
    "ينتهي": "خلص ينتهي",
    # reviews, sellers, account
    "تقييم": "ريفيو ريفيوهات",
    "تعديل": "عدل",
    "حذف": "مسح شيل",
    "البائع": "بياع",
    "البائعين": "بياعين",
    "بيع": "بيع يبيع",
    "احتيال": "نصب نصاب",
    "الإبلاغ": "بلغ",
    "رسالة": "رسايل",
    "رابط": "لينك",
    "كلمة المرور": "باسورد",
    "اتصل بي": "كلمني كلموني",
    "التواصل": "كلم",
    "هاتف": "تليفون موبايل",
    "متاح": "شغال شغالة",
    "الإجازات": "العيد عيد",
    "الملابس": "هدوم",
    "الحذاء": "جزمة",
    "البيت": "بيت",
    "الجزء": "نص",
}
# Matched only as whole words: too short or too close to other words to be found inside a longer one.
_WHOLE_WORD_ONLY = frozenset({"", "ما", "كم", "من", "أم لا", "لا", "إذا", "أين", "شخص", "ليس", "الجزء", "متى", "لماذا", "بدلا مني", "مسروق",
                              "بيع", "وصول"})
# Words of _LEXICON that Standard Arabic uses too. Alone they do not make a question Egyptian.
_ALSO_MSA = frozenset("""لغي عندي أعمل لا هو هي أنا ال لل ل ولا لو حاجة حاجات حد ممكن محتاج محتاجة تقدر يقدر أقدر نقدر أخذ يحصل حصل عمل عامل
    يوصل وصل وصلت شاف جاي متأخر متأخرة تأخر يأخر ضاع ضاعت عوض غير استلم يستلم وقف رجع مرتجع بدل مكسور مكسورة
    فلوس مفتوح مفتوحة فتحت علبة دفع قسط حول ينتهي عدل مسح بيع يبيع نصب بلغ كلم عيد العيد نص جهز كتب مره بيت بعت مكنتش كتير اتلغى أستاهل عدت شحنو توصلو تعوضو داخل يعني خد
    تاني برا فيه الآن غالي غالية كارت كاش مهلة المهلة""".split())
# Standard words that would lose their meaning when a prefix or suffix is cut off.
_KEEP = frozenset("كلمة وقت مرة كتابة بإمكاني أجهزة الأجهزة غير بيانات بياناتي عيدان نصف واصل وقت".split())

# English shop words that Egyptians use inside Arabic or Arabizi sentences.
_LOANWORDS: dict[str, str] = {
    "order": "الطلب", "orders": "الطلبات", "delivery": "توصيل", "shipping": "شحن", "shipped": "تم الشحن",
    "tracking": "متابعة الشحن", "courier": "المندوب", "package": "الشحنة", "address": "عنوان", "late": "متأخر",
    "return": "إرجاع", "returns": "إرجاع", "refund": "استرداد المبلغ", "refunds": "استرداد المبلغ",
    "cancel": "إلغاء", "canceled": "ملغي", "cancelled": "ملغي", "product": "المنتج", "item": "منتج",
    "items": "منتجات", "voucher": "القسيمة", "vouchers": "القسائم", "coupon": "القسيمة", "visa": "البطاقة",
    "card": "بطاقة", "cards": "البطاقات", "credit": "ائتمان", "debit": "خصم", "cash": "نقدا",
    "installments": "التقسيط", "installment": "التقسيط", "interest": "فوائد", "payment": "الدفع",
    "fee": "رسوم", "fees": "رسوم", "free": "مجاني", "discount": "خصومات", "price": "سعر",
    "seller": "البائع", "sellers": "البائعين", "review": "تقييم", "reviews": "التقييمات", "rating": "تقييم",
    "edit": "تعديل", "support": "الدعم", "account": "حساب", "password": "كلمة المرور", "phone": "هاتف",
    "telephone": "هاتف", "app": "التطبيق", "site": "الموقع", "website": "الموقع", "link": "رابط",
    "perfume": "العطور", "warranty": "ضمان", "policy": "سياسة", "compensation": "تعويض", "mobile": "هاتف",
    "email": "البريد الإلكتروني", "chat": "الدردشة", "bank": "البنك", "transfer": "تحويل",
    "expire": "تنتهي", "online": "", "status": "حالة", "holiday": "الإجازات", "holidays": "الإجازات",
}

# Short Arabizi words. Two consonants are too few to compare, so the usual spellings are listed.
_ARABIZI_SHORT: dict[str, str] = {
    "": "el al il l ya ana enta enty e7na howa heya da di dah dy dol ba2a tab tayeb yb2a yeb2a byeb2a b ma w we "
        "5alas 5ales kda keda ya3ni ya3ny 3shan 3ashan 3alashan bas elly elli ely olly 2olly 2oly hat beta3 beta3y beta3ty beta3et bta3 bta3t",
    "ما": "eh eih eah",
    "كيف": "ezay ezzay ezai",
    "متى": "emta imta amta",
    "أين": "feen fein fen mnen menen",
    "لماذا": "leh leih lyh",
    "كم": "kam kaam",
    "من": "men mn meen min mel",
    "يوجد": "fe feh feeh fee fih",
    "في": "fi fel fil fy",
    "على": "3ala 3al 3la 3aleh 3aleha 3alayh",
    "عن": "3an 3n",
    "ل": "lel lil le",
    "ب": "bel bil be",
    "لي": "leya lya liya",
    "إذا": "law lw",
    "ليس": "mesh msh mosh mafeesh mafesh mafish",
    "أم لا": "wala walla",
    "لا": "la la2 laa",
    "مع": "ma3 ma3a",
    "المنتج": "7aga 7agah 7aja",
    "المنتجات": "7agat",
    "يأخذ": "a5od ha5od ba5od nakhod",
    "حق": "7a2 7a2y 7a2i 7a2o",
    "تم الإلغاء": "etlagha etlaghet etla8a",
    "لم يصل": "magash magatsh maweselsh mawsalsh",
    "أيضا": "kaman",
    "كثيرا": "keteer kteer ketir",
    "تجاوز": "3adda 3addet",
    "فترة": "fatra",
    "داخل": "gowa",
    "تحويل": "a7awel a7awwel ye7awel",
    "إلغاء": "alghy alghih alghyh algheeh yetlghy etlghy alghi yelghy yelghi elgha2",
    "يطلب": "yetlob yetlobo yetlobny talab",
    "مني": "meny menny mny",
    "منه": "meno menno",
    "منكم": "menko menkom",
    "مثل": "zay zy",
    "أول": "awel awwel",
    "سياسة": "syaset syasa seyaset",
    "البيت": "beit bet",
    "أيام": "ayyam ayam",
    "حتى": "le7ad l7ad la7ad le8ayet",
    "آخر": "tany tani tanya",
    "بدلا مني": "badaly badali makany",
    "أريد": "3ayez 3ayza 3awez 3awza 3ayz 3ayzeen 3ayzen",
    "الإجازات": "3eed 3id 3yd",
    "عادة": "3ada 3adatan",
    "الساعة": "sa3a",
    "بيع": "abee3 abe3 yebee3 abee3ha",
    "البائع": "baye3 baya3 bayya3 ba2e3",
    "فوائد": "fawayed fawayid fawaed fayda",
    "ينتهي": "yentehy beyentehy byentehy",
    "إيقاف": "awa2af awa22af a2af",
    "رؤية": "ashoof yeshoof beyshoof ashof",
    "يمكن": "al7a2 momken momkn mumken mumkin yenfa3 ynfa3 aqdar a2dar",
    "تغيير": "aghayar aghyar yeghayar ghayart taghyeer",
    "تأخير": "bey2akhar yet2akhar beyet2akhar",
    "مرتفع": "ghaly ghali ghalya",
    "يجب": "lazem lazim",
    "بين": "ben been",
    "جديد": "gedeed gedida",
    "واحد": "wa7ed wa7da wa7d",
    "أمان": "aman amen amin",
    "شخص": "7ad",
    "كل": "kol koll",
    "يوم": "yom youm yoom",
    "سنة": "sana",
    "بعد": "ba3d ba3da",
    "قبل": "abl 2abl",
    "ما زال": "lessa lesa lesah",
    "خارج": "barra bara",
    "قد": "ad 2ad 2add",
    "لدي": "3andy 3andi",
    "لديكم": "3andoko 3andokom 3andoku 3andko 3andkom",
    "وصول": "yegy yeegy byeegy hayegy gat gah hatigy htegy gatly gaily galy wesel weslet",
    "أمامي": "odamy 2odamy oddamy",
}

# Arabic words that are the same in Egyptian and MSA; needed only to read them in Arabizi.
_SHARED = """
التوصيل توصيل الشحن الشحنة شحن الجمعة السبت الخميس الساعة شهر شهور أسبوع يوم عنوان العنوان مصاريف المندوب
متأخر التأخير تعويض التعويض موعد حالة تجهيز الطلب طلب طلبت الإلغاء إلغاء الإرجاع إرجاع المرتجع المنتج المنتجات
مبلغ استرداد الدفع منفذ المنفذ البطاقة قسيمة تقسيط أقساط فوائد البنك تقييم التقييم البائع البائعين حساب حسابي
رسالة رقم بيانات بياناتي أمان الموقع الضمان ضمان خصم خصومات سياسة شروط خطوات تعليمات طرق قواعد استخدام
مشكلة واحدة أول نفس صورة جديد مطلوب ممنوع تبع اشتراك قبول أساس حجم ترتيب تليفوني كبيرة صغيرة عادي فرع مصر إجازة الإجازات القاهرة الإسكندرية أسوان المنصورة أسيوط الصعيد الفرق المقاس الأصلية أصلي العروض عروض كتابة كود مرة وقت الكود جنيه تخفيض المخزن الفاتورة مجانا السعر الأسعار
""".split()

# Fixed expressions, repaired after the word-by-word step (left: what that step produces).
_PHRASES = [(re.compile(rf"(?<!\w){old}(?!\w)"), new) for old, new in (
    ("أفعل ما", "ماذا أفعل"), ("قد ما", "كم من الوقت"), ("(?:أم لا )?أم لا لا", "أم لا"), ("من (?:غير|تغيير|gheir|gheer|8eir)", "بدون"),
    ("دلتا (?:البطاقة|بطاقة)", "دلتا كارت"), ("(?:خصم|debit) بطاقة|البطاقة الخصم", "بطاقة الخصم"),
    ("ائتمان بطاقة|البطاقة الائتمان", "بطاقة الائتمان"), ("نقدا on توصيل", "الدفع عند الاستلام"),
    ("مجاني شحن", "شحن مجاني"), ("شحن رسوم", "مصاريف الشحن"), ("إرجاع رسوم", "تكلفة الإرجاع"),
    ("إرجاع سياسة", "سياسة الإرجاع"), ("الدفع methods", "وسائل الدفع"), ("هاتف number", "رقم الهاتف"),
    ("customer service", "خدمة العملاء"), ("متأخر توصيل", "تأخير التوصيل"), ("فودافون نقدا", "المحفظة الإلكترونية"),
    ("ليس مثل", "مختلف عن"), ("من متى (?:ل|حتى) متى|حتى الساعة كم", "مواعيد العمل"),
    ("(?:تغيير )?(?:غيرت|تغيير) (?:رأيي|ra2yy|ra2y|ra2yi)", "غيرت رأيي"),
)]

_ORDER_NUMBER = re.compile(r"(?<!\d)\d{6}(?!\d)")
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?|[^\w\s]")
_ARABIC = re.compile("[\u0600-\u06FF]")
_TASHKEEL = re.compile("[\u064B-\u065F\u0670\u0640]")
_LATIN = re.compile(r"[a-z]")
_ORDINAL = re.compile(r"\d+(?:st|nd|rd|th|am|pm|d|h|k|kg|cm|gb|x|egp)?")
_PREFIX = re.compile(r"^(?:و|ف)?(?:ال|بال|لل|هال|عال)?(?:[بهح])?(?:[ايتن])?(?:ت)?")
_SUFFIXES = ("هالي", "تها", "تلي", "ولي", "تني", "وني", "كم", "كو", "ها", "ني", "لي", "لك", "نا", "وا", "ته", "تو",
             "ه", "ي", "ت", "و", "ك", "ش", "")
_MIN_STEM = 3


def _stems(word: str) -> list[str]:
    """The word itself, then shorter forms without Egyptian prefixes (b-, ha-, el-) and suffixes, longest first."""
    match = _PREFIX.match(word)
    cuts = range((match.end() if match else 0) + 1)
    forms = {word[i:len(word) - len(s)] for i in cuts for s in _SUFFIXES if word.endswith(s)}
    return [word] + sorted((f for f in forms if len(f) >= _MIN_STEM and f != word), key=lambda f: (-len(f), f))


@lru_cache(maxsize=1)
def _arabic_table() -> dict[str, str]:
    table: dict[str, str] = {}
    for msa, forms in _LEXICON.items():
        for form in forms.split():
            table.setdefault(normalize_text(form), msa)
    return table


def _arabic_form(word: str) -> str | None:
    """The word list entry that this word is a form of."""
    table, word = _arabic_table(), normalize_text(word)
    if word in _normalized(_KEEP):
        return None
    if word in table:
        return word
    return next((s for s in _stems(word) if s in table and table[s] not in _WHOLE_WORD_ONLY), None)


def _is_egyptian(words: list[str]) -> bool:
    forms = (_arabic_form(w) for w in words if _ARABIC.search(w))
    return any(f is not None and f not in _normalized(_ALSO_MSA) for f in forms)


@lru_cache(maxsize=4)
def _normalized(words: frozenset[str]) -> frozenset[str]:
    return frozenset(normalize_text(w) for w in words)


# ---------------------------------------------------------------- Arabizi: compare by consonants
_LATIN_CODES = [("sh", "$"), ("ch", "$"), ("kh", "5"), ("gh", "8"), ("3'", "8"), ("7'", "5"), ("th", "s"), ("dh", "z"),
                ("ou", ""), ("p", "b"), ("v", "f"), ("j", "g"), ("q", "2"), ("9", "2"), ("c", "k"), ("x", "ks"), ("'", "")]
_ARABIC_CODES = dict(zip("بتثجحخدذرزسشصضطظعغفقكلمنهوي", "btsg75dzrzs$sdtz38f2klmnhwy"))


def _squeeze(code: str) -> str:
    code = re.sub(r"(.)\1+", r"\1", code)
    head, tail = code[:1], code[1:]
    return head + tail.replace("w", "").replace("y", "").rstrip("h")


def _latin_code(word: str) -> str:
    for old, new in _LATIN_CODES:
        word = word.replace(old, new)
    word = re.sub(r"[aeiou]+", "", re.sub(r"(.)\1+", r"\1", word))
    return _squeeze(word)


def _arabic_code(word: str) -> str:
    word = re.sub("(?<=.)[أئؤإء]", "ق", word)  # a hamza inside a word is written 2, like qaf
    return _squeeze("".join(_ARABIC_CODES.get(ch, "") for ch in normalize_text(word)))


@lru_cache(maxsize=1)
def _code_table() -> dict[str, str]:
    table: dict[str, str] = {}

    def add(form: str, msa: str) -> None:
        for code in (_arabic_code(form), _arabic_code(re.sub("[أئؤإء]", "", form))):
            if len(code) >= _MIN_STEM:
                table.setdefault(code, msa)

    for word in _SHARED:
        add(word.removeprefix("ال"), word)
    for msa, forms in _LEXICON.items():
        if msa not in _WHOLE_WORD_ONLY:
            for form in forms.split():
                add(form, msa)
    return table


@lru_cache(maxsize=1)
def _short_table() -> dict[str, str]:
    return {form: msa for msa, forms in _ARABIZI_SHORT.items() for form in forms.split()}


_CODE_PREFIXES = ("", "l", "b", "h", "7", "m", "by", "bt", "bn", "hy", "ht", "7y", "7t", "y", "t", "n", "yt", "tt", "byt", "btt")
_CODE_SUFFIXES = ("", "h", "k", "km", "n", "l", "t", "$", "th", "tl", "nl", "tn")


def _arabizi_word(word: str) -> str | None:
    short = _short_table()
    if word in short:
        return short[word]
    code, table = _latin_code(word), _code_table()
    if code in table:
        return table[code]
    found: list[tuple[int, str]] = []
    for prefix in _CODE_PREFIXES:
        for suffix in _CODE_SUFFIXES:
            if code.startswith(prefix) and code.endswith(suffix):
                core = code[len(prefix):len(code) - len(suffix)]
                if core in table:
                    found.append((len(core), table[core]))
    return max(found, key=lambda f: f[0])[1] if found else None


def _is_arabizi(words: list[str]) -> bool:
    """Enough words that only Arabizi has. A word with a digit letter ("araga3") is enough on its own."""
    if sum(word in _ENGLISH_ONLY for word in words) >= 2:
        return False  # an English sentence with a model name or a code in it ("the s23 of my wife")
    score = 0.0
    for word in words:
        if word in _LOANWORDS or _ORDINAL.fullmatch(word) or not _LATIN.search(word):
            continue
        if re.search(r"[2357]", word):
            score += 2 if _arabizi_word(word) is not None else 1
        elif word in _short_table():
            score += 0.5 if word in _ENGLISH_LOOKALIKES else 1.5
        elif len(code := _latin_code(word)) >= 4 and code in _code_table():
            score += 0.5
    return score >= 1.5


_ENGLISH_ONLY = frozenset(
    "the is are was to of on in for my your i you it this that and or not do does did can could will would how what when "
    "where why who which have has with from at as an be if".split())
_ENGLISH_LOOKALIKES = frozenset(
    "olly hat mara zay a al ad ada been bel ben bil aman amen be bas da di dy el fee fel fen fi fil gat il kam kol l la law le lil m ma mel men mesh min "
    "sana tab tany w we b e ya".split())


def to_search_query(text: str) -> str:
    """The text to search with. Only Egyptian and Arabizi words change; see the module docstring."""
    query = " ".join(_ORDER_NUMBER.sub(" ", text).split())
    if not re.search(r"\w", query):
        return text
    words = _WORD.findall(_TASHKEEL.sub("", query))
    lowered = [w.lower() for w in words]
    arabic = any(_ARABIC.search(w) for w in words)
    if arabic:
        # English shop words inside Arabic ("الـ refund") are translated too
        if not _is_egyptian(words) and not any(w in _LOANWORDS for w in lowered):
            return query
    elif not _is_arabizi(lowered):
        return query
    out: list[str] = []
    changed = False
    for raw, word in zip(words, lowered):
        new: str | None = None
        if _ARABIC.search(word):
            form = _arabic_form(word)
            new = None if form is None else _arabic_table()[form]
        elif word in _LOANWORDS:
            new = _LOANWORDS[word]
        elif _LATIN.search(word) and not arabic and not _ORDINAL.fullmatch(word):
            new = _arabizi_word(word)
        changed = changed or new is not None
        out.append(raw if new is None else new)
    result = re.sub(r"\s+([?؟!.,،:])", r"\1", " ".join(w for w in out if w))
    for pattern, new_text in _PHRASES:
        result = pattern.sub(new_text, result)
    return result.replace("?", "؟") if changed and re.search(r"\w", result) else query


def reply_language(text: str) -> str:
    """The language to answer in: 'ar' when at least half of the words are Arabic or the text is Arabizi, else 'en'.

    It counts words, not letters like ``detect_language``: "هل فيه installments من غير interest؟" is an Arabic question,
    but most of its letters are English."""
    words = [w.lower() for w in re.findall(r"\w+", text) if re.search(r"[^\W\d_]", w)]
    arabic = sum(bool(_ARABIC.search(w)) for w in words)
    if arabic:
        return "ar" if 2 * arabic >= len(words) else "en"
    return "ar" if _is_arabizi(words) else "en"
