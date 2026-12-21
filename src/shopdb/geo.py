"""Brazilian state -> Egyptian governorate, and Egyptian cities per governorate.

States are paired with governorates in order of order volume (Sao Paulo, the busiest state, becomes
Cairo; the smallest northern states become remote governorates), so delivery-time differences in the
source data stay plausible after the remap. The pairing is a documented modelling choice, not geography.
"""
from __future__ import annotations

from typing import NamedTuple


class Governorate(NamedTuple):
    name: str
    name_ar: str
    region: str
    cities: tuple[tuple[str, str], ...]  # (English, Arabic)


REGIONS = {
    "greater_cairo": "القاهرة الكبرى",
    "alexandria_delta": "الإسكندرية والدلتا",
    "canal_sinai": "القناة وسيناء",
    "upper_egypt": "الصعيد",
    "frontier": "المحافظات الحدودية",
}

# Brazilian state code -> governorate. Ordered by the state's order count in Olist (largest first).
STATE_TO_GOVERNORATE: dict[str, Governorate] = {
    "SP": Governorate("Cairo", "القاهرة", "greater_cairo", (
        ("Nasr City", "مدينة نصر"), ("Maadi", "المعادي"), ("Heliopolis", "مصر الجديدة"),
        ("Shubra", "شبرا"), ("New Cairo", "القاهرة الجديدة"), ("Helwan", "حلوان"))),
    "RJ": Governorate("Giza", "الجيزة", "greater_cairo", (
        ("Dokki", "الدقي"), ("6th of October", "السادس من أكتوبر"), ("Sheikh Zayed", "الشيخ زايد"),
        ("Haram", "الهرم"), ("Imbaba", "إمبابة"))),
    "MG": Governorate("Alexandria", "الإسكندرية", "alexandria_delta", (
        ("Smouha", "سموحة"), ("Sidi Gaber", "سيدي جابر"), ("Miami", "ميامي"),
        ("Borg El Arab", "برج العرب"), ("Agami", "العجمي"))),
    "RS": Governorate("Dakahlia", "الدقهلية", "alexandria_delta", (
        ("Mansoura", "المنصورة"), ("Talkha", "طلخا"), ("Mit Ghamr", "ميت غمر"))),
    "PR": Governorate("Sharqia", "الشرقية", "alexandria_delta", (
        ("Zagazig", "الزقازيق"), ("10th of Ramadan", "العاشر من رمضان"), ("Belbeis", "بلبيس"))),
    "SC": Governorate("Qalyubia", "القليوبية", "greater_cairo", (
        ("Banha", "بنها"), ("Shubra El Kheima", "شبرا الخيمة"), ("Qalyub", "قليوب"), ("Obour", "العبور"))),
    "BA": Governorate("Gharbia", "الغربية", "alexandria_delta", (
        ("Tanta", "طنطا"), ("El Mahalla El Kubra", "المحلة الكبرى"), ("Kafr El Zayat", "كفر الزيات"))),
    "DF": Governorate("Monufia", "المنوفية", "alexandria_delta", (
        ("Shebin El Kom", "شبين الكوم"), ("Menouf", "منوف"), ("Sadat City", "مدينة السادات"))),
    "ES": Governorate("Beheira", "البحيرة", "alexandria_delta", (
        ("Damanhour", "دمنهور"), ("Kafr El Dawwar", "كفر الدوار"), ("Rashid", "رشيد"))),
    "GO": Governorate("Ismailia", "الإسماعيلية", "canal_sinai", (
        ("Ismailia", "الإسماعيلية"), ("Fayed", "فايد"))),
    "PE": Governorate("Port Said", "بورسعيد", "canal_sinai", (
        ("Port Said", "بورسعيد"), ("Port Fouad", "بورفؤاد"))),
    "CE": Governorate("Damietta", "دمياط", "alexandria_delta", (
        ("Damietta", "دمياط"), ("New Damietta", "دمياط الجديدة"), ("Ras El Bar", "رأس البر"))),
    "PA": Governorate("Suez", "السويس", "canal_sinai", (
        ("Suez", "السويس"), ("Ain Sokhna", "العين السخنة"))),
    "MT": Governorate("Kafr El Sheikh", "كفر الشيخ", "alexandria_delta", (
        ("Kafr El Sheikh", "كفر الشيخ"), ("Desouk", "دسوق"), ("Baltim", "بلطيم"))),
    "MA": Governorate("Minya", "المنيا", "upper_egypt", (
        ("Minya", "المنيا"), ("Mallawi", "ملوي"), ("Samalut", "سمالوط"))),
    "MS": Governorate("Faiyum", "الفيوم", "upper_egypt", (
        ("Faiyum", "الفيوم"), ("Sinnuris", "سنورس"))),
    "PB": Governorate("Beni Suef", "بني سويف", "upper_egypt", (
        ("Beni Suef", "بني سويف"), ("El Wasta", "الواسطى"))),
    "PI": Governorate("Asyut", "أسيوط", "upper_egypt", (
        ("Asyut", "أسيوط"), ("Dairut", "ديروط"), ("Manfalut", "منفلوط"))),
    "RN": Governorate("Sohag", "سوهاج", "upper_egypt", (
        ("Sohag", "سوهاج"), ("Akhmim", "أخميم"), ("Girga", "جرجا"))),
    "AL": Governorate("Qena", "قنا", "upper_egypt", (
        ("Qena", "قنا"), ("Nag Hammadi", "نجع حمادي"))),
    "SE": Governorate("Luxor", "الأقصر", "upper_egypt", (
        ("Luxor", "الأقصر"), ("Esna", "إسنا"))),
    "TO": Governorate("Aswan", "أسوان", "upper_egypt", (
        ("Aswan", "أسوان"), ("Kom Ombo", "كوم أمبو"), ("Edfu", "إدفو"))),
    "RO": Governorate("Red Sea", "البحر الأحمر", "frontier", (
        ("Hurghada", "الغردقة"), ("Safaga", "سفاجا"))),
    "AM": Governorate("Matrouh", "مطروح", "frontier", (
        ("Marsa Matrouh", "مرسى مطروح"), ("El Alamein", "العلمين"))),
    "AC": Governorate("North Sinai", "شمال سيناء", "frontier", (
        ("Arish", "العريش"), ("Bir al-Abd", "بئر العبد"))),
    "AP": Governorate("South Sinai", "جنوب سيناء", "frontier", (
        ("Sharm El Sheikh", "شرم الشيخ"), ("Dahab", "دهب"), ("El Tor", "الطور"))),
    "RR": Governorate("New Valley", "الوادي الجديد", "frontier", (
        ("Kharga", "الخارجة"), ("Dakhla", "الداخلة"))),
}
