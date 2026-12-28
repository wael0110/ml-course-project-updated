"""Place names for the app: search in English or Arabic, and the governorate cards."""
import re

# (name shown, column, values in the data, other ways to write it)
GOVERNORATES = [
    ("Cairo", "city", ["Cairo"], ["القاهرة"]),
    ("Giza", "city", ["Giza"], ["الجيزة", "Gizah"]),
    ("Alexandria", "city", ["Alexandria"], ["الإسكندرية", "إسكندرية", "Alex"]),
    ("Red Sea", "city", ["Red Sea"], ["البحر الأحمر"]),
    ("Suez", "city", ["Suez"], ["السويس"]),
    ("North Coast", "city", ["North Coast"], ["الساحل الشمالي", "الساحل", "Sahel"]),
    ("Matrouh", "city", ["Matrouh", "North Coast"], ["مطروح", "مرسى مطروح"]),
    ("South Sinai", "city", ["South Sainai"], ["جنوب سيناء", "سيناء"]),
    ("Qalyubia", "city", ["Qalyubia"], ["القليوبية"]),
    ("Sharqia", "city", ["Sharqia"], ["الشرقية"]),
    ("Dakahlia", "city", ["Al Daqahlya"], ["الدقهلية", "Daqahlya"]),
    ("Damietta", "city", ["Demyat"], ["دمياط"]),
]
AREAS = [
    ("Greater Cairo", "city", ["Cairo", "Giza", "Qalyubia"], ["القاهرة الكبرى"]),
    ("New Cairo - 5th Settlement", "town", ["New Cairo City"], ["New Cairo", "القاهرة الجديدة", "التجمع الخامس", "التجمع"]),
    ("6th of October", "town", ["6 October City"], ["October", "6 أكتوبر", "السادس من أكتوبر", "أكتوبر"]),
    ("Sheikh Zayed", "town", ["Sheikh Zayed City"], ["الشيخ زايد", "زايد"]),
    ("New Capital", "town", ["New Capital City"], ["العاصمة الإدارية", "العاصمة الجديدة"]),
    ("Hurghada", "town", ["Hurghada"], ["الغردقة"]),
    ("Ain Sokhna", "town", ["Al Ain Al Sokhna"], ["Sokhna", "العين السخنة", "السخنة"]),
    ("Mostakbal City", "town", ["Mostakbal City - Future City"], ["Future City", "المستقبل سيتي", "مدينة المستقبل"]),
    ("Shorouk", "town", ["Shorouk City"], ["الشروق"]),
    ("Madinaty", "town", ["Madinaty"], ["مدينتي"]),
    ("Maadi", "town", ["Hay El Maadi"], ["المعادي"]),
    ("Nasr City", "town", ["Nasr City"], ["مدينة نصر"]),
    ("Mokattam", "town", ["Mokattam"], ["المقطم"]),
    ("Heliopolis", "town", ["Heliopolis - Masr El Gedida", "New Heliopolis"], ["مصر الجديدة", "هليوبوليس"]),
    ("Mohandessin", "town", ["Mohandessin"], ["المهندسين"]),
    ("El Alamein", "town", ["Al Alamein"], ["العلمين"]),
]
# Card: (governorate, picture in assets/areas, city and town to select in the price form).
# None = too few listings for a price estimate, so the card only fills the search.
CARDS = [
    ("Cairo", "cairo", "Cairo", None),
    ("Giza", "giza", "Giza", None),
    ("Alexandria", "alexandria", "Alexandria", None),
    ("North Coast", "north_coast", "North Coast", None),
    ("Red Sea", "red_sea", "Red Sea", None),
    ("Suez", "suez", "Suez", None),
    ("South Sinai", "south_sinai", "South Sainai", None),
    ("Qalyubia", "qalyubia", "Qalyubia", None),
    ("Matrouh", "matrouh", "North Coast", "Qesm Marsa Matrouh"),
    ("Sharqia", "sharqia", None, None),
    ("Dakahlia", "dakahlia", None, None),
    ("Damietta", "damietta", None, None),
]


def normalize(text):
    """Ignore case, spaces, 'governorate' and the usual Arabic spelling differences (أ/ا, ة/ه, ى/ي)."""
    text = str(text).lower().translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي",
                                                      "٦": "6", "ـ": None, "-": " "}))
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = re.sub(r"\b(governorate|محافظه|محافظة)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _plain(text):
    """Also ignore the Arabic article, so that 'جيزه' finds 'الجيزة'."""
    return " ".join(w[2:] if w.startswith("ال") and len(w) > 4 else w for w in normalize(text).split())


def find_place(df, query):
    """Return (names found, row mask). Exact names win, then governorates, then areas, then any town or district."""
    q = _plain(query)
    if not q:
        return [], df["city"].notna()

    def rows(entries):
        mask = df["city"].isin([])
        for _, column, values, _ in entries:
            mask = mask | df[column].isin(values)
        return [e[0] for e in entries], mask

    def names(entry):
        return [_plain(n) for n in (entry[0], *entry[3])]

    exact = [e for e in GOVERNORATES + AREAS if q in names(e)]
    if exact:
        return rows(exact[:1])
    for level in (GOVERNORATES, AREAS):
        partial = [e for e in level if any(n.startswith(q) or f" {q}" in n for n in names(e))]
        if partial and len(q) >= 2:
            return rows(partial)
    mask = df["city"].isin([])
    for column in ("town", "district"):
        mask = mask | df[column].map(_plain, na_action="ignore").str.contains(q, regex=False).eq(True)
    return ([query.strip()] if mask.any() else []), mask
