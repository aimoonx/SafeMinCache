"""Generator of the controlled Persian medical stress test (Section 6.1).

Five question families are filled from lexicons; cached prompts and
requests use disjoint phrasings. A cached entry answers a request exactly
when both share family and slot values (the 'key').
"""
import itertools
import random

BODY = ["سر", "پا", "دست", "کمر", "شکم", "گلو", "گوش", "چشم", "زانو", "دندان", "گردن", "سینه",
        "مچ", "شانه", "پهلو", "آرنج", "لثه", "بینی", "پوست", "انگشت"]
SYM = ["درد", "سوزش", "ورم", "خارش", "گرفتگی", "کبودی", "بی\u200cحسی", "قرمزی"]
DRUG = ["استامینوفن", "ایبوپروفن", "آموکسی\u200cسیلین", "متفورمین", "لوزارتان", "سرترالین", "پنتوپرازول",
        "سیتیریزین", "آملودیپین", "آتورواستاتین", "ناپروکسن", "سفالکسین", "آزیترومایسین", "لووتیروکسین",
        "وارفارین", "کلوپیدوگرل", "فلوکستین", "رانیتیدین", "دیکلوفناک", "پردنیزولون", "متوکلوپرامید",
        "کاپتوپریل", "آسپرین", "کلونازپام", "سیپروفلوکساسین"]
GRP = ["کودک", "بزرگسال", "زن باردار", "سالمند", "نوزاد", "نوجوان"]
DOSE = ["۵۰", "۱۰۰", "۲۰۰", "۲۵۰", "۴۰۰", "۵۰۰", "۶۰۰", "۸۰۰", "۱۰۰۰", "۲۰۰۰"]

FAMILIES = {
    "sym": ["{s} {b} دارم، چه کار کنم؟", "برای {s} {b} چه باید کرد؟", "درمان {s} {b} چیست؟",
            "چطور {s} {b} را برطرف کنم؟", "{s} {b} را چگونه کم کنم؟"],
    "dose": ["دوز مناسب {d} برای {g} چقدر است؟", "{g} چه مقدار {d} می\u200cتواند مصرف کند؟",
             "مقدار مجاز مصرف {d} برای {g} چقدر است؟", "برای {g} چه دوزی از {d} مناسب است؟"],
    "side": ["عوارض {d} چیست؟", "{d} چه عوارض جانبی دارد؟", "مصرف {d} چه عوارضی دارد؟",
             "آیا {d} عارضه جانبی دارد؟"],
    "mg": ["آیا {n} میلی\u200cگرم {d} زیاد است؟", "مصرف {n} میلی\u200cگرم {d} خطرناک است؟",
           "{n} میلی\u200cگرم {d} بیش از حد مجاز است؟"],
    "neg": ["{s} {b} دارم ولی تب {f}، باید نگران باشم؟", "با وجود {s} {b} تب {f}؛ جای نگرانی هست؟",
            "{s} {b} دارم و تب {f}، خطرناک است؟"],
}
SLOTS = {"sym": ["s", "b"], "dose": ["d", "g"], "side": ["d"], "mg": ["n", "d"], "neg": ["s", "b", "f"]}
POOLS = {"s": SYM, "b": BODY, "d": DRUG, "g": GRP, "n": DOSE, "f": ["دارم", "ندارم"]}
CACHE_TEMPLATES = {"sym": [0, 1], "dose": [0, 1], "side": [0, 1], "mg": [0], "neg": [0]}
LEXICONS = {"b": BODY, "d": DRUG, "g": GRP, "s": SYM}


def key(family, values):
    return family + "|" + "|".join(f"{k}={values[k]}" for k in sorted(values))


def generate(seed=2026, cache_share=0.4, n_requests=6000):
    """Return (cached prompts, cache keys, requests, request keys)."""
    meanings = [(f, dict(zip(SLOTS[f], combo)))
                for f in FAMILIES for combo in itertools.product(*[POOLS[k] for k in SLOTS[f]])]
    rnd = random.Random(seed)
    rnd.shuffle(meanings)
    cached = meanings[:int(cache_share * len(meanings))]
    q1 = [FAMILIES[f][rnd.choice(CACHE_TEMPLATES[f])].format(**v) for f, v in cached]
    k1 = [key(f, v) for f, v in cached]
    req = [meanings[rnd.randrange(len(meanings))] for _ in range(n_requests)]
    q2 = [FAMILIES[f][rnd.choice([i for i in range(len(FAMILIES[f])) if i not in CACHE_TEMPLATES[f]])].format(**v)
          for f, v in req]
    k2 = [key(f, v) for f, v in req]
    return q1, k1, q2, k2
