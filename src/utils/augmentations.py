import random

# 🔹 Common Banglish normalization dictionary (expand gradually)
NORMALIZATION_MAP = {
    "valo": "bhalo",
    "vl": "valo",
    "khub": "khub",
    "onek": "onek",
    "baje": "baje",
    "faltu": "faltu"
}

# 🔹 Synonym-like replacements (safe ones only)
SYNONYM_MAP = {
    "bhalo": ["valo", "bhaloo"],
    "kharap": ["kharap", "khrap"],
    "onek": ["onek", "onekk"],
    "khub": ["khub", "khubb"]
}


# =========================
# 🔹 BASIC OPS
# =========================

def normalize_text(text):
    words = text.split()
    return " ".join([NORMALIZATION_MAP.get(w, w) for w in words])


def random_deletion(words, p=0.1):
    if len(words) <= 3:
        return words
    return [w for w in words if random.random() > p]


def random_swap(words, n=1):
    words = words.copy()
    for _ in range(n):
        if len(words) < 2:
            return words
        i, j = random.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    return words


def synonym_replacement(words, p=0.2):
    new_words = []
    for w in words:
        if w in SYNONYM_MAP and random.random() < p:
            new_words.append(random.choice(SYNONYM_MAP[w]))
        else:
            new_words.append(w)
    return new_words


# =========================
# 🔹 WEAK AUGMENTATION
# =========================

def weak_augment(text):
    """
    Goal: Slight noise without changing meaning
    """
    words = text.lower().split()

    # very light normalization
    words = normalize_text(" ".join(words)).split()

    # small chance of synonym replacement
    words = synonym_replacement(words, p=0.1)

    return " ".join(words)


# =========================
# 🔹 STRONG AUGMENTATION
# =========================

def strong_augment(text):
    """
    Goal: More aggressive perturbation
    while preserving sentiment
    """
    words = text.lower().split()

    # normalize first
    words = normalize_text(" ".join(words)).split()

    # apply multiple ops
    words = synonym_replacement(words, p=0.3)
    words = random_deletion(words, p=0.2)
    words = random_swap(words, n=1)

    return " ".join(words)


