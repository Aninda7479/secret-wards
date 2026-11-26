"""Multilingual script normalization, Devanagari-to-Latin transliteration, and phonetic keys."""
from __future__ import annotations

import re
import unicodedata

# Homoglyphs commonly used to disguise PII (Cyrillic & Greek lookalikes)
_HOMOGLYPHS = str.maketrans({
    "а": "a", "А": "A",
    "в": "b", "В": "B",
    "е": "e", "Е": "E",
    "ё": "e", "Ё": "E",
    "з": "3", "З": "3",
    "и": "u", "И": "N",
    "к": "k", "К": "K",
    "м": "m", "М": "M",
    "н": "h", "Н": "H",
    "о": "o", "О": "O",
    "р": "p", "Р": "P",
    "с": "c", "С": "C",
    "т": "t", "Т": "T",
    "у": "y", "У": "Y",
    "х": "x", "Х": "X",
    "і": "i", "І": "I",
    "ј": "j", "Ј": "J",
    "α": "a", "Α": "A",
    "β": "b", "Β": "B",
    "ε": "e", "Ε": "E",
    "ζ": "z", "Ζ": "Z",
    "η": "n", "Η": "H",
    "ι": "i", "Ι": "I",
    "κ": "k", "Κ": "K",
    "μ": "m", "Μ": "M",
    "ν": "v", "Ν": "N",
    "ο": "o", "Ο": "O",
    "ρ": "p", "Ρ": "P",
    "ς": "s", "σ": "s", "Σ": "S",
    "τ": "t", "Τ": "T",
    "υ": "u", "Υ": "Y",
    "χ": "x", "Χ": "X",
})

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad\u2060]")

# Devanagari digits -> ASCII
_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Precomposed / nukta sequences (must be matched before base consonants)
_DEVA_SPECIAL = {
    "क़": "q",
    "ख़": "kh",
    "ग़": "gh",
    "ज़": "z",
    "ड़": "r",
    "ढ़": "rh",
    "फ़": "f",
    "य़": "y",
    "क्ष": "ksh",
    "त्र": "tr",
    "ज्ञ": "gy",
    "श्र": "shr",
}

_DEVA_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "ळ": "l",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "\u0958": "q", "\u0959": "kh", "\u095a": "gh", "\u095b": "z",
    "\u095c": "r", "\u095d": "rh", "\u095e": "f", "\u095f": "y",
}

_DEVA_VOWELS = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ऑ": "o", "ऍ": "e",
}

_DEVA_MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ॉ": "o", "ॅ": "e",
}

_DEVA_SIGNS = {
    "ं": "n",
    "ँ": "n",
    "ः": "h",
}

_VIRAMA = "्"
_NUKTA = "़"
_LABIALS = set("पफबभम")

_HONORIFICS = {
    "ji", "sahab", "saheb", "saab", "bhai", "bhaiya", "bhayya",
    "didi", "behen", "behenji", "bahan", "bahanji", "amma", "ammi",
    "babu", "babuji", "chacha", "chachi", "kaka", "kaki", "dada", "dadi",
    "mama", "mami", "nana", "nani", "mata", "mataji", "sri", "shri", "smt",
    "shrimati", "kumari", "mr", "mrs", "ms", "miss", "late", "md", "mohd",
}

_NAME_STOP_TOKENS = {
    "s", "o", "d", "w", "c", "so", "do", "wo", "co", "k", "ko", "ki", "ka",
    "ke", "se", "ne", "me", "mein", "pe", "par", "hai", "hain", "tha", "thi",
    "the", "ab", "aur", "bhi", "ho", "raha", "rahe", "rahi", "gaya", "gayi",
    "vill", "village", "gram", "tehsil", "dist", "distt", "district", "mohalla",
    "ward", "house", "makan", "no", "near", "opp", "behind", "mandir", "masjid",
}


def has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def fold_digits(text: str) -> str:
    """Convert Devanagari and other Unicode decimal digits to ASCII digits."""
    out = text.translate(_DEVA_DIGITS)
    if any(ord(c) > 127 and c.isdigit() for c in out):
        out = "".join(str(unicodedata.digit(c)) if ord(c) > 127 and c.isdigit() else c for c in out)
    return out


def strip_zero_width(text: str) -> str:
    return _ZERO_WIDTH_RE.sub("", text)


def normalize_for_match(text: str) -> str:
    """NFKC + zero-width strip + homoglyph fold + Indic digits -> ASCII + diacritic-free Latin."""
    s = unicodedata.normalize("NFKC", text)
    s = strip_zero_width(s)
    s = s.translate(_HOMOGLYPHS)
    s = fold_digits(s)
    # Strip combining marks only on Latin letters, keeping Devanagari intact
    buf: list[str] = []
    for ch in s:
        if "\u0900" <= ch <= "\u097f":
            buf.append(ch)
        else:
            decomp = unicodedata.normalize("NFD", ch)
            for dc in decomp:
                if unicodedata.category(dc) != "Mn":
                    buf.append(dc)
    return " ".join("".join(buf).casefold().split())


def transliterate_devanagari_word(word: str) -> str:
    """Transliterate a single Devanagari word into Hindi-phonetic Latin with schwa deletion."""
    word = fold_digits(unicodedata.normalize("NFC", word))
    out: list[str] = []
    i = 0
    n = len(word)
    # Identify syllable blocks: each entry is (is_consonant, text, had_explicit_vowel_or_virama)
    syllables: list[tuple[bool, str, bool]] = []
    while i < n:
        ch = word[i]
        # Check 2-char conjuncts / nukta first
        matched = False
        for length in (3, 2):
            if i + length <= n and word[i:i + length] in _DEVA_SPECIAL:
                base = _DEVA_SPECIAL[word[i:i + length]]
                i += length
                if i < n and word[i] == _VIRAMA:
                    i += 1
                    syllables.append((True, base, True))
                elif i < n and word[i] in _DEVA_MATRAS:
                    vowel = _DEVA_MATRAS[word[i]]
                    i += 1
                    syllables.append((True, base + vowel, True))
                else:
                    syllables.append((True, base, False))
                matched = True
                break
        if matched:
            continue
        if ch in _DEVA_CONSONANTS:
            base = _DEVA_CONSONANTS[ch]
            i += 1
            if i < n and word[i] == _NUKTA:
                nukta_map = {"k": "q", "kh": "kh", "g": "gh", "j": "z", "d": "d", "dh": "dh", "ph": "f", "y": "y"}
                base = nukta_map.get(base, base)
                i += 1
            if i < n and word[i] == _VIRAMA:
                i += 1
                syllables.append((True, base, True))
            elif i < n and word[i] in _DEVA_MATRAS:
                vowel = _DEVA_MATRAS[word[i]]
                i += 1
                syllables.append((True, base + vowel, True))
            else:
                syllables.append((True, base, False))
        elif ch in _DEVA_VOWELS:
            syllables.append((False, _DEVA_VOWELS[ch], True))
            i += 1
        elif ch in _DEVA_MATRAS:
            syllables.append((False, _DEVA_MATRAS[ch], True))
            i += 1
        elif ch in _DEVA_SIGNS:
            sign = _DEVA_SIGNS[ch]
            if ch in ("ं", "ँ") and i + 1 < n and word[i + 1] in _LABIALS:
                sign = "m"
            syllables.append((False, sign, True))
            i += 1
        elif ch == _VIRAMA or ch == _NUKTA:
            i += 1
        elif ch == "।":
            syllables.append((False, ".", True))
            i += 1
        else:
            syllables.append((False, ch, True))
            i += 1

    # Hindi schwa deletion rule:
    # - Never emit inherent 'a' at the end of a multi-syllable word
    # - Emit inherent 'a' at word start / after virama-less consonant unless medial VCV drop applies
    m = len(syllables)
    for idx, (is_cons, seg, explicit) in enumerate(syllables):
        out.append(seg)
        if is_cons and not explicit:
            is_last = idx == m - 1
            # Keep final 'a' only if word is a single bare consonant
            if is_last and m > 1:
                continue
            # Medial schwa drop: CV1 C2 V2 where V1 is explicit vowel/matra and next is consonant+vowel
            if 0 < idx < m - 1:
                prev_explicit = syllables[idx - 1][2]
                next_is_cons, _, next_explicit = syllables[idx + 1]
                # Keep schwa before signs (anusvara) or if previous was consonant with virama
                next_is_sign = syllables[idx + 1][1] in ("n", "m", "h") and not syllables[idx + 1][0]
                if prev_explicit and not next_is_sign and next_is_cons and next_explicit and idx + 1 < m:
                    # Drop medial schwa in >= 3-syllable words like par-va-ti -> parvati, dur-ga-mau -> durgamau
                    if m >= 3:
                        continue
            out.append("a")
    return "".join(out)


def transliterate_to_latin(text: str) -> str:
    """Transliterate any Devanagari spans in text into Latin while preserving Latin tokens."""
    if not has_devanagari(text):
        return fold_digits(text)
    parts = re.split(r"([\u0900-\u097f]+)", text)
    out: list[str] = []
    for p in parts:
        if not p:
            continue
        if has_devanagari(p):
            out.append(transliterate_devanagari_word(p))
        else:
            out.append(fold_digits(p))
    return "".join(out)


_NAME_PREFIX_ALIASES = {
    "md": "mohammad",
    "mohd": "mohammad",
    "mohammad": "mohammad",
    "mohammed": "mohammad",
    "muhammad": "mohammad",
    "muhammed": "mohammad",
    "km": "kumari",
}


def canonicalize_name_tokens(name: str, drop_honorifics: bool = True) -> list[str]:
    """Return normalized Latin tokens for a Latin, Hinglish, or Devanagari name."""
    lat = transliterate_to_latin(name)
    lat = normalize_for_match(lat)
    raw_tokens = re.findall(r"[a-z]+", lat)
    tokens: list[str] = []
    for tok in raw_tokens:
        if drop_honorifics and tok in _HONORIFICS:
            # Keep "mohammad" aliases if prefix of full name? Actually normalize md/mohd -> mohammad!
            if tok in _NAME_PREFIX_ALIASES:
                tokens.append(_NAME_PREFIX_ALIASES[tok])
            continue
        if tok in _NAME_PREFIX_ALIASES:
            tokens.append(_NAME_PREFIX_ALIASES[tok])
        else:
            tokens.append(tok)
    return tokens


def phonetic_key(token: str) -> str:
    """Indian-name-aware phonetic skeleton for cross-script & spelling-variant matching."""
    t = transliterate_to_latin(token).lower()
    t = re.sub(r"[^a-z]", "", t)
    if not t:
        return ""
    if t in _NAME_PREFIX_ALIASES:
        t = _NAME_PREFIX_ALIASES[t]
    # Normalize common Indian spelling equivalents
    t = t.replace("ph", "f")
    t = t.replace("qu", "k").replace("q", "k")
    t = t.replace("z", "j")
    t = t.replace("w", "v")
    t = t.replace("sh", "s")
    t = t.replace("chh", "c").replace("ch", "c")
    t = t.replace("kh", "k").replace("gh", "g").replace("bh", "b").replace("dh", "d").replace("th", "t")
    t = t.replace("ey", "e").replace("ay", "e")
    if len(t) > 3 and t.endswith("ya"):
        t = t[:-2] + "a"
    t = t.replace("ee", "i").replace("ea", "i").replace("ie", "i").replace("ei", "i")
    t = t.replace("oo", "u").replace("ou", "o").replace("au", "o")
    t = t.replace("aa", "a")
    # Collapse consecutive duplicate letters
    t = re.sub(r"(.)\1+", r"\1", t)
    if len(t) <= 2:
        return t
    # Keep initial vowel if word starts with vowel, strip internal short vowels a/e/i/o/u, keep consonant skeleton
    head = t[0]
    body = re.sub(r"[aeiouy]", "", t[1:])
    # Collapse duplicates again after vowel removal
    res = re.sub(r"(.)\1+", r"\1", head + body)
    return res


def name_phonetic_signature(name: str) -> tuple[str, ...]:
    toks = canonicalize_name_tokens(name, drop_honorifics=True)
    return tuple(phonetic_key(t) for t in toks if phonetic_key(t))
