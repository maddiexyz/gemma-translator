"""Web-app channels: English (the recognised source) plus the 10 NLLB-200 target languages.

Channel ids are the ones the pipeline already uses: 'en' for the ASR text and the NLLB codes of
s2st.mt_nllb_ort2.TARGETS for the translations. The index of a channel in CHANNELS is what the
binary audio header carries (1 byte), so the order is part of the wire protocol (version 1).

native  - autonym shown on the language picker
bcp47   - tag used for the HTML lang attribute and for picking a browser (Web Speech API) voice
dir     - text direction of the script
font    - bundled font family (server/static/fonts) that renders the script when a browser lacks it
"""

CHANNELS = [
    # id          English name   native name        bcp47     dir    script         bundled font
    ("en",       "English",     "English",         "en-US", "ltr", "Latin",       None),
    ("npi_Deva", "Nepali",      "नेपाली",           "ne-NP", "ltr", "Devanagari",  "Noto Sans Devanagari"),
    ("dzo_Tibt", "Dzongkha",    "རྫོང་ཁ",            "dz-BT", "ltr", "Tibetan",     "Noto Serif Tibetan"),
    ("urd_Arab", "Urdu",        "اردو",            "ur-PK", "rtl", "Arabic",      "Noto Nastaliq Urdu"),
    ("afr_Latn", "Afrikaans",   "Afrikaans",       "af-ZA", "ltr", "Latin",       None),
    ("swh_Latn", "Swahili",     "Kiswahili",       "sw-KE", "ltr", "Latin",       None),
    ("fra_Latn", "French",      "Français",        "fr-FR", "ltr", "Latin",       None),
    ("zsm_Latn", "Malay",       "Bahasa Melayu",   "ms-MY", "ltr", "Latin",       None),
    ("mya_Mymr", "Burmese",     "မြန်မာ",            "my-MM", "ltr", "Myanmar",     "Noto Sans Myanmar"),
    ("sin_Sinh", "Sinhala",     "සිංහල",            "si-LK", "ltr", "Sinhala",     "Noto Sans Sinhala"),
    ("vie_Latn", "Vietnamese",  "Tiếng Việt",      "vi-VN", "ltr", "Latin",       None),
]

IDS = [c[0] for c in CHANNELS]
INDEX = {c[0]: i for i, c in enumerate(CHANNELS)}
TARGETS = IDS[1:]          # must equal s2st.mt_nllb_ort2.TARGETS (checked by server/tests)
EN = "en"

# Accepted spellings in ?lang= (ISO 639-1, ISO 639-3, NLLB code, any case).
_ALIASES = {
    "en": "en", "eng": "en", "eng_latn": "en", "english": "en",
    "ne": "npi_Deva", "npi": "npi_Deva", "nep": "npi_Deva",
    "dz": "dzo_Tibt", "dzo": "dzo_Tibt",
    "ur": "urd_Arab", "urd": "urd_Arab",
    "af": "afr_Latn", "afr": "afr_Latn",
    "sw": "swh_Latn", "swh": "swh_Latn", "swa": "swh_Latn",
    "fr": "fra_Latn", "fra": "fra_Latn", "fre": "fra_Latn",
    "ms": "zsm_Latn", "zsm": "zsm_Latn", "msa": "zsm_Latn", "may": "zsm_Latn",
    "my": "mya_Mymr", "mya": "mya_Mymr", "bur": "mya_Mymr",
    "si": "sin_Sinh", "sin": "sin_Sinh",
    "vi": "vie_Latn", "vie": "vie_Latn",
}
for _i in IDS:
    _ALIASES[_i.lower()] = _i


def resolve(lang):
    """Return the canonical channel id for an accepted spelling, else None."""
    if not lang:
        return None
    return _ALIASES.get(str(lang).strip().lower())


def info():
    """Channel list as sent to browsers (/api/info and the hello message)."""
    return [{"id": c[0], "index": i, "name": c[1], "native": c[2], "bcp47": c[3], "dir": c[4],
             "script": c[5], "font": c[6]} for i, c in enumerate(CHANNELS)]
