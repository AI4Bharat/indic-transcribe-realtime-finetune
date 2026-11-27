"""Native-script sample sentences per language for the zero-<unk> gate.

Sentences are plain declarative statements. Sentence-final punctuation is the
ASCII full stop: the released multilingual tokenizer maps U+0964 (danda), U+06D4,
curly quotes and several other punctuation marks to <unk>, so those are *not*
valid in training targets (see README, "Tokenizer findings").

Confidence: entries marked LOW were written by a non-native author; they are short,
simple and only exercise the script/tokenizer, not linguistic correctness.
"""

NATIVE = {
    "as": "মোৰ নাম ৰাহুল আৰু মই গুৱাহাটীত থাকো.",
    "bn": "আমি আজ সকালে বাজারে গিয়েছিলাম.",
    "brx": "आं बाजारआव थांनाय.",  # LOW
    "doi": "मेरा नां राकेश ऐ.",  # LOW
    "gu": "આજે હવામાન ખૂબ સારું છે.",
    "hi": "आज मौसम बहुत अच्छा है.",
    "kn": "ನಾನು ಇಂದು ಬೆಳಿಗ್ಗೆ ಮಾರುಕಟ್ಟೆಗೆ ಹೋದೆ.",
    "ks": "میٲنۍ ناو چھُ راہُل.",  # LOW (combining marks preserved on purpose)
    "kok": "माका कोंकणी येता.",
    "mai": "हमर नाम राहुल अछि.",
    "ml": "ഞാൻ ഇന്ന് രാവിലെ ചന്തയിൽ പോയി.",
    "mni": "ꯑꯩꯒꯤ ꯃꯤꯡ ꯔꯥꯍꯨꯜ ꯑꯣꯢ.",  # LOW
    "mr": "आज हवामान खूप चांगले आहे.",
    "ne": "मेरो नाम राहुल हो.",
    "or": "ମୁଁ ଆଜି ସକାଳେ ବଜାରକୁ ଯାଇଥିଲି.",
    "pa": "ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਵਧੀਆ ਹੈ.",
    "sa": "अहं विद्यालयं गच्छामि.",
    "sat": "ᱡᱚᱦᱟᱨ ᱟᱢ ᱪᱮᱫ ᱠᱚᱨᱟ.",  # LOW
    "sd": "هي منهنجو گهر آهي.",  # LOW; restricted to letters the released tokenizer covers (see SD_STANDARD)
    "ta": "நான் இன்று காலை சந்தைக்குச் சென்றேன்.",
    "te": "నేను ఈ రోజు ఉదయం బజారుకు వెళ్లాను.",
    "ur": "آج موسم بہت اچھا ہے.",
    "en": "The weather is very nice today.",
    "bho": "हमार नाम राहुल ह.",  # LOW
    "bhb": "म्हारो नाम राहुल छे.",  # LOW
    "hne": "मोर नाम राहुल हे.",  # LOW
    "bgc": "मेरा नाम राहुल सै.",  # LOW
}

# Flex ITN (mixed-script): native words + Latin English words + ASCII numerals.
ITN = {
    "hi": "मैंने कल 5 बजे 3 files upload कीं.",
    "bn": "আমি 3 টা file upload করেছি.",
    "ta": "நான் நேற்று 5 மணிக்கு 3 files upload செய்தேன்.",
    "mr": "मी काल 5 वाजता 3 files upload केल्या.",
    "en": "I uploaded 3 files at 5 pm.",
}

# Flex romanized: Latin script only.
ROMANIZED = {
    "hi": "maine kal 5 baje 3 files upload kin.",
    "bn": "ami aj sokale bajare giyechilam.",
    "ta": "naan indru kaalai chanthaikku sendren.",
    "ur": "aaj mausam bohat acha hai.",
    "en": "I uploaded 3 files at 5 pm.",
}

# Standard Sindhi orthography uses implosive/retroflex letters (for example the letters
# written as ٻ ڀ ٿ ڇ ڊ ڌ ڍ ڏ ڙ ڦ ڪ ڳ ڱ ڻ ڄ ڃ ٺ ٽ). The released multilingual tokenizer encodes every
# one of them as <unk>, so the gate must reject this sentence (finding documented in the README).
SD_STANDARD = "اڄ موسم ڏاڍو سٺو آهي."

# Characters verified (by encoding) to be <unk> in the released multilingual tokenizer.
KNOWN_UNK_PUNCTUATION = "\u0964\u0965\u06d4\u2013\u2014\u2018\u2019\u201c\u201d\u20b9"


# Realtime: letters and spaces only (the 256-piece per-language tokenizers have no sentence punctuation in most
# languages), English lower-cased, Sindhi in Devanagari (the realtime Sindhi vocabulary is Devanagari only).
SD_DEVANAGARI = "मुहिंजो नालो राहुल आहे"  # LOW
REALTIME_NATIVE = {k: v.rstrip(".") for k, v in NATIVE.items()}
REALTIME_NATIVE["sd"] = SD_DEVANAGARI
REALTIME_NATIVE["en"] = REALTIME_NATIVE["en"].lower()
