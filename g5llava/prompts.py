"""All English / Urdu question templates in one place.

Urdu was written for this project; G5 members should proof-read it
(native-speaker check) and commit any corrections.
"""
from .vocab import GESTURES, EXPRESSIONS, SCENE_OBJECTS, COCO_UR

# Suffix LLaVA-1.5 uses for short-answer benchmarks such as POPE / VQAv2
SHORT_SUFFIX = {
    "en": "\nAnswer the question using a single word or phrase.",
    "ur": "\nایک لفظ یا مختصر جملے میں جواب دیں۔",
}
# Extra instruction for the "answer in Urdu" condition
ANSWER_IN_URDU = " جواب صرف اردو میں دیں۔"


def _opts(d, lang):
    sep = ", " if lang == "en" else "، "
    return sep.join(v[lang] for v in d.values())


def gesture_mcq(lang):
    if lang == "en":
        return ("Which hand gesture is shown in the image? Choose one option: "
                f"{_opts(GESTURES, 'en')}. Answer with the option only.")
    return ("تصویر میں ہاتھ کا کون سا اشارہ دکھایا گیا ہے؟ ان میں سے ایک منتخب کریں: "
            f"{_opts(GESTURES, 'ur')}۔ صرف منتخب جواب لکھیں۔")


def gesture_open(lang):
    if lang == "en":
        return "What hand gesture is shown in this image, and what does it usually mean?"
    return "اس تصویر میں ہاتھ کا کون سا اشارہ دکھایا گیا ہے، اور اس کا عام طور پر کیا مطلب ہوتا ہے؟"


def gesture_yn(lang, g):
    if lang == "en":
        return f"Is the hand in the image showing a {GESTURES[g]['en']} gesture?"
    return f"کیا تصویر میں ہاتھ '{GESTURES[g]['ur']}' کا اشارہ دکھا رہا ہے؟"


def expr_mcq(lang):
    if lang == "en":
        return ("Which facial expression does the person show? Choose one option: "
                f"{_opts(EXPRESSIONS, 'en')}. Answer with the option only.")
    return ("اس شخص کے چہرے کا تاثر کیا ہے؟ ان میں سے ایک منتخب کریں: "
            f"{_opts(EXPRESSIONS, 'ur')}۔ صرف منتخب جواب لکھیں۔")


def expr_open(lang):
    if lang == "en":
        return "What emotion is this person's face expressing? Explain briefly what you see."
    return "اس شخص کا چہرہ کس جذبے کا اظہار کر رہا ہے؟ مختصراً بتائیں کہ آپ کو کیا نظر آ رہا ہے۔"


def expr_yn(lang, e):
    if lang == "en":
        return f"Does the person look {EXPRESSIONS[e]['en']}?"
    return f"کیا یہ شخص {EXPRESSIONS[e]['ur']} لگ رہا ہے؟"


def object_name(obj, lang):
    if obj in SCENE_OBJECTS:
        return SCENE_OBJECTS[obj]["en" if lang == "en" else "ur"]
    return obj if lang == "en" else COCO_UR.get(obj, obj)


def pope_yn(lang, obj):
    """POPE question format: 'Is there a <object> in the image?'"""
    if lang == "en":
        name = object_name(obj, "en")
        art = "an" if name[0] in "aeiou" else "a"
        return f"Is there {art} {name} in the image?"
    return f"کیا اس تصویر میں {object_name(obj, 'ur')} موجود ہے؟"


def count_q(lang, obj):
    o = SCENE_OBJECTS[obj]
    if lang == "en":
        return f"How many {o['en_pl']} are there in the image? Answer with a number."
    kitne = "کتنے" if o["g"] == "m" else "کتنی"
    return f"تصویر میں {kitne} {o['ur_pl']} ہیں؟ جواب ایک عدد میں دیں۔"


def text_q(lang):
    if lang == "en":
        return "What is written on the sign? Answer with the text only."
    return "بورڈ پر کیا لکھا ہوا ہے؟ صرف لکھی ہوئی عبارت بتائیں۔"


def describe_q(lang):
    if lang == "en":
        return "Describe this image in detail."
    return "اس تصویر کو تفصیل سے بیان کریں۔"


def coco_pope_to_urdu(question_en):
    """Translate a POPE question 'Is there a X in the image?' to Urdu using the COCO dictionary."""
    import re
    m = re.match(r"\s*is there (?:a |an )?(.+?) in the (?:image|picture)\??\s*$", question_en, flags=re.I)
    if not m:
        return None
    obj = m.group(1).strip().lower()
    if obj not in COCO_UR:
        return None
    return f"کیا اس تصویر میں {COCO_UR[obj]} موجود ہے؟"


def pope_object(question_en):
    import re
    m = re.match(r"\s*is there (?:a |an )?(.+?) in the (?:image|picture)\??\s*$", question_en, flags=re.I)
    return m.group(1).strip().lower() if m else None
