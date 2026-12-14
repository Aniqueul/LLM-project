"""Label vocabularies shared by the dataset generator, the prompts and the parsers.

Every Urdu string here was written for this project and should be checked by a
native speaker (see docs/HOW_TO_RUN.md, step "Check the Urdu").

The gesture set is deliberately the VRChat hand-gesture set (GestureLeft /
GestureRight values 1-7) plus "thumbs down", so the same labels can be reused in
the FYP (Gesture and Expression Selection for LLM-Driven VR Agents in Urdu).
"""

# --------------------------------------------------------------------------
# Hand gestures
# --------------------------------------------------------------------------
GESTURES = {
    # key: english option, urdu option, vrchat index (None = not a VRChat built-in),
    #      meaning (en), meaning (ur), english synonyms, urdu synonyms
    "fist": dict(
        en="fist", ur="مکا", vrchat=1,
        meaning_en="determination, strength or solidarity",
        meaning_ur="ہمت، طاقت یا یکجہتی",
        syn_en=["fist", "clenched hand", "clenched fist", "punch", "closed hand"],
        syn_ur=["مکا", "مُکّا", "مکّا", "مٹھی", "بند ہاتھ", "بند مٹھی"],
    ),
    "open_palm": dict(
        en="open palm", ur="کھلی ہتھیلی", vrchat=2,
        meaning_en="hello / goodbye (waving) or stop",
        meaning_ur="سلام / خدا حافظ (ہاتھ ہلانا) یا رکیے",
        syn_en=["open palm", "open hand", "palm", "waving", "wave", "high five", "high-five",
                "stop sign", "stop gesture", "five fingers", "hand raised", "raised hand"],
        syn_ur=["کھلی ہتھیلی", "ہتھیلی", "کھلا ہاتھ", "ہاتھ ہلا", "پانچ انگلیاں", "رکیے", "رکو"],
    ),
    "point": dict(
        en="pointing finger", ur="انگلی سے اشارہ", vrchat=3,
        meaning_en="drawing attention to something or a direction",
        meaning_ur="کسی چیز یا سمت کی طرف توجہ دلانا",
        syn_en=["pointing", "points", "point", "index finger", "pointing finger", "pointer"],
        syn_ur=["انگلی سے اشارہ", "شہادت کی انگلی", "اشارہ کر رہا", "اشارہ کر رہی", "اشارہ کرتی"],
    ),
    "victory": dict(
        en="victory sign", ur="فتح کا نشان", vrchat=4,
        meaning_en="victory or peace",
        meaning_ur="فتح یا امن",
        syn_en=["victory", "peace sign", "peace", "v sign", "v-sign", "two fingers"],
        syn_ur=["فتح", "وکٹری", "امن", "دو انگلیاں", "وی کا نشان"],
    ),
    "rock": dict(
        en="rock sign", ur="راک کا نشان", vrchat=5,
        meaning_en="rock music / excitement ('rock on')",
        meaning_ur="راک موسیقی یا جوش ('راک آن')",
        syn_en=["rock", "rock on", "horns", "devil horns", "rock and roll", "rock-n-roll", "metal"],
        syn_ur=["راک", "سینگ"],
    ),
    "finger_gun": dict(
        en="finger gun", ur="انگلی کی پستول", vrchat=6,
        meaning_en="playful 'gotcha' / 'you!' (finger gun)",
        meaning_ur="مذاق میں 'پکڑے گئے' یا 'تم!'",
        syn_en=["finger gun", "gun", "pistol", "shooting", "handgun", "finger-gun"],
        syn_ur=["پستول", "بندوق", "انگلی کی پستول"],
    ),
    "thumbs_up": dict(
        en="thumbs up", ur="انگوٹھا اوپر", vrchat=7,
        meaning_en="approval, good job, OK",
        meaning_ur="منظوری، شاباش، ٹھیک ہے",
        syn_en=["thumbs up", "thumb up", "thumbs-up", "thumb-up", "thumbs upward", "thumb pointing up"],
        syn_ur=["انگوٹھا اوپر", "انگوٹھے اوپر", "انگوٹھا اٹھا", "شاباش"],
    ),
    "thumbs_down": dict(
        en="thumbs down", ur="انگوٹھا نیچے", vrchat=None,
        meaning_en="disapproval, bad, no",
        meaning_ur="ناپسندیدگی، برا، نہیں",
        syn_en=["thumbs down", "thumb down", "thumbs-down", "thumb-down", "thumb pointing down"],
        syn_ur=["انگوٹھا نیچے", "انگوٹھے نیچے", "ناپسند"],
    ),
}

# --------------------------------------------------------------------------
# Facial expressions
# --------------------------------------------------------------------------
EXPRESSIONS = {
    "happy": dict(en="happy", ur="خوش",
                  syn_en=["happy", "happiness", "smiling", "smile", "joy", "joyful", "cheerful", "glad", "pleased"],
                  syn_ur=["خوش", "مسکرا", "خوشی", "مسکان"]),
    "sad": dict(en="sad", ur="اداس",
                syn_en=["sad", "sadness", "unhappy", "sorrow", "crying", "upset", "gloomy", "tearful", "frown"],
                syn_ur=["اداس", "غمگین", "دکھی", "افسردہ", "رو رہا", "رو رہی", "آنسو"]),
    "angry": dict(en="angry", ur="غصے میں",
                  syn_en=["angry", "anger", "mad", "furious", "annoyed", "irritated", "frustrated"],
                  syn_ur=["غصہ", "غصے", "ناراض", "برہم"]),
    "surprised": dict(en="surprised", ur="حیران",
                      syn_en=["surprised", "surprise", "shocked", "shock", "astonished", "amazed"],
                      syn_ur=["حیران", "حیرت", "چونک", "دنگ"]),
    "neutral": dict(en="neutral", ur="بے تاثر",
                    syn_en=["neutral", "expressionless", "blank", "no emotion", "calm", "straight face", "indifferent"],
                    syn_ur=["بے تاثر", "نارمل", "سپاٹ", "پرسکون", "عام"]),
    "confused": dict(en="confused", ur="الجھن میں",
                     syn_en=["confused", "confusion", "puzzled", "perplexed", "uncertain", "skeptical", "thinking", "doubtful"],
                     syn_ur=["الجھن", "الجھا", "کنفیوز", "سوچ", "شک"]),
}

# --------------------------------------------------------------------------
# Objects that appear in synthetic scenes
# gender: urdu grammatical gender of the plural (m -> کتنے, f -> کتنی)
# --------------------------------------------------------------------------
SCENE_OBJECTS = {
    "tree":     dict(en="tree", en_pl="trees", ur="درخت", ur_pl="درخت", g="m", where="ground_out",
                     syn_en=["tree", "trees"], syn_ur=["درخت"]),
    "house":    dict(en="house", en_pl="houses", ur="گھر", ur_pl="گھر", g="m", where="ground_out",
                     syn_en=["house", "houses", "home", "building", "cottage", "hut"], syn_ur=["گھر", "مکان", "عمارت"]),
    "car":      dict(en="car", en_pl="cars", ur="گاڑی", ur_pl="گاڑیاں", g="f", where="ground_out",
                     syn_en=["car", "cars", "vehicle", "automobile", "truck", "van"], syn_ur=["گاڑی", "گاڑیاں", "کار"]),
    "sun":      dict(en="sun", en_pl="suns", ur="سورج", ur_pl="سورج", g="m", where="sky",
                     syn_en=["sun", "sunshine"], syn_ur=["سورج", "دھوپ"]),
    "cloud":    dict(en="cloud", en_pl="clouds", ur="بادل", ur_pl="بادل", g="m", where="sky",
                     syn_en=["cloud", "clouds"], syn_ur=["بادل"]),
    "bird":     dict(en="bird", en_pl="birds", ur="پرندہ", ur_pl="پرندے", g="m", where="sky",
                     syn_en=["bird", "birds"], syn_ur=["پرندہ", "پرندے", "چڑیا"]),
    "flower":   dict(en="flower", en_pl="flowers", ur="پھول", ur_pl="پھول", g="m", where="ground_any",
                     syn_en=["flower", "flowers", "rose", "tulip", "daisy"], syn_ur=["پھول"]),
    "ball":     dict(en="ball", en_pl="balls", ur="گیند", ur_pl="گیندیں", g="f", where="ground_any",
                     syn_en=["ball", "balls", "football", "soccer ball", "basketball"], syn_ur=["گیند", "گیندیں", "فٹ بال"]),
    "umbrella": dict(en="umbrella", en_pl="umbrellas", ur="چھتری", ur_pl="چھتریاں", g="f", where="ground_out",
                     syn_en=["umbrella", "umbrellas", "parasol"], syn_ur=["چھتری", "چھتریاں"]),
    "sign":     dict(en="sign", en_pl="signs", ur="بورڈ", ur_pl="بورڈ", g="m", where="ground_any",
                     syn_en=["sign", "signboard", "board", "signpost", "billboard", "placard"], syn_ur=["بورڈ", "تختی", "سائن"]),
    "table":    dict(en="table", en_pl="tables", ur="میز", ur_pl="میزیں", g="f", where="floor",
                     syn_en=["table", "tables", "desk"], syn_ur=["میز", "میزیں"]),
    "chair":    dict(en="chair", en_pl="chairs", ur="کرسی", ur_pl="کرسیاں", g="f", where="floor",
                     syn_en=["chair", "chairs", "stool", "seat"], syn_ur=["کرسی", "کرسیاں"]),
    "cup":      dict(en="cup", en_pl="cups", ur="کپ", ur_pl="کپ", g="m", where="tabletop",
                     syn_en=["cup", "cups", "mug", "mugs", "teacup", "coffee cup"], syn_ur=["کپ", "پیالی", "مگ"]),
    "apple":    dict(en="apple", en_pl="apples", ur="سیب", ur_pl="سیب", g="m", where="tabletop",
                     syn_en=["apple", "apples"], syn_ur=["سیب"]),
    "book":     dict(en="book", en_pl="books", ur="کتاب", ur_pl="کتابیں", g="f", where="tabletop",
                     syn_en=["book", "books", "notebook"], syn_ur=["کتاب", "کتابیں"]),
    "clock":    dict(en="clock", en_pl="clocks", ur="گھڑی", ur_pl="گھڑیاں", g="f", where="wall",
                     syn_en=["clock", "clocks", "wall clock"], syn_ur=["گھڑی", "گھڑیاں"]),
    "lamp":     dict(en="lamp", en_pl="lamps", ur="لیمپ", ur_pl="لیمپ", g="m", where="floor",
                     syn_en=["lamp", "lamps", "lampshade", "floor lamp"], syn_ur=["لیمپ", "چراغ"]),
    "window":   dict(en="window", en_pl="windows", ur="کھڑکی", ur_pl="کھڑکیاں", g="f", where="wall",
                     syn_en=["window", "windows"], syn_ur=["کھڑکی", "کھڑکیاں"]),
}

# Nouns a model might *invent* in a description. Used only by the hallucination
# (CHAIR-style) metric: a mention of any of these that is not in the ground truth
# counts as an unsupported visual claim.
DISTRACTOR_OBJECTS = {
    "person":  dict(syn_en=["person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children", "kid", "kids"],
                    syn_ur=["آدمی", "عورت", "لڑکا", "لڑکی", "بچہ", "بچے", "لوگ", "شخص"]),
    "dog":     dict(syn_en=["dog", "dogs", "puppy"], syn_ur=["کتا", "کتے"]),
    "cat":     dict(syn_en=["cat", "cats", "kitten"], syn_ur=["بلی", "بلیاں"]),
    "bicycle": dict(syn_en=["bicycle", "bike", "bicycles"], syn_ur=["سائیکل"]),
    "bench":   dict(syn_en=["bench", "benches"], syn_ur=["بینچ"]),
    "bottle":  dict(syn_en=["bottle", "bottles"], syn_ur=["بوتل"]),
    "plate":   dict(syn_en=["plate", "plates", "dish"], syn_ur=["پلیٹ", "رکابی"]),
    "phone":   dict(syn_en=["phone", "cellphone", "smartphone", "mobile phone"], syn_ur=["فون", "موبائل"]),
    "laptop":  dict(syn_en=["laptop", "computer"], syn_ur=["لیپ ٹاپ", "کمپیوٹر"]),
    "vase":    dict(syn_en=["vase", "pot", "flowerpot"], syn_ur=["گلدان", "گملا"]),
    "fence":   dict(syn_en=["fence"], syn_ur=["باڑ", "جنگلا"]),
    "road":    dict(syn_en=["road", "street"], syn_ur=["سڑک", "گلی"]),
    "mountain": dict(syn_en=["mountain", "mountains", "hill", "hills"], syn_ur=["پہاڑ", "پہاڑی"]),
    "boat":    dict(syn_en=["boat", "ship"], syn_ur=["کشتی", "جہاز"]),
    "kite":    dict(syn_en=["kite", "kites"], syn_ur=["پتنگ"]),
    "banana":  dict(syn_en=["banana", "bananas"], syn_ur=["کیلا", "کیلے"]),
    "orange":  dict(syn_en=["orange", "oranges"], syn_ur=["مالٹا", "سنگترہ"]),
    "tv":      dict(syn_en=["tv", "television"], syn_ur=["ٹی وی"]),
    "bed":     dict(syn_en=["bed"], syn_ur=["بستر", "پلنگ"]),
    "sofa":    dict(syn_en=["sofa", "couch"], syn_ur=["صوفہ"]),
}

# Words written on synthetic signs (text-reading task). Half English, half Urdu.
SIGN_WORDS_EN = ["OPEN", "BAKERY", "HOTEL", "SCHOOL", "EXIT", "CAFE", "BOOKS", "TEA", "PHARMACY", "BUS STOP"]
SIGN_WORDS_UR = ["چائے", "ہوٹل", "اسکول", "دکان", "کتابیں", "بیکری", "کھلا ہے", "خوش آمدید", "دواخانہ", "بس اسٹاپ"]

# English number words for parsing
NUM_WORDS_EN = {"zero": 0, "none": 0, "no": 0, "one": 1, "a single": 1, "single": 1, "two": 2, "three": 3,
                "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                "eleven": 11, "twelve": 12}
NUM_WORDS_UR = {"صفر": 0, "ایک": 1, "دو": 2, "تین": 3, "چار": 4, "پانچ": 5, "چھ": 6, "سات": 7,
                "آٹھ": 8, "نو": 9, "دس": 10, "گیارہ": 11, "بارہ": 12}

# COCO-80 class names (as used in POPE questions) -> Urdu, for the Urdu POPE ablation.
COCO_UR = {
    "person": "کوئی شخص", "bicycle": "سائیکل", "car": "گاڑی", "motorcycle": "موٹر سائیکل", "airplane": "ہوائی جہاز",
    "bus": "بس", "train": "ریل گاڑی", "truck": "ٹرک", "boat": "کشتی", "traffic light": "ٹریفک لائٹ",
    "fire hydrant": "فائر ہائیڈرنٹ", "stop sign": "رکنے کا نشان (اسٹاپ سائن)", "parking meter": "پارکنگ میٹر",
    "bench": "بینچ", "bird": "پرندہ", "cat": "بلی", "dog": "کتا", "horse": "گھوڑا", "sheep": "بھیڑ", "cow": "گائے",
    "elephant": "ہاتھی", "bear": "ریچھ", "zebra": "زیبرا", "giraffe": "زرافہ", "backpack": "بستہ (بیگ)",
    "umbrella": "چھتری", "handbag": "ہینڈ بیگ", "tie": "ٹائی", "suitcase": "سوٹ کیس", "frisbee": "فریزبی",
    "skis": "اسکیز", "snowboard": "اسنو بورڈ", "sports ball": "کھیل کی گیند", "kite": "پتنگ",
    "baseball bat": "بیس بال بیٹ", "baseball glove": "بیس بال دستانہ", "skateboard": "اسکیٹ بورڈ",
    "surfboard": "سرف بورڈ", "tennis racket": "ٹینس ریکٹ", "bottle": "بوتل", "wine glass": "شراب کا گلاس",
    "cup": "کپ", "fork": "کانٹا", "knife": "چھری", "spoon": "چمچ", "bowl": "پیالہ", "banana": "کیلا",
    "apple": "سیب", "sandwich": "سینڈوچ", "orange": "مالٹا", "broccoli": "بروکولی", "carrot": "گاجر",
    "hot dog": "ہاٹ ڈاگ", "pizza": "پیزا", "donut": "ڈونٹ", "cake": "کیک", "chair": "کرسی", "couch": "صوفہ",
    "potted plant": "گملے میں پودا", "bed": "بستر", "dining table": "کھانے کی میز", "toilet": "ٹوائلٹ",
    "tv": "ٹی وی", "laptop": "لیپ ٹاپ", "mouse": "کمپیوٹر ماؤس", "remote": "ریموٹ کنٹرول", "keyboard": "کی بورڈ",
    "cell phone": "موبائل فون", "microwave": "مائیکرو ویو", "oven": "اوون", "toaster": "ٹوسٹر", "sink": "سنک",
    "refrigerator": "فریج", "book": "کتاب", "clock": "گھڑی", "vase": "گلدان", "scissors": "قینچی",
    "teddy bear": "ٹیڈی بیئر", "hair drier": "ہیئر ڈرائر", "toothbrush": "ٹوتھ برش",
}
