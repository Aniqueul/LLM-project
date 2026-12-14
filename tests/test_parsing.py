from g5llava.parsing import (parse_yes_no, parse_number, parse_gesture, parse_expression,
                             text_match, answered_in_urdu, vqa_accuracy, parse_yes_no_pope_official)


def test_yes_no_english():
    assert parse_yes_no("Yes") == "yes"
    assert parse_yes_no("No.") == "no"
    assert parse_yes_no("Yes, there is a dog in the image.") == "yes"
    assert parse_yes_no("No, there is no dog in the image.") == "no"
    assert parse_yes_no("There is no cat in the picture.") == "no"
    assert parse_yes_no("There is a red car parked on the right.") == "yes"
    assert parse_yes_no("The hand is not showing a thumbs up.") == "no"
    assert parse_yes_no("") == "unknown"
    assert parse_yes_no("Maybe") == "unknown"


def test_yes_no_urdu():
    assert parse_yes_no("جی ہاں") == "yes"
    assert parse_yes_no("ہاں، تصویر میں ایک درخت ہے۔") == "yes"
    assert parse_yes_no("جی نہیں") == "no"
    assert parse_yes_no("نہیں، تصویر میں کوئی کتا نہیں ہے۔") == "no"
    assert parse_yes_no("تصویر میں گاڑی موجود نہیں ہے") == "no"
    assert parse_yes_no("تصویر میں ایک گاڑی موجود ہے") == "yes"
    # 'نہ' inside a word must not count as a negation
    assert parse_yes_no("ہاں، بورڈ پر دواخانہ لکھا ہے") == "yes"


def test_pope_official_rule():
    assert parse_yes_no_pope_official("No, there is not.") == "no"
    assert parse_yes_no_pope_official("There is a dog.") == "yes"


def test_numbers():
    assert parse_number("3") == 3
    assert parse_number("There are three apples.") == 3
    assert parse_number("تصویر میں ۴ سیب ہیں") == 4
    assert parse_number("پانچ پرندے") == 5
    assert parse_number("I can see 2 trees and one house") == 2
    assert parse_number("no idea") is None


def test_gestures():
    assert parse_gesture("thumbs up")[0] == "thumbs_up"
    assert parse_gesture("The person is giving a thumbs-down.")[0] == "thumbs_down"
    assert parse_gesture("It is a peace sign (victory).")[0] == "victory"
    assert parse_gesture("open palm")[0] == "open_palm"
    assert parse_gesture("انگوٹھا اوپر")[0] == "thumbs_up"
    assert parse_gesture("یہ مکا ہے")[0] == "fist"
    assert parse_gesture("finger gun")[0] == "finger_gun"
    assert parse_gesture("I don't know")[0] is None


def test_expressions():
    assert parse_expression("happy")[0] == "happy"
    assert parse_expression("The man looks angry and annoyed.")[0] == "angry"
    assert parse_expression("He is not happy, he looks sad.")[0] == "sad"
    assert parse_expression("حیران")[0] == "surprised"
    assert parse_expression("چہرہ اداس لگ رہا ہے")[0] == "sad"


def test_text_and_language():
    assert text_match('The sign says "BAKERY".', "BAKERY")
    assert text_match("بورڈ پر دواخانه لکھا ہے", "دواخانہ")      # Arabic heh vs Urdu heh
    assert not text_match("HOTEL", "BAKERY")
    assert answered_in_urdu("یہ ایک درخت ہے")
    assert not answered_in_urdu("This is a tree")
    assert vqa_accuracy("coca cola", ["coca cola"] * 3 + ["coke"] * 7) == 1.0
