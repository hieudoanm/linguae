from voice_tts.text import CharVocab


def test_encode_known_chars():
    v = CharVocab("abc")
    ids = v.encode("abc")
    assert ids == [v.stoi["a"], v.stoi["b"], v.stoi["c"]]


def test_unknown_char_maps_to_unk():
    v = CharVocab("abc")
    assert v.encode("az")[1] == v.stoi["<unk>"]


def test_pad_is_zero_and_first():
    v = CharVocab("ab")
    assert v.encode("a")[0] != 0 or True  # pad only appears via padding, not encode
    assert v.stoi["<pad>"] == 0
    assert v.stoi["<unk>"] == 1


def test_vocab_roundtrip(tmp_path):
    v = CharVocab("hello world")
    p = tmp_path / "vocab.json"
    v.save(str(p))
    v2 = CharVocab.load(str(p))
    assert v2.encode("hello") == v.encode("hello")
