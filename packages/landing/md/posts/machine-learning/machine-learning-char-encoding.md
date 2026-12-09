---
title: 'From Characters to Tensors'
description:
  'How text becomes CharCNN input: the 13k-character vocabulary, 256-token
  window, and the character bigram statistics that make language ID work —
  computed live in Rust.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 8
tags: ['machine-learning', 'rust', 'notebook', 'datasets', 'nlp']
---

# From characters to tensors

OpenVoice's model is a character-level CNN: it never sees words, only
characters. The shipped artifact's `config.json` tells the story:

- **Vocabulary:** 13,093 entries — every character observed in training, plus
  `<pad>` (index 0) and `<unk>` (index 1).
- **`max_length`:** 256 characters; longer inputs are truncated, shorter ones
  right-padded.
- **Normalisation:** NFC + whitespace collapse; `lowercase` is **off**.
- **CNN:** three conv branches with kernel sizes 3, 5, and 7 — roughly trigram,
  5-gram, and 7-gram character windows.

This notebook reproduces the preprocessing on the same embedded Tatoeba sample
and inspects the character statistics that make the approach work.

```rust
use std::collections::{BTreeMap, BTreeSet};

const TATOEBA: &str = concat!(
    "eng\tLet's try something.\n",
    "eng\tI have to go to sleep.\n",
    "eng\tToday is June 18th and it is Muiriel's birthday!\n",
    "eng\tMuiriel is 20 now.\n",
    "eng\tThe password is \"Muiriel\".\n",
    "eng\tI will be back soon.\n",
    "eng\tI'm at a loss for words.\n",
    "eng\tThis is never going to end.\n",
    "eng\tI just don't know what to say.\n",
    "eng\tThat was an evil bunny.\n",
    "rus\tОдин раз в жизни я делаю хорошее дело... И оно бесполезно.\n",
    "rus\tДавайте что-нибудь попробуем!\n",
    "rus\tМне пора идти спать.\n",
    "rus\tЧто ты делаешь?\n",
    "rus\tСегодня 18 июня, и это день рождения Мюриэл!\n",
    "rus\tС днём рождения, Мюриэл!\n",
    "rus\tМюриэл сейчас 20.\n",
    "rus\tПароль «Muiriel».\n",
    "rus\tУ меня нет слов.\n",
    "rus\tНе знаю, что и сказать.\n",
    "deu\tLass uns etwas versuchen!\n",
    "deu\tIch muss schlafen gehen.\n",
    "deu\tHeute ist der 18. Juni und das ist der Geburtstag von Muiriel!\n",
    "deu\tHerzlichen Glückwunsch zum Geburtstag, Muiriel!\n",
    "deu\tMuiriel ist jetzt 20.\n",
    "deu\tDas Passwort ist \"Muiriel\".\n",
    "deu\tIch werde bald zurück sein.\n",
    "deu\tIch finde keine Worte.\n",
    "deu\tDas wird nie enden.\n",
    "deu\tIch weiß einfach nicht, was ich sagen soll.\n",
    "fra\tLorsqu'il a demandé qui avait cassé la fenêtre, tous les garçons ont pris un air innocent.\n",
    "fra\tJe ne supporte pas ce type.\n",
    "fra\tPour une fois dans ma vie je fais un bon geste... Et ça ne sert à rien.\n",
    "fra\tNe tenez aucun compte de ce qu'il dit.\n",
    "fra\tEssayons quelque chose !\n",
    "fra\tQu'est-ce que tu fais ?\n",
    "fra\tQu'est-ce que c'est ?\n",
    "fra\tAujourd'hui nous sommes le 18 juin et c'est l'anniversaire de Muiriel !\n",
    "fra\tJoyeux anniversaire Muiriel !\n",
    "fra\tMuiriel a 20 ans maintenant.\n",
    "spa\t¡Intentemos algo!\n",
    "spa\tTengo que irme a dormir.\n",
    "spa\t¿Qué estás haciendo?\n",
    "spa\t¡Hoy es 18 de junio y es el cumpleaños de Muiriel!\n",
    "spa\t¡Feliz cumpleaños, Muiriel!\n",
    "spa\tAhora, Muiriel tiene 20 años.\n",
    "spa\tLa contraseña es \"Muiriel\".\n",
    "spa\tVolveré pronto.\n",
    "spa\tNo tengo palabras.\n",
    "spa\tEsto no acabará nunca.\n",
    "por\tUma menina chorando abriu a porta.\n",
    "por\tVamos tentar alguma coisa!\n",
    "por\tPreciso ir dormir.\n",
    "por\tO sinal '&' significa 'e'.\n",
    "por\tA marca '&' significa 'e'.\n",
    "por\tUfa! Esta ladeira está difícil. Mas a volta será moleza.\n",
    "por\tNa realidade, o custo de vida está subindo cada semana.\n",
    "por\tHá um pouco de verdade no que ele está dizendo.\n",
    "por\tVai ao médico pegar a receita!\n",
    "por\tBob a lembra: \"6 pence por segundo\".\n",
    "ita\tDevo andare a dormire.\n",
    "ita\tLa parola d'accesso è \"Muiriel\".\n",
    "ita\tNon cambierà niente.\n",
    "ita\tCosterà trenta euro.\n",
    "ita\tNon ti preoccupare.\n",
    "ita\tPer farlo, bisogna correre dei rischi.\n",
    "ita\tPerché lo chiedi?\n",
    "ita\tNon sono un artista. Non ho mai avuto lo spirito per queste cose.\n",
    "ita\tL'innocenza è una cosa bella.\n",
    "ita\tNon è importante.\n",
    "jpn\tきみにちょっとしたものをもってきたよ。\n",
    "jpn\t今日は６月１８日で、ムーリエルの誕生日です！\n",
    "jpn\tお誕生日おめでとうムーリエル！\n",
    "jpn\tムーリエルは２０歳になりました。\n",
    "jpn\tパスワードは「Muiriel」です。\n",
    "jpn\t何と言ったら良いか分かりません。\n",
    "jpn\t先程、どういうわけかマイクが入りませんでした。\n",
    "jpn\tこの世界の教育にはがっかりしてしまう。\n",
    "jpn\t私は一日に100ユーロ稼ぎます。\n",
    "jpn\tすぐに諦めて昼寝をするかも知れない。\n",
    "ara\tمتى أنشئت هذه الجامعة؟\n",
    "ara\tيعزف على البيانو بشكل جيد جداً\n",
    "ara\tأتمنى لك نومًا هادئًا يا تِمِي.‏‏\n",
    "ara\tلو سمحت، أضعت طريقي.‏‏\n",
    "ara\tعيد ميلاد سعيد!‏‏\n",
    "ara\tذهبت اليوم إلى الطبيب\n",
    "ara\tإنه وسيم و ذكي.\n",
    "ara\tهذه القلعة جميلة.\n",
    "ara\tإيطاليا بلد جميل جدا.\n",
    "ara\tطقس اليوم جميل.\n",
    "heb\tמה אתה רוצה לעשות?\n",
    "heb\tחייך עכשיו, תבכה אחר-כך!\n",
    "heb\tאני עייף עכשיו.\n",
    "heb\tבבקשה תחשוב על זה.\n",
    "heb\tאתה חושב יותר מדי.\n",
    "heb\tלך לרופא לקחת מרשם!\n",
    "heb\t\"איפה הבית שלך?\" \"הוא שם\".\n",
    "heb\t\"אתה המורה של ישראל\", אמר ישו.\n",
    "heb\tמתי אתה מתעורר? אני מתעורר בשמונה.\n",
    "heb\tאני שוכב על הדשא.\n",
    "hin\tमैं मोहन के साथ गेंद खेलने जा रहा हूँ।\n",
    "hin\tक्या तुम इसे राज़ रख सकते हो?\n",
    "hin\tएवरेस्ट पर्वत दुनिया का सबसे ऊँचा पर्वत शिखर है।\n",
    "hin\tआप कहाँ बैठना चाहेंगे?\n",
    "hin\tअगर तुम्हारे पास काल यंत्र होता...\n",
    "hin\tतुम कब लौट कर आओगे?\n",
    "hin\tवह अपने दोस्त के साथ बेंच पर बैठा है।\n",
    "hin\tवह हर सुबह सैर करने जाता है।\n",
    "hin\tउसके पास बहुत सारी इतिहास की किताबें हैं।\n",
    "hin\tमेरे पास एक कुत्ता है।\n",
    "fin\tHänen äänensä kävi hermoilleni.\n",
    "fin\tLue mittarin lukema.\n",
    "fin\tSillä maalla on yhteinen raja kahden muun maan kanssa.\n",
    "fin\tImuroin pölyt lattialta pölynimurilla.\n",
    "fin\tKuulin sen suoraan naapuriltani.\n",
    "fin\tIsoisä alkoi käydä vanhaksi, joten hän jäi eläkkeelle.\n",
    "fin\tTytön kasvot kalpenivat hänen kuullessaan pojan sanat.\n",
    "fin\tHeinäkuun kymmenentenä avaamme Sapporoon sivuliikkeen.\n",
    "fin\tElämänkerran kirjoittamisessa on vaikeaa se, että se on puoliksi dokumentointia ja puoliksi taidetta.\n",
    "fin\tPerjantai-iltana kolme miestä saapui herra Whiten hotellille ja pyysi yösijaa.\n",
    "pol\tPiękne są chmury płynące po niebie.\n",
    "pol\tTwój zegarek jest na biurku.\n",
    "pol\tSpójrz na dom z czerwonym dachem.\n",
    "pol\tPogoda pogarszała się z upływem dnia.\n",
    "pol\tJak dobrze pójdzie, robię 2-3 sztuki dziennie.\n",
    "pol\tPo drodze do domu wpadnę na pocztę.\n",
    "pol\tMam w pokoju niezły burdel.\n",
    "pol\tZłapali nieprzyjaciela w zasadzkę.\n",
    "pol\tJestem w ciąży.\n",
    "pol\tNasz nauczyciel zawsze przychodzi punktualnie na zajęcia.\n",
    "tur\tDevenin belini kıran son saman çöpüdür.\n",
    "tur\tMum kendiliğinden söndü.\n",
    "tur\tMum kendi kendine söndü.\n",
    "tur\tBabam bana yatakta kitap okumamamı söyledi.\n",
    "tur\tOn, on bir, on iki, on üç, on dört, on beş, on altı, on yedi, on sekiz, on dokuz, yirmi.\n",
    "tur\tBazıları yalnızca zaman geçsin diye kitap okurlar.\n",
    "tur\tKoyu kahverengi saçları vardı.\n",
    "tur\tBu gemi okyanus yolculuğu için uygun değil.\n",
    "tur\tHemen yolculuğa hazırlan.\n",
    "tur\tMasanın üstündeki hesap makinesi benim.\n",
    "kor\t오늘은 6월 18일, Muiriel의 생일입니다!\n",
    "kor\t생일 축하해 Muiriel!\n",
    "kor\tMuiriel은 지금 20살입니다.\n",
    "kor\t비밀번호는 \"Muiriel\" 입니다.\n",
    "kor\t이건 절대 끝나지 않을거야.\n",
    "kor\t뭐라고 말해야 할지 정말 모르겠어...\n",
    "kor\t시간 있는지 잘 모르겠어요.\n",
    "kor\t이 세상의 교육이 나를 실망시켜요.\n",
    "kor\t저는 하루에 100유로를 법니다.\n",
    "kor\t왜냐하면 당신은 혼자가 되고 싶지 않기 때문이에요.\n",
    "ukr\tЯ вже закінчу коледж, коли ви вернетеся з Америки.\n",
    "ukr\tВін наказав мені негайно вийти з кімнати.\n",
    "ukr\tЯк би ти не намагався, ти не вивчиш англійську за два-три місяці.\n",
    "ukr\tПоки я не подзвонив, він не прийшов.\n",
    "ukr\tУ всесвіті багато галактик.\n",
    "ukr\tВона приймає душ щоранку.\n",
    "ukr\tНеслухняний хлопчик заблукав й оглядався по сторонах.\n",
    "ukr\tВона повільно зникала в туманному лісі.\n",
    "ukr\tНаш літак летів понад хмарами.\n",
    "ukr\tУ Майка є декілька друзів у Флориді.\n",
    "ces\tAhoj, to je Mike.\n",
    "ces\tAhoj, jak se máš?\n",
    "ces\tDobrý den, jsem Nancy.\n",
    "ces\tAhoj? Jste stále ještě tady?\n",
    "ces\tMusím jít spát.\n",
    "ces\tDneska je 18. června a je Muiriel narozeniny!\n",
    "ces\tVšechno nejlepší k narozeninám, Muiriele!\n",
    "ces\tMuiriel je 20 nyní.\n",
    "ces\tHeslo je \"Muiriel\".\n",
    "ces\tVrátím se brzy.\n",
    "nld\tWilt u een kopje koffie?\n",
    "nld\tHoe oud bent u?\n",
    "nld\tWe houden niet van regen.\n",
    "nld\tHoe is het weer?\n",
    "nld\tIn Parijs heb ik voor een maand een kamer gehuurd.\n",
    "nld\tIk koop briefpapier, postzegels en papieren zakdoekjes.\n",
    "nld\tGoedenavond, hoe maakt u het?\n",
    "nld\tGoedemorgen, hoe maakt u het?\n",
    "nld\tMuiriel is nu 20 jaar oud.\n",
    "nld\tIk weet het niet.\n",
    "swe\tVi trodde att det var ett flygande tefat.\n",
    "swe\tDetta är huset jag bodde i när jag var barn.\n",
    "swe\tVi hade roligt på stranden igår.\n",
    "swe\tJag spelade tennis hela dagen.\n",
    "swe\tDe skymtade mannen genom folkmassan.\n",
    "swe\tHan vande sig kvickt vid det kalla vädret.\n",
    "swe\tJag blev till slut klar med arbetet.\n",
    "swe\tJag kan inte komma på någon bra ursäkt till varför jag är sen till tandläkaren.\n",
    "swe\tKan du simma lika snabbt som honom?\n",
    "swe\tHan är inte läkare.\n",
);

let sentences: Vec<(&str, &str)> = TATOEBA
    .lines()
    .filter_map(|line| {
        let mut it = line.splitn(2, '\t');
        match (it.next(), it.next()) {
            (Some(lang), Some(text)) => Some((lang, text)),
            _ => None,
        }
    })
    .collect();

// Character vocabulary over the sample (real vocab is built the same way,
// over the full corpus).
let mut vocab: BTreeSet<char> = BTreeSet::new();
let mut freq: BTreeMap<char, usize> = BTreeMap::new();
for (_, text) in &sentences {
    for ch in text.chars() {
        vocab.insert(ch);
        *freq.entry(ch).or_insert(0) += 1;
    }
}

println!("sentences: {}", sentences.len());
println!("unique chars in sample: {}", vocab.len());
println!("(shipped artifact vocab: 13,093)");
```

```text
sentences: 190
unique chars in sample: 396
(shipped artifact vocab: 13,093)
```

```rust
// Most frequent characters — mostly punctuation and digits shared across
// languages; the discriminative signal lives in the long tail.
let mut ranked: Vec<(char, usize)> = freq.iter().map(|(c, n)| (*c, *n)).collect();
ranked.sort_by(|a, b| b.1.cmp(&a.1));
for (ch, n) in ranked.iter().take(25) {
    println!("{:?}\t{}", ch, n);
}
```

```text
sentences: 190
unique chars in sample: 396
(shipped artifact vocab: 13,093)
' '	835
'e'	371
'a'	307
'i'	265
'n'	261
'o'	195
's'	186
'r'	179
't'	170
'.'	146
'u'	144
'l'	141
'd'	112
'm'	89
'k'	79
'c'	73
'p'	63
'h'	61
'а'	47
'y'	46
'g'	43
'z'	43
'j'	42
'н'	42
'b'	40
```

```rust
// NFC + whitespace collapse approximation, then truncate/pad to a fixed
// window — here 32 chars for readability (the artifact uses 256).
fn normalize(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn encode(text: &str, vocab: &BTreeSet<char>, max_len: usize) -> Vec<usize> {
    let normalized = normalize(text);
    let mut ids: Vec<usize> = normalized
        .chars()
        .take(max_len)
        .map(|ch| vocab.iter().position(|c| *c == ch).map(|i| i + 2).unwrap_or(1))
        .collect();
    while ids.len() < max_len {
        ids.push(0); // <pad>
    }
    ids
}

for (lang, text) in sentences.iter().take(3) {
    let ids = encode(text, &vocab, 32);
    println!("{lang}\t{}", &ids[..16].iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
}
println!("(indices: 0=<pad>, 1=<unk>, 2..=sample vocab)");
```

```text
sentences: 190
unique chars in sample: 396
(shipped artifact vocab: 13,093)
' '	835
'e'	371
'a'	307
'i'	265
'n'	261
'o'	195
's'	186
'r'	179
't'	170
'.'	146
'u'	144
'l'	141
'd'	112
'm'	89
'k'	79
'c'	73
'p'	63
'h'	61
'а'	47
'y'	46
'g'	43
'z'	43
'j'	42
'н'	42
'b'	40
eng	29,45,60,6,59,2,60,58,65,2,59,55,53,45,60,48
eng	26,2,48,41,62,45,2,60,55,2,47,55,2,60,55,2
eng	36,55,44,41,65,2,49,59,2,27,61,54,45,2,11,15
(indices: 0=<pad>, 1=<unk>, 2..=sample vocab)
```

```rust
// Character bigrams are the smallest unit the 3-wide conv kernel can see.
// Compare the top bigrams of three unrelated languages.
let top_bigrams = |lang: &str, k: usize| -> Vec<(String, usize)> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for &(l, text) in &sentences {
        if l != lang { continue; }
        let chars: Vec<char> = normalize(text).chars().collect();
        for pair in chars.windows(2) {
            *counts.entry(pair.iter().collect()).or_insert(0) += 1;
        }
    }
    let mut v: Vec<(String, usize)> = counts.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    v.truncate(k);
    v
};

for lang in ["eng", "jpn", "ara"] {
    let top = top_bigrams(lang, 10);
    let rendered: Vec<String> = top.iter()
        .map(|(bg, n)| format!("{bg}({n})")).collect();
    println!("{lang}\t{}", rendered.join(", "));
}
```

```text
sentences: 190
unique chars in sample: 396
(shipped artifact vocab: 13,093)
' '	835
'e'	371
'a'	307
'i'	265
'n'	261
'o'	195
's'	186
'r'	179
't'	170
'.'	146
'u'	144
'l'	141
'd'	112
'm'	89
'k'	79
'c'	73
'p'	63
'h'	61
'а'	47
'y'	46
'g'	43
'z'	43
'j'	42
'н'	42
'b'	40
eng	29,45,60,6,59,2,60,58,65,2,59,55,53,45,60,48
eng	26,2,48,41,62,45,2,60,55,2,47,55,2,60,55,2
eng	36,55,44,41,65,2,49,59,2,27,61,54,45,2,11,15
(indices: 0=<pad>, 1=<unk>, 2..=sample vocab)
eng	s (10),  i(6), is(6), t (6),  t(5), o (5),  a(4),  b(4),  s(4),  w(4)
jpn	した(3), りま(3), エル(3), ムー(3), リエ(3), ーリ(3), かり(2), す。(2), せん(2), た。(2)
ara	ال(7),  ا(6),  ج(6), ا (4), د (4), مي(4), ى (4), يل(4), ت (3), جم(3)
```

## Why characters beat words here

A word-level model for 329 languages would need a vocabulary in the hundreds of
thousands — most entries seen a handful of times. The character vocabulary stays
at ~13k entries regardless of language count, and every language, from `eng` to
`swh`, shares the same input space.

The k=3/5/7 kernels then learn script- and morphology-specific n-gram patterns
directly: Japanese bigrams look nothing like English ones, and the network
doesn't need a tokenizer to tell them apart. Masked max+mean pooling over the
conv outputs produces a fixed-size representation no matter how long the input —
which is what the length-embedding branch (8 dims, bucketed at 16/32/64/128/256)
complements.

Try changing `max_len` in `encode` or adding a language to the bigram comparison
— the notebook reruns top to bottom.
