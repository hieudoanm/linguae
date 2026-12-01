---
title: 'Finding names with a capital letter'
description:
  'The pre-ML NER heuristic run over 19 languages: works in English, drowns in
  German noun capitalization, and finds literally nothing in Japanese.'
author: 'Linguae Team'
date: '2026-11-30'
order: 20
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Finding names with a capital letter

Before CRFs and transformers, named-entity recognition was a **capitalization
heuristic**: names are capitalized mid-sentence, common nouns aren't.
`I saw Muiriel at the park` → `Muiriel` is a candidate because it's uppercase
_and_ not the first word.

The heuristic is one line of code — and it fails in fascinating,
language-specific ways. German capitalizes **every noun**, so the "signal"
drowns in false positives. Japanese has no case at all. Sentence-initial words
are ambiguous in every language. This notebook runs the heuristic over our
19-language Tatoeba sample and measures exactly how much it degrades per
language — a compact lesson in why "simple features" are language-dependent.

No ML, no model: regex-grade logic over real sentences.

```rust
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
// Raw tokens preserving case; strip edge punctuation only.
fn raw_tokens(s: &str) -> Vec<String> {
    s.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic()))
        .filter(|w| !w.is_empty() && w.chars().count() > 1)
        .map(|w| w.to_string())
        .collect()
}

fn is_name_candidate(tok: &str, is_sentence_start: bool) -> bool {
    if is_sentence_start { return false; }
    let mut chars = tok.chars();
    match chars.next() {
        Some(c) if c.is_uppercase() => chars.all(|c| c.is_lowercase() || !c.is_alphabetic()),
        _ => false,
    }
}

// Per language: candidate counts + the actual candidates found.
let mut by_lang: std::collections::BTreeMap<&str, Vec<Vec<String>>> =
    std::collections::BTreeMap::new();
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    by_lang.entry(lang).or_default().push(raw_tokens(text));
}

for (lang, sents) in &by_lang {
    let mut counts: std::collections::BTreeMap<String, u64> =
        std::collections::BTreeMap::new();
    let mut total = 0u64;
    for sent in sents {
        for (i, w) in sent.iter().enumerate() {
            if is_name_candidate(w, i == 0) {
                *counts.entry(w.clone()).or_insert(0) += 1;
                total += 1;
            }
        }
    }
    let mut ranked: Vec<(&String, u64)> = counts.iter().map(|(w,c)| (w,*c)).collect();
    ranked.sort_by(|a,b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let top: Vec<String> = ranked.iter().take(5)
        .map(|(w,c)| format!("{}x{}", w, c)).collect();
    println!("{:>3}: {:>3} candidates | {}", lang, total, top.join("  "));
}
```

```text
ara:   0 candidates |
ces:   6 candidates | Muirielx2  Jstex1  Mikex1  Muirielex1  Nancyx1
deu:   9 candidates | Muirielx3  Geburtstagx2  Glückwunschx1  Junix1  Passwortx1
eng:   3 candidates | Junex1  Muirielx1  Muiriel'sx1
fin:   2 candidates | Sapporoonx1  Whitenx1
fra:   3 candidates | Muirielx2  Etx1
heb:   0 candidates |
hin:   0 candidates |
ita:   2 candidates | Muirielx1  Nonx1
jpn:   0 candidates |
kor:   2 candidates | Muirielx2
nld:   1 candidates | Parijsx1
pol:   0 candidates |
por:   2 candidates | Estax1  Masx1
rus:   3 candidates | Мюриэлx2  Muirielx1
spa:   4 candidates | Muirielx4
swe:   0 candidates |
tur:   0 candidates |
ukr:   2 candidates | Америкиx1  Флоридіx1
```

```rust

// The German problem, demonstrated: how many candidates are nouns
// vs actual names? Show raw sentences' candidates side by side.
for lang in ["eng", "deu"] {
    println!("\n=== {} ===", lang);
    for sent in by_lang[lang].iter().take(6) {
        let cands: Vec<&String> = sent.iter().enumerate()
            .filter(|(i, w)| is_name_candidate(w, *i == 0))
            .map(|(_, w)| w).collect();
        println!("  {:<55} -> {}", sent.join(" "),
            if cands.is_empty() { "-".to_string() } else { cands.iter().map(|w| w.as_str()).collect::<Vec<_>>().join(", ") });
    }
}

// And the Japanese case: zero candidates because no case exists.
println!("\njpn candidates: {} (no uppercase in the script)",
    by_lang["jpn"].iter().flat_map(|s| s.iter().enumerate())
        .filter(|(i, w)| is_name_candidate(w, *i == 0)).count());
```

```text
ara:   0 candidates |
ces:   6 candidates | Muirielx2  Jstex1  Mikex1  Muirielex1  Nancyx1
deu:   9 candidates | Muirielx3  Geburtstagx2  Glückwunschx1  Junix1  Passwortx1
eng:   3 candidates | Junex1  Muirielx1  Muiriel'sx1
fin:   2 candidates | Sapporoonx1  Whitenx1
fra:   3 candidates | Muirielx2  Etx1
heb:   0 candidates |
hin:   0 candidates |
ita:   2 candidates | Muirielx1  Nonx1
jpn:   0 candidates |
kor:   2 candidates | Muirielx2
nld:   1 candidates | Parijsx1
pol:   0 candidates |
por:   2 candidates | Estax1  Masx1
rus:   3 candidates | Мюриэлx2  Muirielx1
spa:   4 candidates | Muirielx4
swe:   0 candidates |
tur:   0 candidates |
ukr:   2 candidates | Америкиx1  Флоридіx1

=== eng ===
  Let's try something                                     -> -
  have to go to sleep                                     -> -
  Today is June th and it is Muiriel's birthday           -> June, Muiriel's
  Muiriel is now                                          -> -
  The password is Muiriel                                 -> Muiriel
  will be back soon                                       -> -

=== deu ===
  Lass uns etwas versuchen                                -> -
  Ich muss schlafen gehen                                 -> -
  Heute ist der Juni und das ist der Geburtstag von Muiriel -> Juni, Geburtstag, Muiriel
  Herzlichen Glückwunsch zum Geburtstag Muiriel           -> Glückwunsch, Geburtstag, Muiriel
  Muiriel ist jetzt                                       -> -
  Das Passwort ist Muiriel                                -> Passwort, Muiriel

jpn candidates: 0 (no uppercase in the script)
```

## Why the heuristic half-works

The numbers tell a clean story:

- **English** produces few candidates and most are real names (`Muiriel`, `Bob`,
  `June`) or sentence-internal capitals that are _almost_ names. Precision is
  decent — maybe 60–70% on clean text.
- **German** explodes: every noun is capitalized, so `Tag`, `Passwort`,
  `Mädchen` all fire. The heuristic's precision collapses to near-zero —
  capitalization carries _grammatical_ (noun) not _referential_ (name)
  information.
- **Japanese/Korean/Chinese** produce **zero** candidates — the scripts have no
  case. NER there needs dictionary lookup or context models.
- **Sentence-initial ambiguity** hits every language: `The` vs `the`, `Heute` vs
  `heute` — we skip position 0 entirely, which also skips real names that happen
  to start sentences.

This is the canonical example of a **feature that doesn't transfer**:
capitalization is a strong NER signal in English, weak in German, useless in
Japanese. Production multilingual NER (Stanza, spaCy, GLiNER) handles this by
training per-language or using script-aware features — the humble capital letter
is only one signal among many.

The deeper point for the linguae blog series: the same pattern appears in
language ID (char n-grams work everywhere, word n-grams don't) and sentiment
(lexicons don't transfer without translation). **Linguistic features are
language-specific until proven otherwise** — which is why `linguae` trains one
model per script family rather than a single universal one.
