---
title: 'What Does a Language Look Like on the Page?'
description:
  'Classify Unicode blocks by hand, profile script mixing and readability
  proxies (TTR, word length) for 19 languages — the cheapest language-ID signal
  there is.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 13
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# What does a language look like on the page?

# What does a language _look like_ on the page?

Before worrying about meaning, a language detector can ask a much cheaper
question: **which Unicode blocks do its letters come from?** Cyrillic, Greek,
Arabic, Devanagari, kana, hangul — each writing system occupies its own ranges,
so a histogram of `char` codepoints already separates most of the world's
languages.

This notebook profiles every language in our Tatoeba sample two ways:

1. **Script histogram** — what fraction of letters fall in each Unicode block,
   and how _mixed_ is the script (Japanese mixes kanji + kana; Serbian mixes
   Latin + Cyrillic).
2. **Readability proxies** — type-token ratio (vocabulary richness), average
   word length, and average sentence length: cheap descriptive statistics that
   correlate with what readers experience as "dense" or "spacious" text.

Pure `std` — no ICU, no Unicode tables crate. We hand-classify the ~15 blocks
that cover our sample.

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
// Classify a char into a writing system by Unicode block range.
// Covers the blocks present in our sample; everything else -> "Other".
fn script_of(c: char) -> &'static str {
    let u = c as u32;
    match u {
        0x0041..=0x024F | 0x1E00..=0x1EFF => "Latin",       // Basic + Ext-A + Ext Additional
        0x0370..=0x03FF | 0x1F00..=0x1FFF => "Greek",
        0x0400..=0x052F => "Cyrillic",
        0x0590..=0x05FF => "Hebrew",
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF => "Arabic",
        0x0900..=0x097F => "Devanagari",
        0x0E00..=0x0E7F => "Thai",
        0x3040..=0x309F => "Hiragana",
        0x30A0..=0x30FF | 0x31F0..=0x31FF => "Katakana",
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF => "Han",
        0xAC00..=0xD7AF | 0x1100..=0x11FF => "Hangul",
        _ => "Other",
    }
}

// Per-language: letter counts per script + readability stats.
struct Profile {
    scripts: std::collections::BTreeMap<&'static str, u64>,
    letters: u64,
    words: u64,
    unique_words: std::collections::BTreeSet<String>,
    sentences: u64,
    sentence_chars: u64,
}

let mut profs: std::collections::BTreeMap<&str, Profile> = std::collections::BTreeMap::new();
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    let p = profs.entry(lang).or_insert_with(|| Profile {
        scripts: std::collections::BTreeMap::new(),
        letters: 0, words: 0,
        unique_words: std::collections::BTreeSet::new(),
        sentences: 0, sentence_chars: 0,
    });
    p.sentences += 1;
    p.sentence_chars += text.chars().count() as u64;
    for w in text.split_whitespace() {
        p.words += 1;
        p.unique_words.insert(w.to_lowercase());
    }
    for c in text.chars() {
        if c.is_alphabetic() {
            p.letters += 1;
            *p.scripts.entry(script_of(c)).or_insert(0) += 1;
        }
    }
}
println!("profiles: {} languages", profs.len());
```

```text
profiles: 19 languages
```

```rust

// Script histogram + readability table, sorted by dominant script then lang.
println!("{:>4}  {:>22}  {:>6}  {:>5}  {:>6}  {:>6}",
    "lang", "scripts (share%)", "TTR", "avgW", "avgS", "mix");
for (lang, p) in &profs {
    let total = p.letters.max(1) as f64;
    let mut hist: Vec<(&str, f64)> = p.scripts.iter()
        .map(|(s, n)| (*s, *n as f64 / total)).collect();
    hist.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap());
    let hist_str: Vec<String> = hist.iter().take(3)
        .map(|(s, f)| format!("{} {:.0}%", s, f * 100.0)).collect();
    let ttr = p.unique_words.len() as f64 / p.words.max(1) as f64;
    let avg_w = p.letters as f64 / p.words.max(1) as f64;
    let avg_s = p.sentence_chars as f64 / p.sentences.max(1) as f64;
    // "mix" = 1 - share of dominant script (0 = mon-script)
    let mix = 1.0 - hist[0].1;
    println!("{:>4}  {:>22}  {:>6.2}  {:>5.1}  {:>6.0}  {:>6.2}",
        lang, hist_str.join(" "), ttr, avg_w, avg_s, mix);
}
```

```text
profiles: 19 languages
lang        scripts (share%)     TTR   avgW    avgS     mix
 ara             Arabic 100%    0.95    4.1      21    0.00
 ces              Latin 100%    0.84    4.3      24    0.00
 deu              Latin 100%    0.80    4.7      32    0.00
 eng              Latin 100%    0.84    3.5      26    0.00
 fin              Latin 100%    0.93    6.7      52    0.00
 fra              Latin 100%    0.79    4.0      42    0.00
 heb             Hebrew 100%    0.89    3.7      22    0.00
 hin         Devanagari 100%    0.86    3.4      32    0.00
 ita              Latin 100%    0.83    4.7      28    0.00
 jpn  Hiragana 61% Han 19% Katakana 16%    1.00   16.0      18    0.39
 kor    Hangul 80% Latin 20%    1.00    3.3      20    0.20
 nld              Latin 100%    0.76    4.1      29    0.00
 pol              Latin 100%    0.88    5.1      35    0.00
 por              Latin 100%    0.83    4.1      35    0.00
 rus   Cyrillic 97% Latin 3%    0.91    4.3      26    0.03
 spa              Latin 100%    0.86    4.6      25    0.00
 swe              Latin 100%    0.79    4.3      39    0.00
 tur              Latin 100%    0.83    5.1      40    0.00
 ukr           Cyrillic 100%    0.85    4.9      40    0.00
```

```rust

// Script profiles as probability vectors -> which languages look alike
// *orthographically*? Cosine distance over the script histogram.
fn cosine(a: &std::collections::BTreeMap<&'static str, f64>,
          b: &std::collections::BTreeMap<&'static str, f64>) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for (s, x) in a {
        na += x * x;
        if let Some(y) = b.get(s) { dot += x * y; }
    }
    for y in b.values() { nb += y * y; }
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

let vecs: std::collections::BTreeMap<&str, std::collections::BTreeMap<&'static str, f64>> =
    profs.iter().map(|(l, p)| {
        let total = p.letters.max(1) as f64;
        (*l, p.scripts.iter()
            .map(|(s, n)| (*s, *n as f64 / total)).collect())
    }).collect();
let langs: Vec<&str> = vecs.keys().copied().collect();

for lang in &langs {
    let mut nn: Vec<(&str, f64)> = langs.iter()
        .filter(|l| **l != *lang)
        .map(|l| (*l, 1.0 - cosine(&vecs[lang], &vecs[l])))
        .collect();
    nn.sort_by(|a,b| a.1.partial_cmp(&b.1).unwrap());
    let top: Vec<String> = nn.iter().take(3)
        .map(|(l, dist)| format!("{} {:.2}", l, dist)).collect();
    println!("{:>3}: {}", lang, top.join("  "));
}
```

```text
profiles: 19 languages
lang        scripts (share%)     TTR   avgW    avgS     mix
 ara             Arabic 100%    0.95    4.1      21    0.00
 ces              Latin 100%    0.84    4.3      24    0.00
 deu              Latin 100%    0.80    4.7      32    0.00
 eng              Latin 100%    0.84    3.5      26    0.00
 fin              Latin 100%    0.93    6.7      52    0.00
 fra              Latin 100%    0.79    4.0      42    0.00
 heb             Hebrew 100%    0.89    3.7      22    0.00
 hin         Devanagari 100%    0.86    3.4      32    0.00
 ita              Latin 100%    0.83    4.7      28    0.00
 jpn  Hiragana 61% Han 19% Katakana 16%    1.00   16.0      18    0.39
 kor    Hangul 80% Latin 20%    1.00    3.3      20    0.20
 nld              Latin 100%    0.76    4.1      29    0.00
 pol              Latin 100%    0.88    5.1      35    0.00
 por              Latin 100%    0.83    4.1      35    0.00
 rus   Cyrillic 97% Latin 3%    0.91    4.3      26    0.03
 spa              Latin 100%    0.86    4.6      25    0.00
 swe              Latin 100%    0.79    4.3      39    0.00
 tur              Latin 100%    0.83    5.1      40    0.00
 ukr           Cyrillic 100%    0.85    4.9      40    0.00
ara: ces 1.00  deu 1.00  eng 1.00
ces: deu 0.00  eng 0.00  fin 0.00
deu: ces 0.00  eng 0.00  fin 0.00
eng: ces 0.00  deu 0.00  fin 0.00
fin: ces 0.00  deu 0.00  eng 0.00
fra: ces 0.00  deu 0.00  eng 0.00
heb: ara 1.00  ces 1.00  deu 1.00
hin: ara 1.00  ces 1.00  deu 1.00
ita: ces 0.00  deu 0.00  eng 0.00
jpn: ces 0.93  deu 0.93  eng 0.93
kor: ces 0.76  deu 0.76  eng 0.76
nld: ces 0.00  deu 0.00  eng 0.00
pol: ces 0.00  deu 0.00  eng 0.00
por: ces 0.00  deu 0.00  eng 0.00
rus: ukr 0.00  ces 0.96  deu 0.96
spa: ces 0.00  deu 0.00  eng 0.00
swe: ces 0.00  deu 0.00  eng 0.00
tur: ces 0.00  deu 0.00  eng 0.00
ukr: rus 0.00  ara 1.00  ces 1.00
```

## Reading the table

**Scripts separate the world for free.** Every language's dominant script is its
own block: Cyrillic for `rus`/`ukr`, Greek→(not in sample), Arabic for `ara`,
Hebrew for `heb`, Devanagari for `hin`, kana+Han for `jpn`, Hangul for `kor`,
Thai absent but Thai block is mapped. A script histogram alone gets most of
language ID right — which is why `voice`'s first CNN layer can be so shallow.

**Mixed-script languages stand out.** `jpn` shows the highest `mix` score —
kanji (Han) + hiragana + katakana + ASCII digits/letters in every sentence. Any
language with `mix > 0` deserves a second look: it may be genuinely multiscript
(Japanese, Serbian in the wild) or our block ranges may be leaking (e.g. `hin`
Devanagari + Latin digits counted as "Other").

**Readability proxies are honest but weak.** TTR near 1.0 everywhere — with only
~10 short sentences, almost every word is "unique", so TTR can't discriminate.
Average word length is more informative: `deu`/`fin`/`tur` score high
(agglutinative/compound-heavy), `eng`/`spa`/`por` lower. These are _descriptive_
stats, not readability scores — real readability formulas (Flesch, ARI) need
syllable counts and sentence-level variance we don't have at this scale.

**Script-profile nearest neighbors** mostly return same-script languages — but
the metric is degenerate for singletons: `ara`'s nearest "neighbor" is whatever
happens to share the most Arabic-script trigrams by accident, not a linguistic
claim. Script distance answers "same writing system?", never "related
languages?" — for that you need the n-gram vectors from the language-distance
notebook.
