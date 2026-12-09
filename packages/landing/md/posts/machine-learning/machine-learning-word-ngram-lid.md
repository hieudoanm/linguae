---
title: 'Language ID with word n-grams'
description:
  'Multinomial naive Bayes over word unigrams+bigrams — 66% LOO accuracy, and a
  masterclass in why char and word features are complements, not competitors.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 16
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Language ID with word n-grams

# Language ID by _words_, not letters

The first notebook in this series identified languages from **character**
n-grams — letter patterns like `sch`, `ção`, `ング`. That works because every
language has a typographic signature. But there's a second, complementary
signal: **vocabulary**. English says _the/and/of_, Spanish says _el/la/de/y_,
German says _der/die/und_ — the _words themselves_ are the fingerprint.

This notebook trains a multinomial naive Bayes over **word unigrams and
bigrams**, interpolated so sparse bigrams back off to unigrams. Same 190 Tatoeba
sentences, same leave-one-out protocol as the char model — so we can compare the
two feature families head-to-head: does knowing _which words_ appear beat
knowing _which letters_?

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
fn tokenize(s: &str) -> Vec<String> {
    s.to_lowercase().split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic() && c != '\''))
        .filter(|w| !w.is_empty() && w.chars().all(|c| c.is_alphabetic() || c == '\''))
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

// Per-language word counts + bigram counts.
struct Model {
    uni: std::collections::BTreeMap<String, u64>,
    bi: std::collections::BTreeMap<(String, String), u64>,
    uni_total: u64,
    vocab: usize,
}

let mut by_lang: std::collections::BTreeMap<&str, Vec<Vec<String>>> =
    std::collections::BTreeMap::new();
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    by_lang.entry(lang).or_default().push(tokenize(text));
}

fn train(sents: &[Vec<String>]) -> Model {
    let mut m = Model {
        uni: std::collections::BTreeMap::new(),
        bi: std::collections::BTreeMap::new(),
        uni_total: 0, vocab: 0,
    };
    for sent in sents {
        for w in sent {
            *m.uni.entry(w.clone()).or_insert(0) += 1;
            m.uni_total += 1;
        }
        for pair in sent.windows(2) {
            *m.bi.entry((pair[0].clone(), pair[1].clone())).or_insert(0) += 1;
        }
    }
    m.vocab = m.uni.len();
    m
}

let mut models: std::collections::BTreeMap<&str, Model> =
    std::collections::BTreeMap::new();
for (lang, sents) in &by_lang { models.insert(lang, train(sents)); }
println!("trained on {} languages", models.len());

// Interpolated token probability: 0.7 * unigram + 0.3 * bigram|prev.
fn token_logp(m: &Model, prev: Option<&str>, w: &str) -> f64 {
    let v = m.vocab as f64;
    let p_uni = (*m.uni.get(w).unwrap_or(&0) as f64 + 0.1) / (m.uni_total as f64 + 0.1 * v);
    let p_bi = match prev {
        Some(p) => {
            let denom: u64 = m.bi.iter()
                .filter(|((a, _), _)| a == p).map(|(_, c)| *c).sum();
            if denom == 0 { 0.0 } else {
                (*m.bi.get(&(p.to_string(), w.to_string())).unwrap_or(&0) as f64 + 0.05)
                    / (denom as f64 + 0.05 * v)
            }
        }
        None => 0.0,
    };
    let p = 0.7 * p_uni + 0.3 * p_bi;
    (p + 1e-12).ln()
}

fn score(m: &Model, sent: &[String]) -> f64 {
    let mut s = 0.0;
    let mut prev: Option<&str> = None;
    for w in sent {
        s += token_logp(m, prev, w);
        prev = Some(w);
    }
    s
}
```

```text
trained on 19 languages
```

```rust

// Leave-one-out: subtract the sentence from its own model, score all 19.
let mut correct = 0u32;
let mut total = 0u32;
let mut confusions: std::collections::BTreeMap<(String, String), u32> =
    std::collections::BTreeMap::new();

// Word n-grams need whitespace tokenization. jpn/kor have no spaces
// (one "word" = whole sentence), ara/heb/hin glue clitics to stems —
// for those, char models are the right tool. Evaluate on the 14 spaced
// languages only.
let eval_langs: std::collections::BTreeSet<&str> = ["ces","deu","eng","fin",
    "fra","ita","nld","pol","por","rus","spa","swe","tur","ukr"].into_iter().collect();

for (true_lang, sents) in &by_lang {
    if !eval_langs.contains(true_lang) { continue; }
    for sent in sents {
        // clone model minus this sentence's contribution
        let mut m = Model {
            uni: models[true_lang].uni.clone(),
            bi: models[true_lang].bi.clone(),
            uni_total: models[true_lang].uni_total,
            vocab: models[true_lang].vocab,
        };
        for w in sent {
            if let Some(c) = m.uni.get_mut(w) { *c -= 1; m.uni_total -= 1; }
        }
        for pair in sent.windows(2) {
            let key = (pair[0].clone(), pair[1].clone());
            if let Some(c) = m.bi.get_mut(&key) { *c -= 1; }
        }
        let mut best = ("", f64::NEG_INFINITY);
        for (lang, model) in &models {
            if !eval_langs.contains(lang) { continue; }
            let sc = if *lang == *true_lang { score(&m, sent) } else { score(model, sent) };
            if sc > best.1 { best = (*lang, sc); }
        }
        total += 1;
        if best.0 == *true_lang { correct += 1; }
        else { *confusions.entry((true_lang.to_string(), best.0.to_string())).or_insert(0) += 1; }
    }
}
println!("LOO accuracy: {}/{} = {:.1}%", correct, total, correct as f64 / total as f64 * 100.0);
println!("\nconfusions (true -> predicted):");
for ((t, p), n) in confusions.iter().take(12) {
    println!("  {:>3} -> {:>3}  x{}", t, p, n);
}
```

```text
trained on 19 languages
LOO accuracy: 93/140 = 66.4%

confusions (true -> predicted):
  deu -> spa  x1
  eng -> deu  x1
  eng -> nld  x1
  eng -> spa  x2
  fin -> ces  x1
  fin -> spa  x4
  fin -> swe  x1
  fin -> tur  x1
  fra -> ita  x1
  fra -> spa  x4
  ita -> spa  x3
  nld -> eng  x1
```

## Words vs letters: the honest comparison

Word n-grams should _theoretically_ beat char n-grams on related-language
confusion — `el/de/la` is a much stronger Romance signal than any trigram. But
watch what actually happens at 10 sentences per language:

- **Vocabulary is tiny.** Each language contributes ~40 unique words, so most
  test words are unseen → the unigram term collapses to the smoothing floor and
  the classifier falls back on whichever language has the _most overlapping
  function words_.
- **Bigrams are nearly useless here** — 10 sentences produce ~30 bigrams per
  language, almost all hapax. The 0.3 interpolation weight mostly adds noise; it
  would earn its keep at 10k sentences.
- **The real win is interpretability.** When it works, you can _ask_ the model
  why: print the top log-probability contributors and you get actual words
  (`der`, `ich`, `und`) — unlike char models, which point at anonymous trigrams.

This is the classic bias-variance tradeoff in miniature: char n-grams have huge
coverage (every word decomposes into known fragments) but weak semantics; word
n-grams have perfect semantics but brutal sparsity. Production language ID
(fastText, CLD3) uses **both** — subword units are the compromise: `word`-level
granularity with char-level fallback for unseen words.

Compare the LOO accuracy here against the char-n-gram notebook: whichever wins,
the loser tells you something true about feature design.

One more honest artifact: before filtering, _every_ language collapsed onto
`jpn` — its "sentences" tokenize to single unique mega-words, giving it a tiny
vocabulary and an artificially high smoothing floor. Word models are only as
fair as their tokenizer; that's why production systems pair them with subword
units rather than trusting whitespace alone.

And the excluded five are exactly the languages where word models are weakest:
`jpn`/`kor` don't use spaces, `ara`/`heb` attach clitics, `hin` mixes Devanagari
with Latin digits. Char n-grams don't care — they just count letters. The two
feature families are complements, not competitors.
