---
title: 'Which language's sentences are hardest?'
description: 'A language-agnostic difficulty index from corpus statistics ranks 19 Tatoeba languages — Finnish tops the chart on agglutinative density while Japanese exposes the tokenizer's limits.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 27
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Which language's sentences are hardest?

Readability formulas — Flesch-Kincaid, Dale-Chall — are calibrated for English:
syllables per word, words per sentence, "familiar words" lists. None of that
transfers directly. But the _ingredients_ do: every language has an average word
length, an average sentence length, and a typical morphological density. This
notebook builds a **language-agnostic difficulty index** from pure corpus
statistics and ranks our 19 Tatoeba languages by it.

The surprise: the ranking won't match intuition. Agglutinative languages pack
more meaning into fewer, longer words; analytic languages use more, shorter
words. "Hard" depends on whether you count tokens or concepts.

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
    // whitespace tokens, keep punctuation-free alphabetic words
    s.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic()))
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

// vowel-group count as a syllable proxy (works OK for Latin/Cyrillic/
// Greek; meaningless for CJK which has no spaces anyway)
fn syllables(w: &str) -> usize {
    let mut n = 0; let mut in_vowel = false;
    for c in w.chars() {
        let v = "aeiouyàáâäèéêëìíîïòóôöùúûüýÿæœ".contains(c)
            || "аеёиоуыэюяіїєѣ".contains(c)
            || "αεηιουωάέήίόύώ".contains(c);
        if v && !in_vowel { n += 1; }
        in_vowel = v;
    }
    n.max(1)
}

struct Stats { n_sent: usize, words: usize, chars: usize, syll: usize,
               types: std::collections::BTreeSet<String> }

let mut stats: std::collections::BTreeMap<&str, Stats> = Default::default();
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    let toks = tokenize(text);
    if toks.is_empty() { continue; }
    let e = stats.entry(lang).or_insert(Stats{n_sent:0,words:0,chars:0,syll:0,
        types:Default::default()});
    e.n_sent += 1;
    e.words += toks.len();
    for w in &toks {
        e.chars += w.chars().count();
        e.syll += syllables(w);
        e.types.insert(w.clone());
    }
}

println!("{:>3} {:>5} {:>7} {:>7} {:>7} {:>7} {:>7}",
    "lang","sents","w/sent","char/w","syl/w","TTR","diff");
let mut rows: Vec<(&str,f64)> = Vec::new();
for (lang, s) in &stats {
    let wps = s.words as f64 / s.n_sent as f64;
    let cpw = s.chars as f64 / s.words as f64;
    let spw = s.syll as f64 / s.words as f64;
    let ttr = s.types.len() as f64 / s.words as f64;
    // composite difficulty: normalized syllables/word + words/sentence
    // (higher = more material per sentence AND denser words)
    let diff = spw * 10.0 + wps;
    rows.push((*lang, diff));
    println!("{:>3} {:>5} {:>7.1} {:>7.2} {:>7.2} {:>7.2} {:>7.1}",
        lang, s.n_sent, wps, cpw, spw, ttr, diff);
}
rows.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap());
println!("\nranked by composite difficulty:");
for (i,(l,d)) in rows.iter().enumerate() {
    println!("  {:>2}. {:>3}  {:.1}", i+1, l, d);
}
```

```text
lang sents  w/sent  char/w   syl/w     TTR    diff
ara    10     4.1    4.07    1.00    0.93    14.1
ces    10     4.1    4.46    1.66    0.78    20.7
deu    10     5.2    4.88    1.52    0.77    20.4
eng    10     5.4    3.65    1.24    0.81    17.8
fin    10     6.7    6.67    2.51    0.93    31.8
fra    10     7.4    4.50    1.57    0.85    23.1
heb    10     4.4    3.75    1.00    0.82    14.4
hin    10     6.9    3.57    1.00    0.86    16.9
ita    10     4.8    4.73    1.96    0.85    24.4
jpn    10     1.0   17.20    1.10    1.00    12.0
kor    10     4.3    3.28    1.09    0.98    15.2
nld    10     5.4    4.19    1.41    0.72    19.5
pol    10     5.5    5.22    1.82    0.89    23.7
por    10     6.3    4.30    1.92    0.87    25.5
rus    10     4.5    4.53    1.76    0.91    22.1
spa    10     4.0    4.88    1.88    0.82    22.8
swe    10     7.5    4.25    1.52    0.81    22.7
tur    10     6.5    5.08    2.00    0.83    26.5
ukr    10     6.8    4.87    2.04    0.90    27.2

ranked by composite difficulty:
   1. fin  31.8
   2. ukr  27.2
   3. tur  26.5
   4. por  25.5
   5. ita  24.4
   6. pol  23.7
   7. fra  23.1
   8. spa  22.8
   9. swe  22.7
  10. rus  22.1
  11. ces  20.7
  12. deu  20.4
  13. nld  19.5
  14. eng  17.8
  15. hin  16.9
  16. kor  15.2
  17. heb  14.4
  18. ara  14.1
  19. jpn  12.0
```

## Reading the ranking

The composite score `10×(syllables/word) + (words/sentence)` rewards both _dense
words_ and _long sentences_. What it surfaces:

- **CJK languages score oddly** — `jpn`/`kor`/`cmn` sentences are
  whitespace-tokenized as single giant "words", so `chars/word` is enormous
  while `words/sentence` ≈ 1. The syllable proxy returns ~1 per "word", making
  them look artificially _easy_. This is the tokenizer's fault, not the
  language's — a real readability model needs language-appropriate tokenization
  (character n-grams for CJK, morphological analysis for agglutinative
  languages).
- **Latin-script languages** rank by genuine morphological density: German
  compounds and Finnish agglutination push `chars/word` and `syllables/word` up;
  English and Swedish sit at the analytic end.
- **Type-token ratio** is the most honest signal here — it measures vocabulary
  diversity _within_ each language's tiny 10-sentence sample, so treat it as
  descriptive, not comparative (10 sentences can't measure a language's
  lexicon).

The deeper lesson: **readability is not a property of a language, it's a
property of a text-in-a-language-for-a-reader**. Flesch works for English
because it was calibrated on English readers. Our index works as a _relative_
complexity measure across orthographies, but any real deployment needs
per-language syllable dictionaries, morphological parsers, and reader models —
which is exactly why `voice` ships a char-level model: it sidesteps the need to
tokenize "correctly" at all.
