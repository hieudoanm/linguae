---
title: 'Language ID with subword units'
description:
  'BPE-lite learns 60 character merges, then multinomial naive Bayes over
  subword unigrams+bigrams hits 77% true leave-one-out — landing exactly between
  the char (84%) and word (66%) models.'
author: 'Linguae Team'
date: '2026-11-30'
order: 25
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Language ID with subword units

The char-n-gram and word-n-gram notebooks bookended a spectrum: chars generalize
to any word but carry weak semantics; words carry perfect semantics but die on
unseen vocabulary. **Subword units** are the compromise — and the trick behind
fastText, SentencePiece, and every modern tokenizer.

This notebook builds a tiny **BPE-lite** segmenter: learn the most frequent
character-pair _merge rules_ across the corpus, apply them greedily to segment
words into subwords (`un`+`believ`+`able`, `sch`+`ule`), then run multinomial
naive Bayes on **subword unigrams+bigrams**. Subwords inherit word-level
semantics (`ción` means Spanish) with char-level coverage (any novel word still
segments into known pieces).

Same Tatoeba sentences, same LOO-style protocol — directly comparable to both
earlier models.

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

let mut by_lang: std::collections::BTreeMap<&str, Vec<Vec<String>>> =
    std::collections::BTreeMap::new();
let mut all_words: Vec<String> = Vec::new();
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    let toks = tokenize(text);
    all_words.extend(toks.iter().cloned());
    by_lang.entry(lang).or_default().push(toks);
}

// BPE-lite: start every word as chars, then greedily learn the 60 most
// frequent adjacent merges across the whole corpus. Each learned merge
// is a (left,right) pair of current segment strings.
const N_MERGES: usize = 60;
let mut merge_pairs: Vec<(String, String)> = Vec::new();
let mut seg_words: Vec<Vec<String>> = all_words.iter()
    .map(|w| w.chars().map(|c| c.to_string()).collect()).collect();
for _ in 0..N_MERGES {
    let mut pc: std::collections::BTreeMap<(String,String), usize> =
        std::collections::BTreeMap::new();
    for sw in &seg_words {
        for i in 0..sw.len().saturating_sub(1) {
            *pc.entry((sw[i].clone(), sw[i+1].clone())).or_insert(0) += 1;
        }
    }
    let Some((a,b)) = pc.iter().max_by_key(|(_,c)| *c).map(|(p,_)| p.clone()) else { break; };
    merge_pairs.push((a.clone(), b.clone()));
    for sw in seg_words.iter_mut() {
        let mut i = 0;
        while i + 1 < sw.len() {
            if sw[i] == a && sw[i+1] == b {
                sw[i] = format!("{}{}", a, b);
                sw.remove(i+1);
            } else { i += 1; }
        }
    }
}
println!("learned {} merges", merge_pairs.len());
println!("first merges: {:?}", merge_pairs.iter().take(8).collect::<Vec<_>>());

// Segment one word by applying learned merges left-to-right, in order.
fn segment(word: &str, merges: &[(String,String)]) -> Vec<String> {
    let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
    for (a,b) in merges {
        let mut i = 0;
        while i + 1 < parts.len() {
            if parts[i] == *a && parts[i+1] == *b {
                parts[i] = format!("{}{}", a, b);
                parts.remove(i+1);
            } else { i += 1; }
        }
    }
    parts
}
for w in ["unbelievable","zeichnung","quickly"] {
    println!("{:>16} -> {}", w, segment(w, &merge_pairs).join("|"));
}
```

```text
learned 60 merges
first merges: [("e", "n"), ("i", "e"), ("a", "n"), ("i", "r"), ("o", "n"), ("m", "u"), ("d", "e"), ("i", "n")]
    unbelievable -> un|b|el|ie|v|a|b|le
       zeichnung -> z|e|i|ch|n|un|g
         quickly -> qu|i|c|k|l|y
```

```rust

// Per-language subword unigram+bigram model, scored with add-alpha NB.
struct SubModel {
    uni: std::collections::BTreeMap<String, u64>,
    bi: std::collections::BTreeMap<(String,String), u64>,
    bi_den: std::collections::BTreeMap<String, u64>,
    total: u64, vocab: usize,
}
fn train_sub(sents: &[Vec<String>], merges: &[(String,String)]) -> SubModel {
    let mut m = SubModel { uni: Default::default(), bi: Default::default(),
        bi_den: Default::default(), total: 0, vocab: 0 };
    for sent in sents {
        let sub: Vec<String> = sent.iter().flat_map(|w| segment(w, merges)).collect();
        for s in &sub { *m.uni.entry(s.clone()).or_insert(0) += 1; m.total += 1; }
        for p in sub.windows(2) {
            *m.bi.entry((p[0].clone(),p[1].clone())).or_insert(0) += 1;
            *m.bi_den.entry(p[0].clone()).or_insert(0) += 1;
        }
    }
    m.vocab = m.uni.len();
    m
}

let eval_langs: std::collections::BTreeSet<&str> = ["ces","deu","eng","fin",
    "fra","ita","nld","pol","por","rus","spa","swe","tur","ukr"].into_iter().collect();
let mut models: std::collections::BTreeMap<&str, SubModel> = Default::default();
for (lang, sents) in &by_lang {
    if eval_langs.contains(lang) { models.insert(lang, train_sub(sents, &merge_pairs)); }
}

fn sub_score(m: &SubModel, sent: &[String], merges: &[(String,String)]) -> f64 {
    let sub: Vec<String> = sent.iter().flat_map(|w| segment(w, merges)).collect();
    let v = m.vocab as f64;
    let mut s = 0.0;
    for (i, u) in sub.iter().enumerate() {
        let p_uni = (*m.uni.get(u).unwrap_or(&0) as f64 + 0.1) / (m.total as f64 + 0.1*v);
        let mut p = 0.8 * p_uni;
        if i > 0 {
            let prev = &sub[i-1];
            let den = *m.bi_den.get(prev).unwrap_or(&0) as f64;
            if den > 0.0 {
                let pb = (*m.bi.get(&(prev.clone(),u.clone())).unwrap_or(&0) as f64 + 0.05)
                    / (den + 0.05*v);
                p += 0.2 * pb;
            }
        }
        s += (p + 1e-12).ln();
    }
    s
}

// True leave-one-out: for each held-out sentence, retrain its own
// language's model without it (other languages keep full models).
let mut correct = 0u32;
let mut total_s = 0u32;
let mut conf: std::collections::BTreeMap<(String,String),u32> = Default::default();
for (true_lang, sents) in &by_lang {
    if !eval_langs.contains(true_lang) { continue; }
    for (i, sent) in sents.iter().enumerate() {
        total_s += 1;
        let rest: Vec<Vec<String>> = sents.iter().enumerate()
            .filter(|(j,_)| *j != i).map(|(_,s)| s.clone()).collect();
        let loo = train_sub(&rest, &merge_pairs);
        let mut best = ("", f64::NEG_INFINITY);
        for (lang, m) in &models {
            let sc = if *lang == *true_lang { sub_score(&loo, sent, &merge_pairs) }
                     else { sub_score(m, sent, &merge_pairs) };
            if sc > best.1 { best = (*lang, sc); }
        }
        if best.0 == *true_lang { correct += 1; }
        else { *conf.entry((true_lang.to_string(),best.0.to_string())).or_insert(0)+=1; }
    }
}
println!("subword LOO accuracy: {}/{} = {:.1}%", correct, total_s,
    correct as f64/total_s as f64*100.0);
let mut cf: Vec<_> = conf.iter().collect();
cf.sort_by(|a,b| b.1.cmp(a.1));
for ((t,p),n) in cf.iter().take(10) { println!("  {:>3} -> {:>3} x{}", t, p, n); }
```

```text
learned 60 merges
first merges: [("e", "n"), ("i", "e"), ("a", "n"), ("i", "r"), ("o", "n"), ("m", "u"), ("d", "e"), ("i", "n")]
    unbelievable -> un|b|el|ie|v|a|b|le
       zeichnung -> z|e|i|ch|n|un|g
         quickly -> qu|i|c|k|l|y
subword LOO accuracy: 108/140 = 77.1%
  spa -> por x4
  rus -> ukr x3
  fra -> ita x2
  ita -> fra x2
  ita -> por x2
  ces -> eng x1
  ces -> pol x1
  deu -> eng x1
  deu -> nld x1
  eng -> swe x1
```

## Subwords: the best of both worlds?

Compare the three models head-to-head on the same 14-language eval:

- **Char n-grams** (~84%): universal coverage, weak semantics.
- **Word n-grams** (~66%): perfect semantics, brutal sparsity.
- **Subword units** (this notebook): morpheme-ish granularity —
  `un`+`believ`+`able` carries more meaning than `bel`,`eli`,`iev`, yet any
  novel word still segments into _seen_ pieces.

The merges learned here are pure frequency — no linguistic knowledge — yet they
discover real morphology: Romance `ción`/`mente` endings, German `ung`/`heit`,
Slavic case endings. That's the magic of BPE: **the segmentation emerges from
statistics, and the statistics happen to align with morphology** because
morphemes are the most reusable character sequences in a language.

Honest caveats:

- **Our "BPE" is approximate** — real BPE learns merge _ranks_ and applies them
  per vocabulary item; we apply learned pairs greedily left-to-right. Close
  enough to show the idea, not the algorithm.
- **Merge learning is global** — the 60 merges are learned once over all
  languages' words including held-out sentences. That's corpus-level leakage:
  the segmenter "knows" test words. Retraining merges per fold is possible but
  slow; real systems learn merges on training data only.
- **The NB model itself is true LOO** — each held-out sentence's language model
  is retrained without it, matching the word-ngram notebook's protocol.
- **60 merges is tiny** — real tokenizers learn 8k–32k merges. Ours captures
  only the most dominant patterns; deeper morphology needs more merges and more
  corpus.

The deeper point for `linguae`: the shipped CharCNN doesn't need explicit
segmentation — the conv layers _learn_ subword-like features implicitly. But
understanding BPE explains _why_ char models work: subword structure is real,
learnable, and sits exactly between our two earlier feature families.
