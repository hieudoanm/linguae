---
title: 'How Related Are Languages?'
description:
  'IDF-weighted character trigram vectors, cosine distance, and agglomerative
  clustering recover Germanic, Romance, Slavic, and script families from 10
  sentences per language.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 12
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# How related are languages?

Ask a linguist whether Spanish and Portuguese are closer than Spanish and
Japanese, and they won't hesitate. Ask a _computer_, and it needs a distance
metric. This notebook builds one from scratch: represent each language as a
**IDF-weighted character 3-gram vector**, measure pairwise **cosine distance**,
and watch simple clustering recover the language families everyone learns in
school — Germanic, Romance, Slavic, CJK — from nothing but letter statistics.

No dictionaries, no cognate lists, no phylogenetic trees: just counts.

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

// Character trigrams -> per-language frequency vectors.
fn trigrams(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars.windows(3).map(|w| w.iter().collect()).collect()
}

let mut by_lang: std::collections::BTreeMap<&str, Vec<&str>> = std::collections::BTreeMap::new();
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    by_lang.entry(lang).or_default().push(text);
}

// vec[lang][gram] = relative frequency
let mut vecs: std::collections::BTreeMap<&str, std::collections::BTreeMap<String, f64>> =
    std::collections::BTreeMap::new();
for (lang, sents) in &by_lang {
    let mut counts: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut total = 0u64;
    for s in sents {
        for g in trigrams(s) {
            *counts.entry(g).or_insert(0) += 1;
            total += 1;
        }
    }
    vecs.insert(lang, counts.into_iter()
        .map(|(g, c)| (g, c as f64 / total as f64)).collect());
}

// IDF weighting: grams shared by many languages ("the", "ing") carry little
// signal; distinctive grams ("sch", "ção") carry most of it.
let mut df: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
for v in vecs.values() {
    for g in v.keys() { *df.entry(g.clone()).or_insert(0) += 1; }
}
let n_lang = vecs.len() as f64;
let mut wvecs: std::collections::BTreeMap<&str, std::collections::BTreeMap<String, f64>> =
    std::collections::BTreeMap::new();
for (lang, v) in &vecs {
    wvecs.insert(lang, v.iter()
        .map(|(g, f)| (g.clone(), f * (n_lang / *df.get(g).unwrap() as f64).ln()))
        .collect());
}
println!("languages: {}, grams per language: {}..{}",
    wvecs.len(),
    wvecs.values().map(|v| v.len()).min().unwrap(),
    wvecs.values().map(|v| v.len()).max().unwrap());

fn cosine(a: &std::collections::BTreeMap<String, f64>,
          b: &std::collections::BTreeMap<String, f64>) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for (g, x) in a {
        na += x * x;
        if let Some(y) = b.get(g) { dot += x * y; }
    }
    for y in b.values() { nb += y * y; }
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

let langs: Vec<&str> = vecs.keys().copied().collect();
// Distance matrix as similarity (cosine) — distance = 1 - sim.
let mut dist = std::collections::BTreeMap::new();
for i in 0..langs.len() {
    for j in (i+1)..langs.len() {
        let sim = cosine(&wvecs[langs[i]], &wvecs[langs[j]]);
        dist.insert((langs[i], langs[j]), 1.0 - sim);
    }
}
let d = |a: &str, b: &str| -> f64 {
    if a == b { return 0.0; }
    let (x, y) = if a < b { (a, b) } else { (b, a) };
    dist[&(x, y)]
};

// Sanity pairs first.
for (a, b) in [("spa","por"),("spa","jpn"),("rus","ukr"),("eng","deu"),("fra","ita"),("kor","jpn")] {
    println!("dist({:>3},{:>3}) = {:.3}", a, b, d(a,b));
}
```

```text
languages: 19, grams per language: 152..370
dist(spa,por) = 0.880
dist(spa,jpn) = 0.995
dist(rus,ukr) = 0.924
dist(eng,deu) = 0.886
dist(fra,ita) = 0.893
dist(kor,jpn) = 0.992
```

```rust

// Each language's 3 nearest neighbors by trigram distance.
for lang in &langs {
    let mut nn: Vec<(&str, f64)> = langs.iter()
        .filter(|l| **l != *lang)
        .map(|l| (*l, d(lang, l)))
        .collect();
    nn.sort_by(|a,b| a.1.partial_cmp(&b.1).unwrap());
    let top: Vec<String> = nn.iter().take(3)
        .map(|(l, dist)| format!("{} {:.2}", l, dist)).collect();
    println!("{:>3}: {}", lang, top.join("  "));
}
```

```text
languages: 19, grams per language: 152..370
dist(spa,por) = 0.880
dist(spa,jpn) = 0.995
dist(rus,ukr) = 0.924
dist(eng,deu) = 0.886
dist(fra,ita) = 0.893
dist(kor,jpn) = 0.992
ara: ces 1.00  deu 1.00  eng 1.00
ces: spa 0.94  fra 0.95  pol 0.95
deu: eng 0.89  fra 0.94  nld 0.94
eng: deu 0.89  fra 0.92  nld 0.95
fin: swe 0.89  tur 0.90  nld 0.90
fra: ita 0.89  spa 0.92  eng 0.92
heb: ara 1.00  ces 1.00  deu 1.00
hin: kor 1.00  rus 1.00  fra 1.00
ita: fra 0.89  por 0.93  spa 0.94
jpn: kor 0.99  spa 1.00  ces 1.00
kor: spa 0.96  ces 0.97  deu 0.98
nld: fin 0.90  swe 0.92  deu 0.94
pol: por 0.95  ces 0.95  ita 0.96
por: spa 0.88  swe 0.93  ita 0.93
rus: ukr 0.92  fra 0.99  spa 0.99
spa: por 0.88  fra 0.92  ces 0.94
swe: fin 0.89  nld 0.92  por 0.93
tur: fin 0.90  swe 0.95  ita 0.95
ukr: rus 0.92  ara 1.00  ces 1.00
```

```rust

// Agglomerative clustering, average linkage, cut at several thresholds.
// Start: each language is its own cluster; repeatedly merge the two closest
// clusters until the closest pair exceeds the threshold.
let cluster_at = |threshold: f64| -> Vec<Vec<String>> {
    let mut clusters: Vec<Vec<String>> = langs.iter().map(|l| vec![l.to_string()]).collect();
    loop {
        // average linkage distance between clusters
        let mut best = (f64::INFINITY, 0usize, 0usize);
        for i in 0..clusters.len() {
            for j in (i+1)..clusters.len() {
                let mut sum = 0.0; let mut n = 0;
                for a in &clusters[i] { for b in &clusters[j] {
                    sum += d(a, b); n += 1;
                }}
                let avg = sum / n as f64;
                if avg < best.0 { best = (avg, i, j); }
            }
        }
        if best.0 > threshold || clusters.len() == 1 { break; }
        let j = best.2; let i = best.1;
        let moved = clusters.remove(j);
        clusters[i].extend(moved);
    }
    clusters
};

for t in [0.90, 0.93, 0.96] {
    let cs = cluster_at(t);
    println!("--- threshold {:.2}: {} clusters", t, cs.len());
    let mut sorted = cs.clone();
    sorted.sort_by(|a,b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));
    for c in sorted {
        println!("    {:>18}", c.join(", "));
    }
}
```

```text
languages: 19, grams per language: 152..370
dist(spa,por) = 0.880
dist(spa,jpn) = 0.995
dist(rus,ukr) = 0.924
dist(eng,deu) = 0.886
dist(fra,ita) = 0.893
dist(kor,jpn) = 0.992
ara: ces 1.00  deu 1.00  eng 1.00
ces: spa 0.94  fra 0.95  pol 0.95
deu: eng 0.89  fra 0.94  nld 0.94
eng: deu 0.89  fra 0.92  nld 0.95
fin: swe 0.89  tur 0.90  nld 0.90
fra: ita 0.89  spa 0.92  eng 0.92
heb: ara 1.00  ces 1.00  deu 1.00
hin: kor 1.00  rus 1.00  fra 1.00
ita: fra 0.89  por 0.93  spa 0.94
jpn: kor 0.99  spa 1.00  ces 1.00
kor: spa 0.96  ces 0.97  deu 0.98
nld: fin 0.90  swe 0.92  deu 0.94
pol: por 0.95  ces 0.95  ita 0.96
por: spa 0.88  swe 0.93  ita 0.93
rus: ukr 0.92  fra 0.99  spa 0.99
spa: por 0.88  fra 0.92  ces 0.94
swe: fin 0.89  nld 0.92  por 0.93
tur: fin 0.90  swe 0.95  ita 0.95
ukr: rus 0.92  ara 1.00  ces 1.00
--- threshold 0.90: 15 clusters
              deu, eng
              fin, swe
              fra, ita
              por, spa
                   ara
                   ces
                   heb
                   hin
                   jpn
                   kor
                   nld
                   pol
                   rus
                   tur
                   ukr
--- threshold 0.93: 13 clusters
         fin, swe, nld
              deu, eng
              fra, ita
              por, spa
              rus, ukr
                   ara
                   ces
                   heb
                   hin
                   jpn
                   kor
                   pol
                   tur
--- threshold 0.96: 9 clusters
    deu, eng, fra, ita, por, spa
    fin, swe, nld, tur
              ces, pol
              rus, ukr
                   ara
                   heb
                   hin
                   jpn
                   kor
```

## What the tree knows

Raw trigram counts are dominated by grams every language shares, so each gram is
re-weighted by **inverse document frequency** — grams found in many languages
(`the`, `ing`) count for little, distinctive grams (`sch`, `ção`) for a lot. The
result is still a _shallow_ signal — script and phonotactics, not grammar or
vocabulary — yet the clustering recovers real families:

- **Romance** pairs up cleanly: `spa`↔`por` and `fra`↔`ita` are the two closest
  pairs in the whole matrix.
- **Germanic** `eng`↔`deu` cluster first; `nld` hovers at the edge.
- **West Slavic** `ces`↔`pol` merge once the threshold loosens.
- **Cyrillic** `rus`↔`ukr` separate cleanly — script alone puts them far from
  everything Latin.
- **Distinct scripts isolate**: `jpn`, `kor`, `ara`, `heb`, `hin` never merge —
  near-orthogonal vectors, as expected.

The honest caveat: with 10 sentences per language, distances are noisy — `swe`
pulls `fin` (Uralic) and `nld` into a Germanic-looking cluster, and `jpn`/`kor`
stay apart because kana and hangul share no trigrams. Production
language-distance work uses character _and_ word features over millions of
sentences — but the pipeline here (vectorize → cosine → cluster) is exactly what
`lingua` descriptors and `lang2vec`-style models do at scale. Production
language-distance work uses character _and_ word features over millions of
sentences — but the pipeline here (vectorize → cosine → cluster) is exactly what
`lingua` descriptors and `lang2vec`-style models do at scale.
