---
title: 'A Tiny Character-Level Language Model'
description:
  'Count character trigrams per language, score held-out text by perplexity, and
  sample generations — a minimal LM that shows why small data gives bad text but
  useful probabilities.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 10
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# A tiny character-level language model

A language model answers one question: _how surprising is the next character?_
Strip away the deep-learning machinery and the whole idea reduces to counting:
for every pair of preceding characters, how often does each possible next
character follow?

This notebook trains an **order-2 character model** — context = previous 2 chars
— independently for four languages (`eng`, `spa`, `fin`, `jpn`) on the Tatoeba
sample, then measures **perplexity** on held-out sentences and _generates_ text
by sampling from the learned distributions. With ~80 training sentences per
language the model will produce charming gibberish — which is exactly the
lesson: probability estimates are useful long before the samples look like
language.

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

// Group by language; first 8 sentences train, last 2 held out.
let mut by_lang: std::collections::BTreeMap<&str, Vec<&str>> = std::collections::BTreeMap::new();
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    by_lang.entry(lang).or_default().push(text);
}

// Order-2 char model: counts[context][next_char].
struct CharModel {
    counts: std::collections::BTreeMap<String, std::collections::BTreeMap<char, u64>>,
    vocab: std::collections::BTreeSet<char>,
    total: u64,
}

fn train_model(sents: &[&str]) -> CharModel {
    let mut m = CharModel {
        counts: std::collections::BTreeMap::new(),
        vocab: std::collections::BTreeSet::new(),
        total: 0,
    };
    for s in sents {
        let chars: Vec<char> = s.chars().collect();
        for w in chars.windows(3) {
            let ctx: String = w[..2].iter().collect();
            let next = w[2];
            *m.counts.entry(ctx).or_default().entry(next).or_insert(0) += 1;
            m.vocab.insert(next);
            m.total += 1;
        }
    }
    m
}

// Add-k smoothed probability of `next` given `ctx`.
fn prob(m: &CharModel, ctx: &str, next: char) -> f64 {
    let k = 0.05;
    let c = m.counts.get(ctx).and_then(|d| d.get(&next)).copied().unwrap_or(0) as f64;
    let denom = m.counts.get(ctx).map(|d| d.values().sum::<u64>() as f64).unwrap_or(0.0)
        + k * m.vocab.len() as f64;
    (c + k) / denom
}

fn perplexity(m: &CharModel, sents: &[&str]) -> f64 {
    let mut ln_p = 0.0;
    let mut n = 0usize;
    for s in sents {
        let chars: Vec<char> = s.chars().collect();
        for w in chars.windows(3) {
            let ctx: String = w[..2].iter().collect();
            ln_p += prob(m, &ctx, w[2]).ln();
            n += 1;
        }
    }
    (-(ln_p / n as f64)).exp()
}

let showcase = ["eng", "spa", "fin", "jpn"];
let mut models: std::collections::BTreeMap<&str, CharModel> = std::collections::BTreeMap::new();
let mut heldout: std::collections::BTreeMap<&str, Vec<&str>> = std::collections::BTreeMap::new();
for lang in showcase {
    let sents = &by_lang[lang];
    models.insert(lang, train_model(&sents[..8]));
    heldout.insert(lang, sents[8..].to_vec());
    let m = &models[lang];
    println!("{:>3}: {} contexts, {} vocab chars, perplexity {:.1}",
        lang, m.counts.len(), m.vocab.len(), perplexity(m, &heldout[lang]));
}
```

```text
eng: 112 contexts, 33 vocab chars, perplexity 30.5
spa: 111 contexts, 35 vocab chars, perplexity 31.6
fin: 154 contexts, 24 vocab chars, perplexity 22.2
jpn: 113 contexts, 70 vocab chars, perplexity 70.0
```

```rust

// Deterministic LCG so sampling is reproducible across runs.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
}

// Sample `len` chars: start from a 2-char context, then always extend.
fn sample(m: &CharModel, seed: &str, len: usize, rng: &mut Rng) -> String {
    let mut out: Vec<char> = seed.chars().collect();
    while out.len() < len {
        let ctx: String = out[out.len()-2..].iter().collect();
        // Weighted choice over vocab with the same add-k smoothing as prob().
        let k = 0.05;
        let denom = m.counts.get(&ctx).map(|d| d.values().sum::<u64>() as f64).unwrap_or(0.0)
            + k * m.vocab.len() as f64;
        let mut r = (rng.below(1_000_000) as f64 / 1_000_000.0) * denom;
        let mut pick = *m.vocab.iter().next().unwrap();
        for c in &m.vocab {
            let cnt = m.counts.get(&ctx).and_then(|d| d.get(c)).copied().unwrap_or(0) as f64;
            r -= cnt + k;
            if r <= 0.0 { pick = *c; break; }
        }
        out.push(pick);
    }
    out.iter().collect()
}

let mut rng = Rng(42);
for lang in showcase {
    let m = &models[lang];
    let text = sample(m, "  ", 70, &mut rng);
    println!("{:>3} | {}", lang, text.trim());
}
```

```text
eng: 112 contexts, 33 vocab chars, perplexity 30.5
spa: 111 contexts, 35 vocab chars, perplexity 31.6
fin: 154 contexts, 24 vocab chars, perplexity 22.2
jpn: 113 contexts, 70 vocab chars, perplexity 70.0
eng | 80hpkMocs8'rm1.bvJlMkbd!f18tMrb1rrywtJur"t"rg0Mt.ewotJdrm!w.udti.aaf
spa | v88ipp.yam"1o!8.udliz8ei0c8pasñy,ej?remgy0uqysgyvn. 8lMé.qoouéqjyánp
fin | yrjrpisä vaanatl..v,linen eläöt,aSmysä au.isä yhuhvlukeejp jon s.i ö
jpn | 界誕せうe。分まもな分言ドしlで「らょ良１かーどょエにrら。ちら誕言てわいっrたイきっ世のめ。わ」８と０し歳２世誕っ８けエ界。誕がす。イ
```

## What the numbers mean

Perplexity is `exp` of the average negative log-likelihood — a score of **P**
means the model is as surprised as if it faced `P` equally likely choices at
every step. Lower is better; a uniform model over ~400 characters scores ~400.
Our tiny models land far below that because character transitions are highly
predictable (`q`→`u`, kana→kana, Arabic letter shapes), but far above a real LM
— OpenVoice's char-CNN effectively learns a much richer conditional
distribution.

The samples show the flip side: with only ~80 sentences the model memorised
fragments (`fin` will produce plausible-looking letter salad, `jpn` short kana
runs) but no syntax. Probability mass is concentrated on seen contexts; unseen
contexts fall back to the smoothed prior and produce noise. This is the
bias-variance trade-off in its purest form — and the reason language models need
_both_ lots of data and, eventually, neural smoothing.
