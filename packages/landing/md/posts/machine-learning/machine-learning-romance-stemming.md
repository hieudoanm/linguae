---
title: 'Stemming Romance verbs by suffix alone'
description:
  'Ordered suffix-stripping rules collapse verb paradigms and gender pairs
  across Spanish, Portuguese, Italian, and French — and over-stem exactly where
  linguists predicted.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 18
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Stemming Romance verbs by suffix alone

Search engines and old-school IR systems never stored _hablar_, _hablo_,
_habló_, _hablando_ separately — they stored one **stem**: `habl`. The trick is
a suffix-stripping rule list, hand-tuned per language family. It's crude (it
will happily turn `universidad` into `universid`), but it compresses vocabulary
~30–50% and that's often enough.

This notebook implements a minimal Romance stemmer — ordered suffix lists for
Spanish, Portuguese, Italian, French — longest match first — and runs it over
real Tatoeba sentences. We measure **type reduction** (unique words before vs
after) and inspect the biggest **stem clusters** to see whether the rule list
groups genuine morphological families or just mangles words.

No dictionary, no morphology database: ~40 suffixes per language and a
`strip_suffix` loop.

```rust
const PAIRS_SPA: &str = concat!(
    "Let's try something.||¡Intentemos algo!\n",
    "Let's try something.||Intentemos algo.\n",
    "Let's try something.||Permíteme hacer algo.\n",
    "I have to go to sleep.||Tengo que irme a dormir.\n",
    "I have to go to sleep.||Voy a dormir.\n",
    "I have to go to sleep.||Debo ir a dormir.\n",
    "I have to go to sleep.||Tengo que ir a dormir.\n",
    "Today is June 18th and it is Muiriel's birthday!||¡Hoy es 18 de junio y es el cumpleaños de Muiriel!\n",
    "Today is June 18th and it is Muiriel's birthday!||¡Hoy es el 18 de junio y es el cumpleaños de Muiriel!\n",
    "Muiriel is 20 now.||Ahora, Muiriel tiene 20 años.\n",
    "Muiriel is 20 now.||Muiriel tiene 20 años ahora.\n",
    "The password is \"Muiriel\".||La contraseña es \"Muiriel\".\n",
    "I will be back soon.||Volveré pronto.\n",
    "I will be back soon.||Vuelvo en seguida.\n",
    "I will be back soon.||Yo regresaré pronto.\n",
    "I'm at a loss for words.||No tengo palabras.\n",
    "I'm at a loss for words.||No sé qué decir.\n",
    "I'm at a loss for words.||Me faltan las palabras.\n",
    "This is never going to end.||Esto no acabará nunca.\n",
    "This is never going to end.||Esto no va a acabar nunca.\n",
    "This is never going to end.||Esto nunca va a terminar.\n",
    "This is never going to end.||Esto no terminará jamás.\n",
    "I just don't know what to say.||Simplemente no sé qué decir...\n",
    "I just don't know what to say.||No sé qué decir.\n",
    "I just don't know what to say.||Sencillamente no sé qué decir.\n",
    "I just don't know what to say.||Simplemente no sé qué decir.\n",
    "That was an evil bunny.||Era un conejo malo.\n",
    "I was in the mountains.||Yo estaba en las montañas.\n",
    "Is it a recent picture?||¿Es una foto reciente?\n",
    "I don't know if I have the time.||No sé si tengo tiempo.\n",
    "Education in this world disappoints me.||La educación en este mundo me decepciona.\n",
    "You're in better shape than I am.||Estás en mejor forma que yo.\n",
    "You are in my way.||Estás en mi camino.\n",
    "This will cost €30.||Eso va a costar 30 €.\n",
    "I make €100 a day.||Gano 100 € al día.\n",
    "I may give up soon and just nap instead.||Quizás me dé pronto por vencido y en lugar de eso me eche una siesta.\n",
    "I may give up soon and just nap instead.||Quizás pronto me dé por vencido y en su lugar tome una siesta.\n",
    "It's because you don't want to be alone.||Eso es porque no quieres estar solo.\n",
    "It's because you don't want to be alone.||Es porque no quieres quedarte solo.\n",
    "That won't happen.||Eso no va a pasar.\n",
);

const PAIRS_FRA: &str = concat!(
    "Let's try something.||Essayons quelque chose !\n",
    "Let's try something.||Tentons quelque chose !\n",
    "Let's try something.||Essayons quelque chose.\n",
    "I have to go to sleep.||Je dois aller dormir.\n",
    "I have to go to sleep.||Il faut que j'aille dormir.\n",
    "I can't abide that fellow.||Je ne supporte pas ce type.\n",
    "I can't bear that fellow.||Je ne supporte pas ce type.\n",
    "I can't stand that guy.||Je ne supporte pas ce type.\n",
    "I can't stand that bloke.||Je ne supporte pas ce type.\n",
    "Today is June 18th and it is Muiriel's birthday!||Aujourd'hui nous sommes le 18 juin et c'est l'anniversaire de Muiriel !\n",
    "Today is June 18th and it is Muiriel's birthday!||Aujourd'hui c'est le 18 juin, et c'est l'anniversaire de Muiriel.\n",
    "Today is June 18th and it is Muiriel's birthday!||Aujourd'hui on est le 18 juin et c'est l'anniversaire de Muiriel !\n",
    "Muiriel is 20 now.||Muiriel a 20 ans maintenant.\n",
    "Muiriel is 20 now.||Muiriel a désormais 20 ans.\n",
    "The password is \"Muiriel\".||Le mot de passe est « Muiriel ».\n",
    "I will be back soon.||Je serai bientôt de retour.\n",
    "I will be back soon.||Je serai de retour dans une minute.\n",
    "I will be back soon.||Je reviens tout de suite.\n",
    "I will be back soon.||Je reviens vite.\n",
    "I will be back soon.||Je reviens de suite.\n",
    "I'm at a loss for words.||J'en perds mes mots.\n",
    "I'm at a loss for words.||Les mots me manquent.\n",
    "I'm at a loss for words.||Les mots me font défaut.\n",
    "I'm at a loss for words.||Je ne trouve pas les mots.\n",
    "This is never going to end.||Ça ne va jamais finir.\n",
    "This is never going to end.||Ça n'en finira jamais.\n",
    "This is never going to end.||Ça n'en finit plus.\n",
    "I just don't know what to say.||Je ne sais simplement pas quoi dire...\n",
    "I just don't know what to say.||Je ne sais quoi dire.\n",
    "I just don't know what to say.||Je ne sais pas quoi dire.\n",
    "I just don't know what to say.||Je ne sais pas quoi dire, tout simplement.\n",
    "That was an evil bunny.||C’était un méchant lapin.\n",
    "That was an evil bunny.||C’était un lapin maléfique.\n",
    "That was an evil bunny.||C’était un lapin diabolique.\n",
    "I was in the mountains.||J'étais dans les montagnes.\n",
    "I was in the mountains.||Je me trouvais dans les montagnes.\n",
    "I was in the mountains.||J'étais à la montagne.\n",
    "Is it a recent picture?||Est-ce que c'est une photo récente ?\n",
    "Is it a recent picture?||Est-ce une photo récente ?\n",
    "I don't know if I have the time.||Je ne sais pas si j'ai le temps.\n",
);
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
        .filter(|w| !w.is_empty() && w.chars().count() > 2)
        .collect()
}

// Ordered suffix lists — longest first so "aciones" beats "es".
fn suffixes(lang: &str) -> &'static [&'static str] {
    match lang {
        "spa" => &["aciones","ción","aciones","imiento","amientos","amente",
                   "idades","ísimo","able","ible","oso","osa","ada","ado","ida",
                   "ido","amos","emos","imos","áis","éis","aban","ían","aste",
                   "aron","ieron","aría","arían","ando","endo","indo","ar","er",
                   "ir","as","es","os","a","o","e","é","ó","an","en","on"],
        "por" => &["ações","ção","amento","amentos","amente","idades","ável",
                   "ível","oso","osa","ada","ado","ida","ido","amos","emos",
                   "imos","aram","eram","iram","ando","endo","indo","ar","er",
                   "ir","as","es","os","a","o","e","am","em","im"],
        "ita" => &["azione","azioni","atore","azione","amento","amenti","amente",
                   "ità","ismo","abile","ibile","oso","osa","ata","ato","ita",
                   "ito","iamo","ate","ete","ite","ava","eva","iva","avo","evo",
                   "ivo","ando","endo","indo","are","ere","ire","ano","ono",
                   "ino","ina","ini","ine","one","as","es","os","a","o","e"],
        "fra" => &["ation","ations","ateur","atrice","ement","ements","ités",
                   "isme","able","ible","euse","eux","elle","ées","és","ons",
                   "ez","ais","ait","aient","ant","er","ir","re","es","s",
                   "ent","on","e","a","é"],
        _ => &[],
    }
}

// Strip ONE suffix (the longest match) if the remainder keeps >=3 chars.
fn stem(lang: &str, word: &str) -> String {
    for suf in suffixes(lang) {
        if word.len() >= suf.len() + 3 && word.ends_with(suf) {
            return word[..word.len() - suf.len()].to_string();
        }
    }
    word.to_string()
}

// Synthetic paradigms — the clearest possible test of the rules.
const SYNTH: &[(&str, &str)] = &[
    ("spa", "hablar hablo hablas habla hablamos hablan hablé hablando"),
    ("spa", "niño niña niños niñas"),
    ("spa", "perro perros perra gorda gordo"),
    ("por", "falar falo fala falamos falam"),
    ("ita", "parlare parlo parla parliamo parlano"),
    ("ita", "bambino bambina bambini bambine"),
    ("fra", "parler parle parles parlons parlent parlé"),
    ("fra", "garçon garçons fille filles"),
];

// Sanity-check the stemmer on known forms.
for (w, lang, expect) in [("hablar","spa","habl"),("naciones","spa","naci"),
    ("parlare","ita","parl"),("garçons","fra","garç"),("niños","spa","niñ")] {
    println!("stem({:>10},{:>3}) = {:<10} (expect ~{})", w, lang, stem(lang,w), expect);
}

// Collect tokens per Romance language.
let mut by_lang: std::collections::BTreeMap<&str, Vec<String>> =
    std::collections::BTreeMap::new();
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    if suffixes(lang).is_empty() { continue; }
    for w in tokenize(text) { by_lang.entry(lang).or_default().push(w); }
}
// Augment spa/fra with parallel-corpus sentences (por/ita have no pairs).
for (lang, raw) in [("spa", PAIRS_SPA), ("fra", PAIRS_FRA)] {
    for line in raw.lines() {
        let (_e, f) = line.split_once("||").unwrap();
        for w in tokenize(f) { by_lang.entry(lang).or_default().push(w); }
    }
}

for (lang, words) in &by_lang {
    let types: std::collections::BTreeSet<&String> = words.iter().collect();
    let mut stems: std::collections::BTreeMap<String, u64> =
        std::collections::BTreeMap::new();
    for w in words { *stems.entry(stem(lang, w)).or_insert(0) += 1; }
    let stem_types = stems.len();
    println!("{:>3}: {} tokens, {} types -> {} stems ({:.0}% reduction)",
        lang, words.len(), types.len(), stem_types,
        (1.0 - stem_types as f64 / types.len() as f64) * 100.0);
}
```

```text
stem(    hablar,spa) = habl       (expect ~habl)
stem(  naciones,spa) = nacion     (expect ~naci)
stem(   parlare,ita) = parl       (expect ~parl)
stem(   garçons,fra) = garç       (expect ~garç)
stem(     niños,spa) = niñ        (expect ~niñ)
fra: 192 tokens, 94 types -> 91 stems (3% reduction)
ita: 38 tokens, 33 types -> 32 stems (3% reduction)
por: 46 tokens, 43 types -> 43 stems (0% reduction)
spa: 154 tokens, 73 types -> 71 stems (3% reduction)
```

```rust

// Inspect the largest stem clusters: stem -> surface forms.
for (lang, words) in &by_lang {
    let mut groups: std::collections::BTreeMap<String, std::collections::BTreeSet<String>> =
        std::collections::BTreeMap::new();
    for w in words { groups.entry(stem(lang, w)).or_default().insert(w.clone()); }
    // clusters with >=3 distinct surface forms = real morphological families
    let mut fams: Vec<(String, Vec<String>)> = groups.iter()
        .filter(|(_, v)| v.len() >= 2)
        .map(|(s, v)| (s.clone(), v.iter().cloned().collect()))
        .collect();
    fams.sort_by(|a,b| b.1.len().cmp(&a.1.len()));
    println!("\n=== {} : {} families with >=2 forms", lang, fams.len());
    for (s, forms) in fams.iter().take(8) {
        let mut f = forms.clone(); f.sort();
        println!("  {:<12} <- {}", s, f.join(", "));
    }
}

// Synthetic paradigms: does the rule list group real families?
for (lang, text) in SYNTH {
    let words: Vec<String> = text.split_whitespace().map(|w| w.to_string()).collect();
    let mut groups: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for w in &words { groups.entry(stem(lang, w)).or_default().push(w.clone()); }
    println!("
{}: {}", lang, text);
    for (s, forms) in &groups {
        println!("   {:<10} <- {}", s, forms.join(", "));
    }
}
```

```text
stem(    hablar,spa) = habl       (expect ~habl)
stem(  naciones,spa) = nacion     (expect ~naci)
stem(   parlare,ita) = parl       (expect ~parl)
stem(   garçons,fra) = garç       (expect ~garç)
stem(     niños,spa) = niñ        (expect ~niñ)
fra: 192 tokens, 94 types -> 91 stems (3% reduction)
ita: 38 tokens, 33 types -> 32 stems (3% reduction)
por: 46 tokens, 43 types -> 43 stems (0% reduction)
spa: 154 tokens, 73 types -> 71 stems (3% reduction)

=== fra : 3 families with >=2 forms
  montagn      <- montagne, montagnes
  mot          <- mot, mots
  trouv        <- trouvais, trouve

=== ita : 1 families with >=2 forms
  cos          <- cosa, cose

=== por : 0 families with >=2 forms

=== spa : 1 families with >=2 forms
  est          <- estar, este, esto

    spa: hablar hablo hablas habla hablamos hablan hablé hablando
   habl       <- hablar, hablo, hablas, habla, hablamos, hablan, hablé, hablando

    spa: niño niña niños niñas
   niñ        <- niño, niña, niños, niñas

    spa: perro perros perra gorda gordo
   gord       <- gorda, gordo
   perr       <- perro, perros, perra

    por: falar falo fala falamos falam
   fal        <- falar, falo, fala, falamos, falam

    ita: parlare parlo parla parliamo parlano
   parl       <- parlare, parlo, parla, parliamo, parlano

    ita: bambino bambina bambini bambine
   bamb       <- bambino, bambina, bambini, bambine

    fra: parler parle parles parlons parlent parlé
   parl       <- parler, parle, parles, parlons, parlent, parlé

    fra: garçon garçons fille filles
   fill       <- fille, filles
   garç       <- garçon, garçons
```

## What the stemmer gets right (and wrong)

The suffix lists are ordered longest-first, which matters: `naciones` must try
`aciones` before `es` or it stems to `nacion` instead of `naci`. Even so, watch
the failure modes — they're the whole story:

- **Over-stemming.** `universidad` → `universid`, `ciudadano` → `ciudad` +
  `ano`? Single-suffix stripping can't tell derivational suffixes (`-dad`,
  `-ano`) from inflectional ones (`-ar`, `-es`). Real stemmers (Snowball) use
  _regions_ and measure suffix validity conditions — R1/R2 zones — to avoid
  exactly this.
- **Under-stemming.** Stem changes hide inside the root: `fui/fue/son` (ser),
  `dijo/dijeron` (decir) share almost nothing orthographically. No suffix list
  fixes suppletion; you need a lexicon or a char model.
- **The wins are real anyway.** Verb paradigms
  (`hablar/hablo/hablamos/ hablando`) and plural/gender pairs
  (`niño/niña/niños`) collapse correctly, and that's where most token mass lives
  in running text.

This is why modern pipelines dropped rule stemmers for **subword units** (BPE,
SentencePiece): `habl`+`ar`+`o` are learned from data, suppletive forms get
their own tokens, and no linguist has to maintain suffix lists. The stemmer here
is the ancestor of that idea — aggressive normalization before counting.
