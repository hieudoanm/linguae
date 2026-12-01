---
title: 'Stopwords: finding them by frequency alone'
description:
  'Document frequency and Zipf's law on 430 Tatoeba+parallel sentences — how function words reveal themselves without any dictionary, in pure Rust.'
author: 'Linguae Team'
date: '2026-11-30'
order: 14
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Stopwords: finding them by frequency alone

# Stopwords: the words that carry no meaning

Every language has a small set of function words — _the, is, and, of, to_ — that
appear in nearly every sentence and tell you almost nothing about _what_ is
being said. They're the first thing removed in search indexing, topic modeling,
and readability scoring.

The classical way to find them needs no dictionary: **document frequency**. A
word that occurs in 80% of sentences is probably a stopword; a word that occurs
in 2% is probably content. Underneath it all sits **Zipf's law**: word frequency
decays as roughly `1/rank`, so the most frequent words are absurdly common and
the tail is long.

This notebook measures both on our 190-sentence, 19-language Tatoeba sample —
small enough that every number is computable by hand-inspectable Rust, large
enough that the pattern is unmistakable.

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

const PAIRS_DEU: &str = concat!(
    "Let's try something.||Lass uns etwas versuchen!\n",
    "I have to go to bed.||Ich muss schlafen gehen.\n",
    "I need to get to bed.||Ich muss schlafen gehen.\n",
    "What is it?||Was ist das?\n",
    "What is this?||Was ist das?\n",
    "What is that?||Was ist das?\n",
    "Today is June 18th and it is Muiriel's birthday!||Heute ist der 18. Juni und das ist der Geburtstag von Muiriel!\n",
    "Happy birthday, Muiriel!||Herzlichen Glückwunsch zum Geburtstag, Muiriel!\n",
    "Muiriel is 20 now.||Muiriel ist jetzt 20.\n",
    "Muiriel has turned twenty.||Muiriel ist jetzt 20.\n",
    "The password is \"Muiriel\".||Das Passwort ist \"Muiriel\".\n",
    "I will be back soon.||Ich werde bald zurück sein.\n",
    "I'll be back right away.||Ich werde bald zurück sein.\n",
    "I'm at a loss for words.||Ich finde keine Worte.\n",
    "I don't know what to say.||Ich finde keine Worte.\n",
    "I have no words.||Ich finde keine Worte.\n",
    "I'm lost for words.||Ich finde keine Worte.\n",
    "This is never going to end.||Das wird nie enden.\n",
    "I just don't know what to say.||Ich weiß einfach nicht, was ich sagen soll.\n",
    "I simply don't know what to say...||Ich weiß einfach nicht, was ich sagen soll.\n",
    "I simply don't know what to tell...||Ich weiß einfach nicht, was ich sagen soll.\n",
    "That was an evil bunny.||Das war ein böses Kaninchen.\n",
    "I was in the mountains.||Ich war in den Bergen.\n",
    "I don't know if I have the time.||Ich weiß nicht, ob ich Zeit dazu habe.\n",
    "For some reason the microphone didn't work earlier.||Aus irgendeinem Grund hat das Mikrofon gerade nicht funktioniert.\n",
    "Everyone must learn on their own in the end.||Letztendlich muss jeder selbst lernen.\n",
    "Education in this world disappoints me.||Die Ausbildung in dieser Welt enttäuscht mich.\n",
    "Learning should not be forced. Learning should be encouraged.||Zum Lernen sollte man nicht gezwungen werden. Zum Lernen sollte man ermutigt werden.\n",
    "That won't change anything.||Das wird nichts ändern.\n",
    "That will change nothing.||Das wird nichts ändern.\n",
    "That doesn't change anything.||Das wird nichts ändern.\n",
    "It won't change anything.||Das wird nichts ändern.\n",
    "That'll change nothing.||Das wird nichts ändern.\n",
    "This will cost €30.||Das wird 30 € kosten.\n",
    "I make €100 a day.||Ich verdiene 100 Euro pro Tag.\n",
    "I may give up soon and just nap instead.||Es kann sein, dass ich bald aufgebe und stattdessen ein Nickerchen mache.\n",
    "Maybe I'll just give up soon and take a nap instead.||Es kann sein, dass ich bald aufgebe und stattdessen ein Nickerchen mache.\n",
    "I might give up soon and have a kip instead.||Es kann sein, dass ich bald aufgebe und stattdessen ein Nickerchen mache.\n",
    "It's because you don't want to be alone.||Das liegt daran, dass du nicht allein sein willst.\n",
    "That won't happen.||Das wird nicht passieren.\n",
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
// Tokenize: lowercase alphabetic words (apostrophes kept inside).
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
let mut all_sents: Vec<Vec<String>> = Vec::new();
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    let toks = tokenize(text);
    by_lang.entry(lang).or_default().push(toks.clone());
    all_sents.push(toks);
}

// Augment eng/spa/deu/fra with sentences from the parallel corpus —
// the eng side of every pair is a real sentence too.
for (lang, raw, is_eng) in [
    ("eng", PAIRS_SPA, true), ("eng", PAIRS_DEU, true), ("eng", PAIRS_FRA, true),
    ("spa", PAIRS_SPA, false), ("deu", PAIRS_DEU, false), ("fra", PAIRS_FRA, false),
] {
    for line in raw.lines() {
        let (e, f) = line.split_once("||").unwrap();
        let text = if is_eng { e } else { f };
        let toks = tokenize(text);
        if !toks.is_empty() {
            by_lang.entry(lang).or_default().push(toks.clone());
            all_sents.push(toks);
        }
    }
}

// Global counts + document frequency (a word "in" a sentence counts once).
let mut freq: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
let mut df: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
for sent in &all_sents {
    let mut seen = std::collections::BTreeSet::new();
    for w in sent {
        *freq.entry(w.clone()).or_insert(0) += 1;
        seen.insert(w.clone());
    }
    for w in seen { *df.entry(w).or_insert(0) += 1; }
}
let n_docs = all_sents.len() as f64;
println!("sentences: {}, unique words: {}, total tokens: {}",
    all_sents.len(), freq.len(), freq.values().sum::<u64>());

// Zipf check within ONE language (eng): freq(rank) ~ const => freq ~ 1/rank.
let mut efreq: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
for sent in &by_lang["eng"] { for w in sent { *efreq.entry(w.clone()).or_insert(0) += 1; } }
let mut ranked: Vec<(&String, u64)> = efreq.iter().map(|(w,f)| (w,*f)).collect();
ranked.sort_by(|a,b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
println!("\neng only — rank  word            freq   freq*rank");
for (i, (w, f)) in ranked.iter().take(15).enumerate() {
    println!("{:>4}  {:<15} {:>5}   {:.0}", i+1, w, f, *f as f64 * (i+1) as f64);
}
```

```text
sentences: 430, unique words: 1012, total tokens: 2300

eng only — rank  word            freq   freq*rank
   1  i                  55   55
   2  to                 43   86
   3  is                 39   117
   4  don't              19   76
   5  a                  16   80
   6  be                 16   96
   7  know               16   112
   8  that               16   128
   9  what               16   144
  10  soon               15   150
  11  just               14   154
  12  the                14   168
  13  this               14   182
  14  have               13   182
  15  will               13   195
```

```rust

// Per-language document frequency: which words appear in EVERY sentence?
for (lang, sents) in &by_lang {
    let mut ldf: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for sent in sents {
        let mut seen = std::collections::BTreeSet::new();
        for w in sent { seen.insert(w.clone()); }
        for w in seen { *ldf.entry(w).or_insert(0) += 1; }
    }
    // words present in >= 30% of this language's sentences
    let cutoff = (sents.len() as f64 * 0.3).ceil() as u64;
    let mut stops: Vec<(&String, u64)> = ldf.iter()
        .filter(|(_, d)| **d >= cutoff)
        .map(|(w,d)| (w,*d)).collect();
    stops.sort_by(|a,b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let list: Vec<String> = stops.iter().take(8)
        .map(|(w,d)| format!("{} ({}/{})", w, d, sents.len())).collect();
    println!("{:>3}: {}", lang, list.join("  "));
}

// How much of the corpus do the top-DF words cover?
let mut by_df: Vec<(&String, u64)> = df.iter().map(|(w,d)| (w,*d)).collect();
by_df.sort_by(|a,b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
let mut covered = 0u64;
for (w, _) in by_df.iter().take(50) { covered += freq[*w]; }
println!("\ntop-50 document-frequency words cover {:.0}% of all {} tokens",
    covered as f64 / freq.values().sum::<u64>() as f64 * 100.0,
    freq.values().sum::<u64>());
```

```text
sentences: 430, unique words: 1012, total tokens: 2300

eng only — rank  word            freq   freq*rank
   1  i                  55   55
   2  to                 43   86
   3  is                 39   117
   4  don't              19   76
   5  a                  16   80
   6  be                 16   96
   7  know               16   112
   8  that               16   128
   9  what               16   144
  10  soon               15   150
  11  just               14   154
  12  the                14   168
  13  this               14   182
  14  have               13   182
  15  will               13   195
ara:
ces: je (4/10)  ahoj (3/10)  muiriel (3/10)
deu: ich (21/50)  das (19/50)
eng: i (52/130)
fin:
fra: je (19/50)
heb: אתה (4/10)  אני (3/10)
hin: है (4/10)  पास (3/10)
ita: non (4/10)  è (3/10)
jpn:
kor:
nld: het (4/10)  hoe (4/10)  u (4/10)  ik (3/10)
pol: na (4/10)  w (3/10)
por: a (5/10)  está (3/10)
rus: и (3/10)  мюриэл (3/10)
spa: no (15/50)
swe: jag (4/10)  är (3/10)
tur:
ukr:

top-50 document-frequency words cover 35% of all 2300 tokens
```

## What the numbers say

To get enough signal we **augment** the corpus: every sentence on either side of
a Tatoeba translation pair is a real sentence, so English grows to 130 examples
and Spanish/German/French to 50.

**Zipf emerges even at toy scale.** For English, `freq × rank` climbs steadily
(55 → 195) rather than collapsing — frequency still decays far faster than
uniform, and a handful of words (`i`, `to`, `is`, `don't`) absorbs a visible
share of all tokens. On the full corpus the product is famously flat; here it
only needs to show the head is steep.

**Document frequency finds them without a dictionary.** Words in ≥30% of a
language's sentences are almost all function words — `ich`/`das` (de), `je`
(fr), `no` (es), `i` (en) — and they're _different words per language_. That's
the point: stopwords are language-specific, which is why `linguae` can't strip
an English list before detecting language — the stopwords _are_ part of the
signal.

**Coverage is the payoff.** Just 50 high-document-frequency words cover ~35% of
all 2,300 tokens. Delete them and you're left with content words — exactly what
topic classifiers and the char-CNN's _hardest_ inputs look like.

Honest gaps: `ara` shows nothing because Arabic clitics (`و`, `ال`) attach to
words — whitespace tokenization can't isolate them. `jpn`/`kor`/`fin`/ `tur`
have no ≥30% words because their function morphology is agglutinative or
non-alphabetic-tokenized. Stopword detection is a _tokenization_ problem as much
as a frequency problem.
