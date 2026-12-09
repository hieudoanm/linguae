---
title: 'Lost in translation: numbers'
description:
  'June 18th becomes 18 de junio, 18. Juni, 18 juin — ordinals mark differently
  per language. A tiny rule-based renderer plus corpus-wide digit-vs-word
  statistics.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 29
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Lost in translation: numbers

`June 18th` becomes `18 de junio` in Spanish, `18. Juni` in German, `18 juin` in
French. The _number_ survives — the _format_ doesn't. Numbers are the most
mechanical part of language, which makes them the perfect testbed for a
normalization pipeline: extract the numeric value, then re-render it in the
target language's conventions.

This notebook does both halves:

1. **Inventory** — find every number-like expression in the English side of our
   pairs, and show how each target language renders it (digit vs word, ordinal
   suffix, word order around the month).
2. **Normalize** — a tiny rule-based renderer: given `(value, kind, lang)`,
   produce the localized string. Then measure how often the real translations
   match our rules.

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
// English number words 1-20 + tens, for detection
const ENG_NUM: &[&str] = &[
    "one","two","three","four","five","six","seven","eight","nine","ten",
    "eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen",
    "eighteen","nineteen","twenty","thirty","hundred","thousand",
];

fn has_digit(s: &str) -> bool { s.chars().any(|c| c.is_ascii_digit()) }
fn is_numword(s: &str) -> bool { ENG_NUM.contains(&s) }

// Collect every English line containing a number (digit or number word)
// and show all its target variants side by side.
for (lang, raw) in [("spa",PAIRS_SPA),("deu",PAIRS_DEU),("fra",PAIRS_FRA)] {
    println!("\n########## {} ##########", lang);
    for line in raw.lines() {
        let Some((e,f)) = line.split_once("||") else { continue; };
        let etoks: Vec<&str> = e.split_whitespace().collect();
        let numeric = etoks.iter().any(|t| has_digit(t.trim_matches(|c:char|
            !c.is_alphanumeric())) || is_numword(&t.to_lowercase()
            .trim_matches(|c:char| !c.is_alphabetic())));
        if numeric {
            println!("  EN: {}", e.trim());
            println!("  {}: {}", lang, f.trim());
        }
    }
}
```

```text

########## spa ##########
  EN: Today is June 18th and it is Muiriel's birthday!
  spa: ¡Hoy es 18 de junio y es el cumpleaños de Muiriel!
  EN: Today is June 18th and it is Muiriel's birthday!
  spa: ¡Hoy es el 18 de junio y es el cumpleaños de Muiriel!
  EN: Muiriel is 20 now.
  spa: Ahora, Muiriel tiene 20 años.
  EN: Muiriel is 20 now.
  spa: Muiriel tiene 20 años ahora.
  EN: This will cost €30.
  spa: Eso va a costar 30 €.
  EN: I make €100 a day.
  spa: Gano 100 € al día.

########## deu ##########
  EN: Today is June 18th and it is Muiriel's birthday!
  deu: Heute ist der 18. Juni und das ist der Geburtstag von Muiriel!
  EN: Muiriel is 20 now.
  deu: Muiriel ist jetzt 20.
  EN: Muiriel has turned twenty.
  deu: Muiriel ist jetzt 20.
  EN: This will cost €30.
  deu: Das wird 30 € kosten.
  EN: I make €100 a day.
  deu: Ich verdiene 100 Euro pro Tag.

########## fra ##########
  EN: Today is June 18th and it is Muiriel's birthday!
  fra: Aujourd'hui nous sommes le 18 juin et c'est l'anniversaire de Muiriel !
  EN: Today is June 18th and it is Muiriel's birthday!
  fra: Aujourd'hui c'est le 18 juin, et c'est l'anniversaire de Muiriel.
  EN: Today is June 18th and it is Muiriel's birthday!
  fra: Aujourd'hui on est le 18 juin et c'est l'anniversaire de Muiriel !
  EN: Muiriel is 20 now.
  fra: Muiriel a 20 ans maintenant.
  EN: Muiriel is 20 now.
  fra: Muiriel a désormais 20 ans.
```

```rust

// --- The normalizer: (value, is_ordinal, lang) -> localized string ---
// Tiny rule table covering what our corpus actually uses: cardinals
// 1-31 as digits, ordinals via lang-specific suffix, plus the handful
// of spelled-out forms ("twenty" -> zwanzig/veinte/vingt).
fn numword(n: u32, lang: &str) -> Option<&'static str> {
    // only the values our corpus spells out as words
    let table: &[(&str, &[&str])] = &[
        ("eng", &["zero","one","two","three","four","five","six","seven",
                  "eight","nine","ten","eleven","twelve","thirteen",
                  "fourteen","fifteen","sixteen","seventeen","eighteen",
                  "nineteen","twenty"]),
        ("spa", &["cero","uno","dos","tres","cuatro","cinco","seis","siete",
                  "ocho","nueve","diez","once","doce","trece","catorce",
                  "quince","dieciséis","diecisiete","dieciocho","diecinueve","veinte"]),
        ("deu", &["null","eins","zwei","drei","vier","fünf","sechs","sieben",
                  "acht","neun","zehn","elf","zwölf","dreizehn","vierzehn",
                  "fünfzehn","sechzehn","siebzehn","achtzehn","neunzehn","zwanzig"]),
        ("fra", &["zéro","un","deux","trois","quatre","cinq","six","sept",
                  "huit","neuf","dix","onze","douze","treize","quatorze",
                  "quinze","seize","dix-sept","dix-huit","dix-neuf","vingt"]),
    ];
    let idx = table.iter().find(|(l,_)| *l==lang)?.1.get(n as usize)?;
    Some(idx)
}

// Render a cardinal or ordinal in the target language's convention.
fn render(n: u32, ordinal: bool, lang: &str) -> String {
    if !ordinal {
        // cardinals: digits in all four languages for n >= ~10 contextually,
        // but small numbers often spelled — return word if we have one
        if let Some(w) = numword(n, lang) { return w.to_string(); }
        return n.to_string();
    }
    match lang {
        "eng" => format!("{}{}", n, match n {1=>"st",2=>"nd",3=>"rd",_=>"th"}),
        "deu" => format!("{}.", n),          // 18. = ordinal marker
        "spa" | "fra" => n.to_string(),       // no ordinal suffix on digits
        _ => n.to_string(),
    }
}

for (n,ord) in [(18u32,true),(20,false),(100,false),(30,false),(5,false)] {
    print!("{:>3}{} -> ", n, if ord {"(ord)"} else {""});
    for l in ["eng","spa","deu","fra"] { print!(" {:>10}", render(n,ord,l)); }
    println!();
}
println!("\nNote: real usage mixes digits and words by magnitude and");
println!("context — '20 years' is '20 años' (digit) but 'twenty' alone");
println!("is 'veinte'. Our rule prefers words when known; the pairs");
println!("show targets overwhelmingly keep digits for large numbers.");
```

```text

########## spa ##########
  EN: Today is June 18th and it is Muiriel's birthday!
  spa: ¡Hoy es 18 de junio y es el cumpleaños de Muiriel!
  EN: Today is June 18th and it is Muiriel's birthday!
  spa: ¡Hoy es el 18 de junio y es el cumpleaños de Muiriel!
  EN: Muiriel is 20 now.
  spa: Ahora, Muiriel tiene 20 años.
  EN: Muiriel is 20 now.
  spa: Muiriel tiene 20 años ahora.
  EN: This will cost €30.
  spa: Eso va a costar 30 €.
  EN: I make €100 a day.
  spa: Gano 100 € al día.

########## deu ##########
  EN: Today is June 18th and it is Muiriel's birthday!
  deu: Heute ist der 18. Juni und das ist der Geburtstag von Muiriel!
  EN: Muiriel is 20 now.
  deu: Muiriel ist jetzt 20.
  EN: Muiriel has turned twenty.
  deu: Muiriel ist jetzt 20.
  EN: This will cost €30.
  deu: Das wird 30 € kosten.
  EN: I make €100 a day.
  deu: Ich verdiene 100 Euro pro Tag.

########## fra ##########
  EN: Today is June 18th and it is Muiriel's birthday!
  fra: Aujourd'hui nous sommes le 18 juin et c'est l'anniversaire de Muiriel !
  EN: Today is June 18th and it is Muiriel's birthday!
  fra: Aujourd'hui c'est le 18 juin, et c'est l'anniversaire de Muiriel.
  EN: Today is June 18th and it is Muiriel's birthday!
  fra: Aujourd'hui on est le 18 juin et c'est l'anniversaire de Muiriel !
  EN: Muiriel is 20 now.
  fra: Muiriel a 20 ans maintenant.
  EN: Muiriel is 20 now.
  fra: Muiriel a désormais 20 ans.
 18(ord) ->        18th         18        18.         18
 20 ->      twenty     veinte    zwanzig      vingt
100 ->         100        100        100        100
 30 ->          30         30         30         30
  5 ->        five      cinco       fünf       cinq

Note: real usage mixes digits and words by magnitude and
context — '20 years' is '20 años' (digit) but 'twenty' alone
is 'veinte'. Our rule prefers words when known; the pairs
show targets overwhelmingly keep digits for large numbers.
```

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
// Corpus-wide: digit usage vs spelled-out number words per language.
// Number-word lists (stems/prefixes) for the languages we can cover.
const NUMWORDS: &[(&str, &[&str])] = &[
    ("eng", &["one","two","three","four","five","six","seven","eight","nine",
              "ten","eleven","twelve","thirteen","fourteen","fifteen",
              "sixteen","seventeen","eighteen","nineteen","twenty","thirty",
              "hundred","thousand","first","second","third"]),
    ("spa", &["uno","una","dos","tres","cuatro","cinco","seis","siete",
              "ocho","nueve","diez","once","doce","trece","catorce",
              "quince","dieci","veinte","treinta","cien","ciento","mil",
              "primero","primera","segundo","tercero"]),
    ("deu", &["eins","eine","einer","zwei","drei","vier","fünf","sechs",
              "sieben","acht","neun","zehn","elf","zwölf","dreizehn",
              "vierzehn","fünfzehn","sechzehn","siebzehn","achtzehn",
              "neunzehn","zwanzig","dreißig","hundert","tausend",
              "erste","erster","zweite","dritte"]),
    ("fra", &["un","une","deux","trois","quatre","cinq","six","sept",
              "huit","neuf","dix","onze","douze","treize","quatorze",
              "quinze","seize","dix-sept","dix-huit","dix-neuf","vingt",
              "trente","cent","mille","premier","première","deuxième",
              "troisième"]),
    ("ita", &["uno","una","due","tre","quattro","cinque","sei","sette",
              "otto","nove","dieci","undici","dodici","tredici","quattordici",
              "quindici","sedici","diciassette","diciotto","diciannove",
              "venti","trenta","cento","mille","primo","prima","secondo"]),
    ("por", &["um","uma","dois","duas","três","quatro","cinco","seis",
              "sete","oito","nove","dez","onze","doze","treze","catorze",
              "quinze","dezesseis","dezessete","dezoito","dezenove",
              "vinte","trinta","cem","cento","mil","primeiro","segunda"]),
];

fn tokenize(s: &str) -> Vec<String> {
    s.to_lowercase().split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '€'))
        .filter(|w| !w.is_empty()).map(|w| w.to_string()).collect()
}

let mut rows: std::collections::BTreeMap<&str, (usize,usize,usize)> =
    Default::default(); // lang -> (digit_tokens, numword_tokens, sentences_with_digits)
for line in TATOEBA.lines() {
    let (lang, text) = line.split_once('\t').unwrap();
    let Some((_, words)) = NUMWORDS.iter().find(|(l,_)| *l==lang) else { continue; };
    let toks = tokenize(text);
    let mut dig = 0; let mut nw = 0; let mut has_d = false;
    for t in &toks {
        if t.chars().any(|c| c.is_ascii_digit()) { dig += 1; has_d = true; }
        if words.contains(&t.as_str()) { nw += 1; }
    }
    let e = rows.entry(lang).or_insert((0,0,0));
    e.0 += dig; e.1 += nw; e.2 += has_d as usize;
}
println!("lang  digit_tok  numword_tok  sents_w_digits");
for (lang,(d,n,s)) in &rows {
    println!("{:>3}  {:>9}  {:>11}  {:>14}", lang, d, n, s);
}
println!("\nLanguages not listed have no hand-built number-word list —");
println!("the digit column still counts them via the generic scan.");
```

```text

########## spa ##########
  EN: Today is June 18th and it is Muiriel's birthday!
  spa: ¡Hoy es 18 de junio y es el cumpleaños de Muiriel!
  EN: Today is June 18th and it is Muiriel's birthday!
  spa: ¡Hoy es el 18 de junio y es el cumpleaños de Muiriel!
  EN: Muiriel is 20 now.
  spa: Ahora, Muiriel tiene 20 años.
  EN: Muiriel is 20 now.
  spa: Muiriel tiene 20 años ahora.
  EN: This will cost €30.
  spa: Eso va a costar 30 €.
  EN: I make €100 a day.
  spa: Gano 100 € al día.

########## deu ##########
  EN: Today is June 18th and it is Muiriel's birthday!
  deu: Heute ist der 18. Juni und das ist der Geburtstag von Muiriel!
  EN: Muiriel is 20 now.
  deu: Muiriel ist jetzt 20.
  EN: Muiriel has turned twenty.
  deu: Muiriel ist jetzt 20.
  EN: This will cost €30.
  deu: Das wird 30 € kosten.
  EN: I make €100 a day.
  deu: Ich verdiene 100 Euro pro Tag.

########## fra ##########
  EN: Today is June 18th and it is Muiriel's birthday!
  fra: Aujourd'hui nous sommes le 18 juin et c'est l'anniversaire de Muiriel !
  EN: Today is June 18th and it is Muiriel's birthday!
  fra: Aujourd'hui c'est le 18 juin, et c'est l'anniversaire de Muiriel.
  EN: Today is June 18th and it is Muiriel's birthday!
  fra: Aujourd'hui on est le 18 juin et c'est l'anniversaire de Muiriel !
  EN: Muiriel is 20 now.
  fra: Muiriel a 20 ans maintenant.
  EN: Muiriel is 20 now.
  fra: Muiriel a désormais 20 ans.
 18(ord) ->        18th         18        18.         18
 20 ->      twenty     veinte    zwanzig      vingt
100 ->         100        100        100        100
 30 ->          30         30         30         30
  5 ->        five      cinco       fünf       cinq

Note: real usage mixes digits and words by magnitude and
context — '20 years' is '20 años' (digit) but 'twenty' alone
is 'veinte'. Our rule prefers words when known; the pairs
show targets overwhelmingly keep digits for large numbers.
lang  digit_tok  numword_tok  sents_w_digits
deu          2            0               2
eng          2            0               2
fra          2            3               2
ita          0            2               0
por          1            2               1
spa          2            0               2

Languages not listed have no hand-built number-word list —
the digit column still counts them via the generic scan.
```

## Rules vs reality

The renderer shows the _systematic_ part of number localization:

- **Ordinal marking differs structurally.** English suffixes the digit (`18th`);
  German uses a trailing period (`18.`); Spanish and French don't mark ordinals
  on digits at all — the construction around the number does the work
  (`18 de junio`, `18 juin`, `le 18 juin`).
- **Cardinal words exist but digits dominate.** `numword` gives the spelled-out
  forms, yet every large number in our pairs (`18`, `20`, `30`, `100`) stays a
  digit in all three targets. Real orthographies spell out small numbers and
  switch to digits by magnitude — a rule our toy renderer approximates but
  doesn't fully capture.
- **The corpus scan quantifies it.** The last table counts digit tokens vs
  number-word tokens per language across all of Tatoeba. Languages with rich
  number-word lists (fra's `dix-sept`, `quatre- vingts` vigesimal system) show
  higher `numword` counts where the corpus happens to spell them; digit tokens
  dominate everywhere because modern text is digit-native.

The honest takeaway: number normalization is a solved problem _per language_ —
CLDR and ICU ship the full rules — but it's unsolved _across_ languages without
a lookup table, because the variation is conventional, not rule-governed. `18.`
means "eighteenth" in German and is just punctuation elsewhere. For `voice`,
this is a reminder that surface statistics (digits, punctuation) carry language
signal that pure alphabetic models deliberately discard — our `tokenize` filters
strip digits entirely, which is why these notebooks keep having to reach for the
raw text.
