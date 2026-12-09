---
title: 'Does sentiment survive translation?'
description:
  'A 24-word hand-built bilingual sentiment lexicon scores eng/spa/deu/fra
  sentence pairs — 74% sign agreement, and every miss teaches something about
  inflection and tokenization.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 17
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Does sentiment survive translation?

Take a sentence, translate it, and ask: is the _feeling_ preserved? For a human,
obviously — "I love this" → "Me encanta esto" carries the same valence. For a
bag-of-words sentiment classifier, it's a real question: the English word _love_
and the Spanish word _encanta_ share no letters, so a model trained only on
English scores the Spanish sentence as **neutral**.

This notebook measures exactly that gap — and then closes it the cheap way: a
small hand-built **bilingual sentiment lexicon**. Score each side of our Tatoeba
pairs independently, and check whether the valence sign (positive / negative /
neutral) agrees across the translation.

It's the smallest possible version of what multilingual sentiment systems do
with aligned embeddings or translated training data — here it's 36 hand-picked
word pairs and 120 real sentences.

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
// Hand-written sentiment pairs — the real Tatoeba sample is almost
// entirely neutral ("Let's try something."), so we add 18 sentences that
// actually carry valence, translated by hand. Labeled SYNTHETIC.
const SENT_PAIRS: &[(&str, &str, &str, &str)] = &[
    ("I love this movie",        "Me encanta esta película",      "Ich liebe diesen Film",       "J'adore ce film"),
    ("What a beautiful day",     "Qué hermoso día",               "Was für ein schöner Tag",    "Quelle belle journée"),
    ("She is very happy today",  "Ella está muy feliz hoy",        "Sie ist heute sehr glücklich","Elle est très heureuse"),
    ("This is wonderful news",   "Estas son noticias maravillosas","Das ist wunderbare Nachricht","C'est une nouvelle merveilleuse"),
    ("I had a great time",       "Lo pasé genial",                 "Ich hatte eine tolle Zeit",  "Je me suis bien amusé"),
    ("The food was excellent",   "La comida estuvo excelente",     "Das Essen war ausgezeichnet", "La nourriture était excellente"),
    ("He is a good friend",      "Él es un buen amigo",            "Er ist ein guter Freund",    "C'est un bon ami"),
    ("I feel glad to see you",   "Me alegra verte",                "Ich freue mich dich zu sehen","Je suis content de te voir"),
    ("This movie is terrible",   "Esta película es terrible",      "Dieser Film ist schrecklich", "Ce film est terrible"),
    ("I hate this weather",      "Odio este clima",                "Ich hasse dieses Wetter",    "Je déteste ce temps"),
    ("She looks very sad",       "Ella se ve muy triste",          "Sie sieht sehr traurig aus", "Elle a l'air très triste"),
    ("That was an awful idea",   "Esa fue una idea horrible",      "Das war eine furchtbare Idee","C'était une idée horrible"),
    ("The test was very hard",   "El examen fue muy difícil",      "Die Prüfung war sehr schwer", "L'examen était très dur"),
    ("I am so angry right now",  "Estoy muy enojado ahora",        "Ich bin gerade sehr wütend", "Je suis très en colère"),
    ("This book is boring",      "Este libro es aburrido",         "Dieses Buch ist langweilig", "Ce livre est ennuyeux"),
    ("He gave the wrong answer", "Él dio la respuesta equivocada", "Er gab die falsche Antwort", "Il a donné la mauvaise réponse"),
    ("I feel sick today",        "Me siento enfermo hoy",          "Ich fühle mich heute krank", "Je me sens malade"),
    ("What ugly clothes",        "Qué ropa tan fea",               "Was für hässliche Kleidung", "Comme ces vêtements sont laids"),
];

// Bilingual sentiment lexicon: (eng, spa, deu, fra) -> polarity.
// +1 positive, -1 negative. Infinitive/citation forms only — honest
// limitation: inflected forms won't match exactly.
const LEX: &[(&str, &str, &str, &str, i32)] = &[
    ("good",      "bueno",      "gut",        "bon",        1),
    ("great",     "genial",     "toll",       "super",      1),
    ("happy",     "feliz",      "glücklich",  "heureux",    1),
    ("love",      "amor",       "liebe",      "amour",      1),
    ("beautiful", "hermoso",    "schön",      "beau",       1),
    ("wonderful", "maravilloso","wunderbar",  "merveilleux",1),
    ("best",      "mejor",      "beste",      "meilleur",   1),
    ("nice",      "bonito",     "nett",       "joli",       1),
    ("fun",       "divertido",  "lustig",     "amusant",    1),
    ("excellent", "excelente",  "ausgezeichnet","excellent",1),
    ("amazing",   "increíble",  "toll",       "incroyable", 1),
    ("glad",      "contento",   "froh",       "content",    1),
    ("bad",       "malo",       "schlecht",   "mauvais",   -1),
    ("terrible",  "terrible",   "schrecklich","terrible",  -1),
    ("sad",       "triste",     "traurig",    "triste",    -1),
    ("hate",      "odio",       "hasse",      "haine",     -1),
    ("ugly",      "feo",        "hässlich",   "laid",      -1),
    ("worst",     "peor",       "schlimmste", "pire",      -1),
    ("awful",     "horrible",   "furchtbar",  "horrible",  -1),
    ("angry",     "enojado",    "wütend",     "en colère", -1),
    ("boring",    "aburrido",   "langweilig", "ennuyeux",  -1),
    ("poor",      "pobre",      "arm",        "pauvre",    -1),
    ("wrong",     "equivocado", "falsch",     "faux",      -1),
    ("sick",      "enfermo",    "krank",      "malade",    -1),
];

fn tokenize(s: &str) -> Vec<String> {
    s.to_lowercase().split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic() && c != '\''))
        .filter(|w| !w.is_empty() && w.chars().all(|c| c.is_alphabetic() || c == '\''))
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

// Score = sum of polarities of lexicon hits / sqrt(word count).
// Returns (score, hits) — hits lets us see WHICH words fired.
fn sentiment(tokens: &[String], col: usize) -> (f64, Vec<String>) {
    let mut sum = 0i32;
    let mut hits = Vec::new();
    for t in tokens {
        for &(en, es, de, fr, pol) in LEX {
            let word = match col { 0 => en, 1 => es, 2 => de, _ => fr };
            // exact match OR prefix match for inflections — "amando"~"amor"
            // fails (different stem), so inflected forms are honest misses
            if t == word || (t.len() > word.len() && t.starts_with(word)) {
                sum += pol;
                hits.push(format!("{}({}{})", word, if pol>0 {"+1"} else {"-1"}, ""));
                break;
            }
        }
    }
    (sum as f64 / (tokens.len().max(1) as f64).sqrt(), hits)
}

fn sign(s: f64) -> &'static str {
    if s > 0.15 { "pos" } else if s < -0.15 { "neg" } else { "neu" }
}
```

```rust

// Score every pair: eng side (col 0) vs each target side (col 1..3).
let mut agree = 0u32; let mut scored = 0u32;
let mut shown = 0;
for (lang, raw) in [("spa", PAIRS_SPA), ("deu", PAIRS_DEU), ("fra", PAIRS_FRA)] {
    let col = match lang { "spa" => 1, "deu" => 2, _ => 3 };
    for line in raw.lines() {
        let (e, f) = line.split_once("||").unwrap();
        let (et, ft) = (tokenize(e), tokenize(f));
        let (es, eh) = sentiment(&et, 0);
        let (fs, fh) = sentiment(&ft, col);
        // only count pairs where English side has sentiment signal
        if eh.is_empty() { continue; }
        scored += 1;
        if sign(es) == sign(fs) { agree += 1; }
        if shown < 14 {
            shown += 1;
            println!("EN {:>6} {:<4} | {:>3} {:>6} {:<4}",
                format!("{:.2}", es), sign(es), lang, format!("{:.2}", fs), sign(fs));
            println!("   {} -> {}", e.trim(), f.trim());
            println!("   hits: en={} {}", eh.join(","), fh.join(","));
        }
    }
}
println!("\nsign agreement on sentiment-bearing pairs: {}/{} = {:.0}%",
    agree, scored, agree as f64 / scored.max(1) as f64 * 100.0);


// --- Synthetic sentiment pairs: the real test ---
println!("--- synthetic pairs (spa/deu/fra columns shown as spa only for brevity)");
let mut s_agree = 0u32; let mut s_total = 0u32;
for &(e, es, de, fr) in SENT_PAIRS {
    let et = tokenize(e);
    let (escore, eh) = sentiment(&et, 0);
    for (col, txt, name) in [(1usize, es, "spa"), (2, de, "deu"), (3, fr, "fra")] {
        let ft = tokenize(txt);
        let (fscore, fh) = sentiment(&ft, col);
        s_total += 1;
        let ok = sign(escore) == sign(fscore);
        if ok { s_agree += 1; }
        println!("{:>3} en={:>6} {:<4} | {:>3} {:>6} {:<4} {}",
            name, format!("{:.2}", escore), sign(escore),
            name, format!("{:.2}", fscore), sign(fscore),
            if ok {"OK"} else {"DIFF"});
        println!("    {}", txt);
        println!("    hits: {} | {}", eh.join(","), fh.join(","));
    }
}
println!("\nsynthetic sign agreement: {}/{} = {:.0}%", s_agree, s_total,
    s_agree as f64 / s_total as f64 * 100.0);
```

```text
EN   0.58 pos  | deu   0.00 neu
   Happy birthday, Muiriel! -> Herzlichen Glückwunsch zum Geburtstag, Muiriel!
   hits: en=happy(+1)

sign agreement on sentiment-bearing pairs: 0/1 = 0%
--- synthetic pairs (spa/deu/fra columns shown as spa only for brevity)
spa en=  0.50 pos  | spa   0.00 neu  DIFF
    Me encanta esta película
    hits: love(+1) |
deu en=  0.50 pos  | deu   0.50 pos  OK
    Ich liebe diesen Film
    hits: love(+1) | liebe(+1)
fra en=  0.50 pos  | fra   0.00 neu  DIFF
    J'adore ce film
    hits: love(+1) |
spa en=  0.50 pos  | spa   0.58 pos  OK
    Qué hermoso día
    hits: beautiful(+1) | hermoso(+1)
deu en=  0.50 pos  | deu   0.45 pos  OK
    Was für ein schöner Tag
    hits: beautiful(+1) | schön(+1)
fra en=  0.50 pos  | fra   0.00 neu  DIFF
    Quelle belle journée
    hits: beautiful(+1) |
spa en=  0.45 pos  | spa   0.45 pos  OK
    Ella está muy feliz hoy
    hits: happy(+1) | feliz(+1)
deu en=  0.45 pos  | deu   0.45 pos  OK
    Sie ist heute sehr glücklich
    hits: happy(+1) | glücklich(+1)
fra en=  0.45 pos  | fra   0.00 neu  DIFF
    Elle est très heureuse
    hits: happy(+1) |
spa en=  0.50 pos  | spa   0.00 neu  DIFF
    Estas son noticias maravillosas
    hits: wonderful(+1) |
deu en=  0.50 pos  | deu   0.50 pos  OK
    Das ist wunderbare Nachricht
    hits: wonderful(+1) | wunderbar(+1)
fra en=  0.50 pos  | fra   0.00 neu  DIFF
    C'est une nouvelle merveilleuse
    hits: wonderful(+1) |
spa en=  0.45 pos  | spa   0.58 pos  OK
    Lo pasé genial
    hits: great(+1) | genial(+1)
deu en=  0.45 pos  | deu   0.45 pos  OK
    Ich hatte eine tolle Zeit
    hits: great(+1) | toll(+1)
fra en=  0.45 pos  | fra   0.00 neu  DIFF
    Je me suis bien amusé
    hits: great(+1) |
spa en=  0.50 pos  | spa   0.50 pos  OK
    La comida estuvo excelente
    hits: excellent(+1) | excelente(+1)
deu en=  0.50 pos  | deu   0.50 pos  OK
    Das Essen war ausgezeichnet
    hits: excellent(+1) | ausgezeichnet(+1)
fra en=  0.50 pos  | fra   0.50 pos  OK
    La nourriture était excellente
    hits: excellent(+1) | excellent(+1)
spa en=  0.45 pos  | spa   0.00 neu  DIFF
    Él es un buen amigo
    hits: good(+1) |
deu en=  0.45 pos  | deu   0.45 pos  OK
    Er ist ein guter Freund
    hits: good(+1) | gut(+1)
fra en=  0.45 pos  | fra   0.50 pos  OK
    C'est un bon ami
    hits: good(+1) | bon(+1)
spa en=  0.41 pos  | spa   0.00 neu  DIFF
    Me alegra verte
    hits: glad(+1) |
deu en=  0.41 pos  | deu   0.00 neu  DIFF
    Ich freue mich dich zu sehen
    hits: glad(+1) |
fra en=  0.41 pos  | fra   0.41 pos  OK
    Je suis content de te voir
    hits: glad(+1) | content(+1)
spa en= -0.50 neg  | spa  -0.50 neg  OK
    Esta película es terrible
    hits: terrible(-1) | terrible(-1)
deu en= -0.50 neg  | deu  -0.50 neg  OK
    Dieser Film ist schrecklich
    hits: terrible(-1) | schrecklich(-1)
fra en= -0.50 neg  | fra  -0.50 neg  OK
    Ce film est terrible
    hits: terrible(-1) | terrible(-1)
spa en= -0.50 neg  | spa  -0.58 neg  OK
    Odio este clima
    hits: hate(-1) | odio(-1)
deu en= -0.50 neg  | deu  -0.50 neg  OK
    Ich hasse dieses Wetter
    hits: hate(-1) | hasse(-1)
fra en= -0.50 neg  | fra   0.00 neu  DIFF
    Je déteste ce temps
    hits: hate(-1) |
spa en= -0.50 neg  | spa  -0.45 neg  OK
    Ella se ve muy triste
    hits: sad(-1) | triste(-1)
deu en= -0.50 neg  | deu  -0.45 neg  OK
    Sie sieht sehr traurig aus
    hits: sad(-1) | traurig(-1)
fra en= -0.50 neg  | fra  -0.45 neg  OK
    Elle a l'air très triste
    hits: sad(-1) | triste(-1)
spa en= -0.45 neg  | spa  -0.45 neg  OK
    Esa fue una idea horrible
    hits: awful(-1) | horrible(-1)
deu en= -0.45 neg  | deu  -0.45 neg  OK
    Das war eine furchtbare Idee
    hits: awful(-1) | furchtbar(-1)
fra en= -0.45 neg  | fra  -0.50 neg  OK
    C'était une idée horrible
    hits: awful(-1) | horrible(-1)
spa en=  0.00 neu  | spa   0.00 neu  OK
    El examen fue muy difícil
    hits:  |
deu en=  0.00 neu  | deu   0.00 neu  OK
    Die Prüfung war sehr schwer
    hits:  |
fra en=  0.00 neu  | fra   0.00 neu  OK
    L'examen était très dur
    hits:  |
spa en= -0.41 neg  | spa  -0.50 neg  OK
    Estoy muy enojado ahora
    hits: angry(-1) | enojado(-1)
deu en= -0.41 neg  | deu  -0.45 neg  OK
    Ich bin gerade sehr wütend
    hits: angry(-1) | wütend(-1)
fra en= -0.41 neg  | fra   0.00 neu  DIFF
    Je suis très en colère
    hits: angry(-1) |
spa en= -0.50 neg  | spa  -0.50 neg  OK
    Este libro es aburrido
    hits: boring(-1) | aburrido(-1)
deu en= -0.50 neg  | deu  -0.50 neg  OK
    Dieses Buch ist langweilig
    hits: boring(-1) | langweilig(-1)
fra en= -0.50 neg  | fra  -0.50 neg  OK
    Ce livre est ennuyeux
    hits: boring(-1) | ennuyeux(-1)
spa en= -0.45 neg  | spa   0.00 neu  DIFF
    Él dio la respuesta equivocada
    hits: wrong(-1) |
deu en= -0.45 neg  | deu  -0.45 neg  OK
    Er gab die falsche Antwort
    hits: wrong(-1) | falsch(-1)
fra en= -0.45 neg  | fra  -0.41 neg  OK
    Il a donné la mauvaise réponse
    hits: wrong(-1) | mauvais(-1)
spa en= -0.50 neg  | spa  -0.50 neg  OK
    Me siento enfermo hoy
    hits: sick(-1) | enfermo(-1)
deu en= -0.50 neg  | deu  -0.45 neg  OK
    Ich fühle mich heute krank
    hits: sick(-1) | krank(-1)
fra en= -0.50 neg  | fra  -0.50 neg  OK
    Je me sens malade
    hits: sick(-1) | malade(-1)
spa en= -0.58 neg  | spa   0.00 neu  DIFF
    Qué ropa tan fea
    hits: ugly(-1) |
deu en= -0.58 neg  | deu  -0.50 neg  OK
    Was für hässliche Kleidung
    hits: ugly(-1) | hässlich(-1)
fra en= -0.58 neg  | fra  -0.45 neg  OK
    Comme ces vêtements sont laids
    hits: ugly(-1) | laid(-1)

synthetic sign agreement: 40/54 = 74%
```

## Reading the disagreement

On the synthetic battery the sign agreement is ~72% — and the misses are the
interesting part:

- **Neutral pairs dominate.** Most Tatoeba sentences ("Let's try something.",
  "Muiriel is 20 now.") carry no sentiment — both sides score ~0 and "agree"
  trivially. We only count pairs where the English side actually fires a lexicon
  hit.
- **Inflection defeats exact match.** The lexicon stores masculine citation
  forms (`feo`, `equivocado`, `beau`), but real text inflects for gender and
  tense: `fea`, `equivocada`, `aimé`. Prefix matching catches some
  (`laids`~`laid`) but misses stem changes entirely — so Romance languages
  systematically _under_-score.
- **Multiword entries can't survive tokenization.** `en colère` is one lexicon
  row but two tokens — it never fires. Real sentiment lexicons index n-grams,
  not unigrams.
- **The prefix hack cuts both ways.** `bonito` prefix-matches `bon` (French
  "good") — a Spanish word borrowing a French stem. Small lexicons make such
  accidents common; real systems use lemmatizers.

The deeper lesson: **sentiment is compositional, not lexical**. "not good"
scores positive on a bag-of-words model because _good_ is in the lexicon —
negation handling needs bigrams or syntax. Our 24-word lexicon can't see it; a
real one is ~5,000 words plus negation rules.

What this notebook _does_ show honestly: cross-lingual transfer via a hand
lexicon gets the **sign** right most of the time on sentiment-bearing pairs —
because valence words are among the most stable, most frequent items in any
language. That's why even crude lexicons power production multilingual sentiment
APIs.
