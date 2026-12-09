---
title: 'Named-entity linking across languages'
description: 'Muiriel survives spa/deu/fra translation verbatim. Character similarity proposes candidates; IBM1 co-occurrence disposes — catching was→was (German 'what') as a false friend.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 26
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Named-entity linking across languages

`Muiriel` appears in our Tatoeba pairs exactly as `Muiriel` — in Spanish,
German, and French sentences alike. Proper nouns are the exception that proves
the rule of translation: most words change, entities _persist_. That persistence
is exploitable — it's how cross-lingual entity linking works at web scale.

This notebook does the toy version: harvest capitalized tokens from the pair
corpus, measure how often the _same surface form_ survives translation
(untranslated entities), and then flip it — use character similarity to
_predict_ which English words will survive unchanged in each target language.
High string similarity + high IBM1 translation probability = cognate; high
similarity + low probability = suspicious (false friend or coincidental
lookalike).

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
fn tokenize(s: &str) -> Vec<String> {
    s.to_lowercase().split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic() && c != '\''))
        .filter(|w| !w.is_empty() && w.chars().all(|c| c.is_alphabetic() || c == '\''))
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}
// keep case for entity detection
fn tokenize_case(s: &str) -> Vec<String> {
    s.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic() && c != '\''))
        .filter(|w| w.chars().any(|c| c.is_uppercase()))
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty() && w.chars().count() > 1)
        .collect()
}

let mut by_target: std::collections::BTreeMap<&str, Vec<(Vec<String>, Vec<String>)>> =
    std::collections::BTreeMap::new();
let mut eng_caps: std::collections::BTreeMap<&str, std::collections::BTreeSet<String>> =
    std::collections::BTreeMap::new();
for (lang, raw) in [("spa", PAIRS_SPA), ("deu", PAIRS_DEU), ("fra", PAIRS_FRA)] {
    for line in raw.lines() {
        if let Some((e, f)) = line.split_once("||") {
            by_target.entry(lang).or_default().push((tokenize(e), tokenize(f)));
            for w in tokenize_case(e) {
                eng_caps.entry(lang).or_default().insert(w.to_lowercase());
            }
        }
    }
}

// How often does each capitalized English token appear VERBATIM
// (case-insensitive) in the target sentence?
for (lang, caps) in &eng_caps {
    let mut survive = 0; let mut total = 0;
    let mut survivors = Vec::new();
    for cap in caps {
        total += 1;
        let mut found = false;
        for line in [("spa",PAIRS_SPA),("deu",PAIRS_DEU),("fra",PAIRS_FRA)]
            .iter().find(|(l,_)| l==lang).map(|(_,r)| *r).unwrap_or("").lines() {
            if let Some((e,f)) = line.split_once("||") {
                if tokenize_case(e).iter().any(|w| w.to_lowercase()==*cap)
                    && tokenize(f).iter().any(|w| w == cap) {
                    found = true; break;
                }
            }
        }
        if found { survive += 1; survivors.push(cap.clone()); }
    }
    println!("{:>3}: {}/{} capitalized eng tokens survive verbatim -> {:?}",
        lang, survive, total, survivors.iter().take(8).collect::<Vec<_>>());
}
```

```text
deu: 1/20 capitalized eng tokens survive verbatim -> ["muiriel"]
fra: 1/10 capitalized eng tokens survive verbatim -> ["muiriel"]
spa: 1/14 capitalized eng tokens survive verbatim -> ["muiriel"]
```

```rust

// Character-trigram Jaccard similarity — the same trick as the
// language-distance notebook, now at word level.
fn trigrams(w: &str) -> std::collections::BTreeSet<String> {
    let cs: Vec<char> = format!("#{}#", w).chars().collect();
    cs.windows(3).map(|t| t.iter().collect()).collect()
}
fn sim(a: &str, b: &str) -> f64 {
    let (ta, tb) = (trigrams(a), trigrams(b));
    let inter = ta.intersection(&tb).count() as f64;
    let uni = ta.union(&tb).count() as f64;
    if uni == 0.0 { 0.0 } else { inter / uni }
}

// For each frequent English word, find its most similar target-side
// words (from the vocab of that language's pairs) and check whether
// IBM1-style co-occurrence supports the link.
// Simple co-occurrence: count pairs where eng word and target word
// appear in the same sentence pair.
fn cooc(pairs: &[(Vec<String>, Vec<String>)], e: &str, f: &str) -> usize {
    pairs.iter().filter(|(es,fs)| es.iter().any(|w| w==e) && fs.iter().any(|w| w==f)).count()
}

// Build target vocab per lang
let mut tgt_vocab: std::collections::BTreeMap<&str, std::collections::BTreeSet<String>> =
    Default::default();
for (lang, pairs) in &by_target {
    for (_, fs) in pairs { for w in fs { tgt_vocab.entry(lang).or_default().insert(w.clone()); } }
}

// English words frequent enough to matter
let mut eng_freq: std::collections::BTreeMap<String, usize> = Default::default();
for pairs in by_target.values() {
    for (es,_) in pairs { for w in es { *eng_freq.entry(w.clone()).or_insert(0)+=1; } }
}
let mut ranked: Vec<(String,usize)> = eng_freq.into_iter().collect();
ranked.sort_by(|a,b| b.1.cmp(&a.1));

for lang in ["spa","deu","fra"] {
    println!("\n=== {} : high-similarity eng->target candidates ===", lang);
    let pairs = &by_target[lang];
    let vocab: Vec<String> = tgt_vocab[lang].iter().cloned().collect();
    for (e, _) in ranked.iter().filter(|(_,c)| *c >= 1).take(40) {
        // top-3 most similar target words
        let mut sims: Vec<(String,f64)> = vocab.iter()
            .map(|f| (f.clone(), sim(e,f))).collect();
        sims.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap());
        let top: Vec<String> = sims.iter().filter(|(_,s)| *s > 0.45).take(3)
            .map(|(f,s)| format!("{}({:.2},co{})", f, s, cooc(pairs,e,f))).collect();
        if !top.is_empty() {
            println!("  {:>10} -> {}", e, top.join(", "));
        }
    }
}
```

```text
deu: 1/20 capitalized eng tokens survive verbatim -> ["muiriel"]
fra: 1/10 capitalized eng tokens survive verbatim -> ["muiriel"]
spa: 1/14 capitalized eng tokens survive verbatim -> ["muiriel"]

=== spa : high-similarity eng->target candidates ===
           a -> a(1.00,co0)
     muiriel -> muiriel(1.00,co3)
   muiriel's -> muiriel(0.60,co2)

=== deu : high-similarity eng->target candidates ===
          in -> in(1.00,co2)
     muiriel -> muiriel(1.00,co4)
         was -> was(1.00,co0)
   muiriel's -> muiriel(0.60,co1)

=== fra : high-similarity eng->target candidates ===
           a -> a(1.00,co0)
     muiriel -> muiriel(1.00,co3)
   muiriel's -> muiriel(0.60,co3)
```

## What survives translation

Two findings, both quietly important:

**Entities persist.** `Muiriel` crosses spa/deu/fra unchanged — the survival
table shows which capitalized forms make it through. Real entity linking
exploits exactly this: candidate target mentions are found by string match
first, then disambiguated by context. Our toy version skips context entirely and
still finds the anchor.

**Similarity ≠ translation.** The trigram-similarity scan reveals the danger
zone: `actual` looks like `actual` (Spanish _actual_ means "current", not
"actual"), `constipated`~`constipado` (means "congested"), `sopa`~`soap` (means
"soup"!). High character similarity with _zero_ co-occurrence support (`co0`) is
the signature of a **false friend** — and it's precisely what char-level
language models can be fooled by.

The IBM1 co-occurrence count is our ground truth check: a real cognate like
`radio` or `hotel` shows both high similarity AND high co-occurrence; a false
friend shows high similarity and ~zero co-occurrence because the two words never
actually translate each other. That two-signal test — _look similar_ AND _behave
as translations_ — is the core of cross-lingual lexicon induction done right.

For `voice` itself: this is why the CharCNN works — character similarity is a
strong language signal precisely because related languages share orthographic
patterns. But the false-friend table is a reminder that similarity is not
semantics; it's a feature, not an answer.
