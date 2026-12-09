---
title: 'What does translation do to a sentence?'
description:
  'Word-count vs character-count ratios across eng→spa/deu/fra pairs reveal
  pro-drop, compounding, and the morphological budget every translation
  negotiates.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 21
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# What does translation do to a sentence?

"Translationese" — the detectable accent of translated text — is real, but
proving it needs labeled native-vs-translated corpora at scale. Our
40-pairs-per-language sample can't support that claim honestly: the paired
sentences _are_ the Tatoeba entries, so there's no clean control group (we
tried; deduplication left 0–2 sentences per language).

What we _can_ measure precisely is **translation shift**: how do length, word
count, and vocabulary density change when a sentence crosses languages? This is
the quantitative backbone of translationese research — translators don't just
carry meaning, they redistribute it across morphology and syntax.

Real Tatoeba pairs, eng → spa/deu/fra, pure `std` Rust.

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

#[derive(Clone)]
struct Row { ratio: f64, chars_ratio: f64, ew: usize, tw: usize, e: String, t: String }

for (lang, raw) in [("spa", PAIRS_SPA), ("deu", PAIRS_DEU), ("fra", PAIRS_FRA)] {
    let mut rows: Vec<Row> = Vec::new();
    for line in raw.lines() {
        let (e, f) = line.split_once("||").unwrap();
        let (et, ft) = (tokenize(e), tokenize(f));
        if et.is_empty() || ft.is_empty() { continue; }
        rows.push(Row {
            ratio: ft.len() as f64 / et.len() as f64,
            chars_ratio: f.chars().count() as f64 / e.chars().count() as f64,
            ew: et.len(), tw: ft.len(),
            e: e.trim().to_string(), t: f.trim().to_string(),
        });
    }
    let mean = |f: &dyn Fn(&Row) -> f64| rows.iter().map(f).sum::<f64>() / rows.len() as f64;
    println!("=== eng -> {} ({} pairs)", lang, rows.len());
    println!("  word-count ratio:  {:.2}x  (target words / eng words)", mean(&|r| r.ratio));
    println!("  char-count ratio:  {:.2}x", mean(&|r| r.chars_ratio));
    println!("  mean eng words:   {:.1}  ->  target: {:.1}",
        mean(&|r| r.ew as f64), mean(&|r| r.tw as f64));
    // extremes
    // sort by expansion
    let mut idx: Vec<usize> = (0..rows.len()).collect();
    idx.sort_by(|a,b| rows[*b].ratio.partial_cmp(&rows[*a].ratio).unwrap());
    println!("  most expanded:");
    for i in idx.iter().take(2) {
        let r = &rows[*i];
        println!("    {:.2}x  {} w -> {} w", r.ratio, r.ew, r.tw);
        println!("      EN: {}", r.e);
        println!("      {}: {}", lang, r.t);
    }
    println!("  most contracted:");
    for i in idx.iter().rev().take(2) {
        let r = &rows[*i];
        println!("    {:.2}x  {} w -> {} w", r.ratio, r.ew, r.tw);
        println!("      EN: {}", r.e);
        println!("      {}: {}", lang, r.t);
    }
}
```

```text
=== eng -> spa (40 pairs)
  word-count ratio:  0.88x  (target words / eng words)
  char-count ratio:  0.98x
  mean eng words:   5.8  ->  target: 5.0
  most expanded:
    1.67x  9 w -> 15 w
      EN: I may give up soon and just nap instead.
      spa: Quizás me dé pronto por vencido y en lugar de eso me eche una siesta.
    1.67x  3 w -> 5 w
      EN: That won't happen.
      spa: Eso no va a pasar.
  most contracted:
    0.40x  5 w -> 2 w
      EN: I will be back soon.
      spa: Volveré pronto.
    0.50x  6 w -> 3 w
      EN: I'm at a loss for words.
      spa: No tengo palabras.
=== eng -> deu (40 pairs)
  word-count ratio:  1.04x  (target words / eng words)
  char-count ratio:  1.18x
  mean eng words:   5.5  ->  target: 5.8
  most expanded:
    1.67x  3 w -> 5 w
      EN: Happy birthday, Muiriel!
      deu: Herzlichen Glückwunsch zum Geburtstag, Muiriel!
    1.44x  9 w -> 13 w
      EN: Learning should not be forced. Learning should be encouraged.
      deu: Zum Lernen sollte man nicht gezwungen werden. Zum Lernen sollte man ermutigt werden.
  most contracted:
    0.56x  9 w -> 5 w
      EN: Everyone must learn on their own in the end.
      deu: Letztendlich muss jeder selbst lernen.
    0.67x  6 w -> 4 w
      EN: This is never going to end.
      deu: Das wird nie enden.
=== eng -> fra (40 pairs)
  word-count ratio:  0.94x  (target words / eng words)
  char-count ratio:  1.15x
  mean eng words:   5.5  ->  target: 5.2
  most expanded:
    1.50x  4 w -> 6 w
      EN: The password is "Muiriel".
      fra: Le mot de passe est « Muiriel ».
    1.40x  5 w -> 7 w
      EN: I will be back soon.
      fra: Je serai de retour dans une minute.
  most contracted:
    0.60x  5 w -> 3 w
      EN: Is it a recent picture?
      fra: Est-ce une photo récente ?
    0.60x  5 w -> 3 w
      EN: That was an evil bunny.
      fra: C’était un lapin diabolique.
```

## The typology of translation shift

The ratios encode real linguistic facts — and they split along **word count vs
character count**, which is the whole lesson:

- **Spanish contracts in words (0.88×) but not characters (0.98×).** Spanish is
  _pro-drop_: `Volveré pronto` carries "I will be back soon" in 3 words where
  English needs 5 — the subject pronoun is absorbed into verb morphology. Word
  count falls; character count barely moves because Spanish words are longer.
- **German expands in characters (1.18×) but barely in words (1.04×).**
  Compounds pack meaning into single long tokens: `Geburtstag`, `Glückwunsch` —
  fewer boundaries, more letters per word. English splits what German fuses.
- **French sits between** (0.94× words, 1.15× chars) — analytic like English but
  with mandatory articles and `ne...pas`, pushing chars up.

So "does translation expand?" has no single answer — it depends which unit you
count. **Words** measure syntactic budget (function words, pro-drop,
compounding); **characters** measure morphological budget (agglutination,
compounding, inflection). A translation "expands" precisely when the target
language spends characters on morphology that the source spends on separate
words.

This is the quantitative shadow of translationese: the same forces that make
`Volveré` one word make translated Spanish _feel_ different from native Spanish
— function words redistribute, they don't disappear. Detecting that residue
needs a language model, not a ruler — but the ruler already shows you where to
look.

Caveat that keeps this honest: 40 pairs per direction is a small, topic-skewed
sample (birthdays, passwords, weather). The _direction_ of the ratios is
reliable; exact values would move with a larger, topic-balanced corpus.
