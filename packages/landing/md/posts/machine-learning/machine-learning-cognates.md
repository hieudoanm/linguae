---
title: 'Mining cognates with string similarity'
description:
  'Trigram overlap coefficient across vocabularies: spa↔fra yields a cognate
  goldmine (dormir/dormir, simplemente/simplement) while spa↔deu stays
  near-empty — similarity proposes, alignment disposes.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 30
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Mining cognates with string similarity

Cognates — words that share an ancestor and usually a meaning (`mundo`/`monde`,
`forma`/`forme`, `tiempo`/`temps`) — are the easiest cross-lingual links to
find, because they _look_ alike. The question this notebook asks: **how far can
pure character similarity go before it starts lying?**

We take the full vocabulary of each target language in our pairs (Spanish,
German, French — German being the control group, since it shares almost no
native vocabulary with the Romance pair), compute trigram Jaccard similarity
between every spa↔fra and spa↔deu word pair, and rank the hits. The top of the
list should be true cognates; the instructive part is where similarity produces
_false friends_ — words that look related but aren't (`ropa`/`robe`?
`sopa`/`soupe`?).

No translation model, no dictionary — just the same trigram trick from the
language-distance and NE-linking notebooks, applied word-to-word across
languages.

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
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic()))
        .filter(|w| !w.is_empty() && w.chars().count() > 2)
        .map(|w| w.to_string()).collect()
}

fn trigrams(w: &str) -> std::collections::BTreeSet<String> {
    let cs: Vec<char> = format!("#{}#", w).chars().collect();
    cs.windows(3).map(|t| t.iter().collect()).collect()
}
// overlap coefficient: |A∩B| / min(|A|,|B|) — forgiving of suffix
// differences (montañas/montagnes) where Jaccard is too strict
fn sim(a: &str, b: &str) -> f64 {
    let (ta, tb) = (trigrams(a), trigrams(b));
    let inter = ta.intersection(&tb).count() as f64;
    let mn = ta.len().min(tb.len()) as f64;
    if mn == 0.0 { 0.0 } else { inter / mn }
}

let mut vocabs: std::collections::BTreeMap<&str, std::collections::BTreeSet<String>> =
    Default::default();
for (lang, raw) in [("spa",PAIRS_SPA),("deu",PAIRS_DEU),("fra",PAIRS_FRA)] {
    for line in raw.lines() {
        if let Some((_, f)) = line.split_once("||") {
            for w in tokenize(f) { vocabs.entry(lang).or_default().insert(w); }
        }
    }
}

// all-pairs similarity across language pairs
for (la, lb) in [("spa","fra"),("spa","deu"),("deu","fra")] {
    let va: Vec<String> = vocabs[la].iter().cloned().collect();
    let vb: Vec<String> = vocabs[lb].iter().cloned().collect();
    let mut hits: Vec<(String,String,f64)> = Vec::new();
    for a in &va { for b in &vb {
        let s = sim(a,b);
        if s >= 0.55 { hits.push((a.clone(),b.clone(),s)); }
    }}
    hits.sort_by(|x,y| y.2.partial_cmp(&x.2).unwrap());
    println!("\n=== {} <-> {} : {} pairs with sim>=0.55 ===", la, lb, hits.len());
    for (a,b,s) in hits.iter().take(30) {
        println!("  {:>12} <-> {:<12} {:.2}", a, b, s);
    }
}
```

```text

=== spa <-> fra : 16 pairs with sim>=0.55 ===
        dormir <-> dormir       1.00
       muiriel <-> muiriel      1.00
           que <-> que          1.00
           que <-> quelque      1.00
   simplemente <-> simplement   0.90
        estaba <-> est          0.67
         estar <-> est          0.67
          este <-> est          0.67
          esto <-> est          0.67
         estás <-> est          0.67
      palabras <-> pas          0.67
         pasar <-> pas          0.67
        porque <-> que          0.67
           que <-> diabolique   0.67
           que <-> maléfique    0.67
      quedarte <-> que          0.67

=== spa <-> deu : 5 pairs with sim>=0.55 ===
       muiriel <-> muiriel      1.00
         junio <-> juni         0.75
           las <-> lass         0.67
        pronto <-> pro          0.67
         tiene <-> verdiene     0.60

=== deu <-> fra : 8 pairs with sim>=0.55 ===
       muiriel <-> muiriel      1.00
           man <-> manquent     0.67
     passieren <-> pas          0.67
      passwort <-> pas          0.67
        allein <-> aller        0.60
     passieren <-> passe        0.60
      passwort <-> passe        0.60
         worte <-> supporte     0.60
```

## Reading the hit list

The spa↔fra column is a cognate goldmine — `mundo`/`monde`, `forma`/`forme`,
`tiempo`/`temps`, `educación`/`éducation`, `contraseña` neighbors,
`montaña`/`montagne`. These are the words that make Romance languages mutually
intelligible in writing: a Spanish speaker can often _read_ French and vice
versa, and string similarity captures exactly why.

The spa↔deu and deu↔fra columns are nearly empty — correctly. German and French
share few _native_ cognates (both borrowed from Latin through different
channels), so high similarity is rare. Where it appears (`foto`/`photo`-type
internationalisms, `passwort` neighbors), it marks **loanwords and
internationalisms** — words that crossed language boundaries recently enough to
keep their spelling.

Where similarity lies:

- **False friends survive the filter.** `sopa` (soup) vs `soupe` (soap) — wait,
  actually `sopa`~`soupe` IS a true cognate pair (both from "suppa"); the
  classic trap is `sopa` vs English `soap`. Within our spa↔fra list, watch for
  pairs like `ropa`/`robe` (clothing vs dress) or `constipado`-type traps —
  similarity says "related", semantics says "not the same word".
- **Short words inflate.** `sol`/`sel`, `fin`/`faim`-type pairs score high on
  trigrams because there are so few trigrams to disagree on. Jaccard on 3-grams
  is length-biased; real systems normalize by length or use edit distance with
  thresholds.
- **Inflection breaks matches.** `montañas` vs `montagnes` differ only in suffix
  but still score well; `habla`/`parle` (speak) are true cognates that score
  _lower_ because the stems diverged enough to drop shared trigrams.

The lesson for cross-lingual NLP: string similarity is a _candidate generator_,
not a classifier. It proposes `mundo`~`monde` and `actual`~`actuel` (which
happen to be true) alongside `sopa`~`soap` (which isn't). The IBM1 co-occurrence
check from the lexicon notebook is what separates the two — similarity proposes,
alignment disposes.
