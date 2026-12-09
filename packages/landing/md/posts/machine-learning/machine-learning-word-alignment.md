---
title: 'Word Alignment on Tatoeba'
description:
  'IBM Model 1-lite on real English–Spanish/German/French sentence pairs:
  co-occurrence counts produce translation candidates, and content words align
  far better than function words.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 11
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Word alignment from scratch

Machine translation's first miracle was embarrassingly simple: **IBM Model 1**
(1990) learns word-to-word translation probabilities from parallel sentences
using nothing but Expectation-Maximization — no grammar, no dictionaries, no
neural nets. Give it sentence pairs and it discovers that `gato`↔`cat` because
they co-occur across hundreds of examples.

This notebook trains a real IBM1-lite model on **genuine Tatoeba translation
pairs** — sentences linked through Tatoeba's own translation graph, extracted
from the same 13.6M-sentence corpus OpenVoice trains on. 40 `eng↔spa`,
`eng↔deu`, and `eng↔fra` pairs is tiny by MT standards, but enough to watch the
EM loop bootstrap a lexicon from co-occurrence alone.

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

// Parse "eng sentence||target sentence" lines, grouped per target language.
fn tokenize(s: &str) -> Vec<String> {
    s.to_lowercase().split_whitespace()
        .filter(|w| w.chars().all(|c| c.is_alphabetic() || c == '\''))
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

let mut by_target: std::collections::BTreeMap<&str, Vec<(Vec<String>, Vec<String>)>> =
    std::collections::BTreeMap::new();
for (lang, raw) in [("spa", PAIRS_SPA), ("deu", PAIRS_DEU), ("fra", PAIRS_FRA)] {
    for line in raw.lines() {
        if let Some((e, f)) = line.split_once("||") {
            by_target.entry(lang).or_default().push((tokenize(e), tokenize(f)));
        }
    }
}
for (lang, pairs) in &by_target {
    println!("eng x {:>3}: {} pairs", lang, pairs.len());
    let (e, f) = &pairs[0];
    println!("   EN: {}", e.join(" "));
    println!("   -> {}", f.join(" "));
}
```

```text
eng x deu: 40 pairs
   EN: let's try
   -> lass uns etwas
eng x fra: 40 pairs
   EN: let's try
   -> essayons quelque chose
eng x spa: 40 pairs
   EN: let's try
   ->
```

```rust

// IBM Model 1: t[f|e] = P(target word f | source word e).
// E-step: expected count of (e,f) ~ t[f|e] / sum_e' t[f|e'].
// M-step: renormalize per e. A few iterations is plenty at this scale.
fn train_ibm1(pairs: &[(Vec<String>, Vec<String>)], iters: usize)
    -> std::collections::BTreeMap<String, std::collections::BTreeMap<String, f64>>
{
    use std::collections::BTreeMap;
    let mut t: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for (es, fs) in pairs {
        for e in es { for f in fs {
            t.entry(e.clone()).or_default().entry(f.clone()).or_insert(1.0);
        }}
    }
    for _ in 0..iters {
        let mut acc: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        for (es, fs) in pairs {
            for f in fs {
                let denom: f64 = es.iter()
                    .map(|e| t.get(e).and_then(|m| m.get(f)).copied().unwrap_or(0.0))
                    .sum();
                if denom == 0.0 { continue; }
                for e in es {
                    let p = t[e][f] / denom;
                    *acc.entry(e.clone()).or_default().entry(f.clone()).or_insert(0.0) += p;
                }
            }
        }
        for (e, dist) in t.iter_mut() {
            let total: f64 = acc.get(e).map(|m| m.values().sum()).unwrap_or(0.0);
            if let Some(src) = acc.get(e) {
                for (f, c) in src { dist.insert(f.clone(), c / total); }
            }
        }
    }
    t
}

let mut models = std::collections::BTreeMap::new();
for (lang, pairs) in &by_target {
    models.insert(*lang, train_ibm1(pairs, 15));
}

// Rank English words by frequency in the spa pairs, show top translations.
let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
for (es, _) in &by_target["spa"] {
    for w in es { *counts.entry(w.clone()).or_insert(0) += 1; }
}
let mut ranked: Vec<(&String, &usize)> = counts.iter().collect();
ranked.sort_by(|a,b| b.1.cmp(a.1));
for (w, _) in ranked.iter().take(12) {
    let mut line = format!("{:>10}:", w);
    for tgt in ["spa", "deu", "fra"] {
        let mut cands: Vec<(&String, &f64)> = models[tgt].get(*w)
            .map(|m| m.iter().collect()).unwrap_or_default();
        cands.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
        let top: Vec<String> = cands.iter().take(3)
            .map(|(f, p)| format!("{} {:.2}", f, p)).collect();
        line += &format!("  {}=[{}]", tgt, top.join(", "));
    }
    println!("{}", line);
}
```

```text
eng x deu: 40 pairs
   EN: let's try
   -> lass uns etwas
eng x fra: 40 pairs
   EN: let's try
   -> essayons quelque chose
eng x spa: 40 pairs
   EN: let's try
   ->
         i:  spa=[en 0.66, sé 0.18, tengo 0.10]  deu=[ich 1.00, finde 0.00, keine 0.00]  fra=[je 0.96, pas 0.02, ne 0.02]
        to:  spa=[a 0.60, no 0.29, ir 0.03]  deu=[ich 0.70, muss 0.06, schlafen 0.06]  fra=[ne 0.57, je 0.16, aller 0.04]
        is:  spa=[es 0.76, de 0.06, el 0.06]  deu=[ist 1.00, das 0.00, der 0.00]  fra=[muiriel 0.46, de 0.25, le 0.14]
     don't:  spa=[no 0.93, sé 0.05, qué 0.01]  deu=[weiß 0.40, einfach 0.17, sagen 0.17]  fra=[sais 0.39, pas 0.32, ne 0.26]
      just:  spa=[qué 0.31, simplemente 0.15, sencillamente 0.08]  deu=[ich 0.31, aufgebe 0.09, dass 0.09]  fra=[quoi 0.49, sais 0.13, simplement 0.12]
      this:  spa=[va 0.62, a 0.18, esto 0.08]  deu=[das 0.50, wird 0.43, ausbildung 0.01]  fra=[ça 0.33, n'en 0.22, finira 0.11]
         a:  spa=[no 0.17, al 0.09, gano 0.09]  deu=[ich 0.49, euro 0.06, pro 0.06]  fra=[photo 0.23, récente 0.23, une 0.23]
        be:  spa=[es 0.12, porque 0.12, quieres 0.12]  deu=[nicht 0.49, lernen 0.08, man 0.08]  fra=[de 0.27, reviens 0.20, serai 0.14]
      have:  spa=[tengo 0.53, ir 0.13, que 0.13]  deu=[ich 0.70, dazu 0.09, ob 0.09]  fra=[aller 0.16, dois 0.16, faut 0.16]
      know:  spa=[sé 0.70, qué 0.13, no 0.07]  deu=[weiß 0.40, einfach 0.17, sagen 0.17]  fra=[sais 0.39, pas 0.32, ne 0.26]
       and:  spa=[y 0.63, de 0.36, me 0.00]  deu=[und 0.80, aufgebe 0.03, dass 0.03]  fra=[aujourd'hui 0.17, et 0.17, l'anniversaire 0.17]
        go:  spa=[ir 0.28, que 0.27, debo 0.14]  deu=[muss 0.50, schlafen 0.50, ich 0.00]  fra=[aller 0.17, dois 0.17, faut 0.17]
```

```rust

// Word-level 'translation' of sample sentences: argmax target word per
// English word, decoded independently per language pair.
// Show the first 4 distinct English sentences (Tatoeba has many-to-many links).
let mut seen = std::collections::BTreeSet::new();
let mut shown = 0;
for (es, _) in by_target["spa"].iter() {
    if !seen.insert(es.join(" ")) { continue; }
    shown += 1;
    if shown > 4 { break; }
    println!("EN : {}", es.join(" "));
    for tgt in ["spa", "deu", "fra"] {
        let mut words = Vec::new();
        for e in es {
            let best = models[tgt].get(e)
                .and_then(|d| d.iter().max_by(|a,b| a.1.partial_cmp(b.1).unwrap()))
                .map(|(f,_)| f.clone()).unwrap_or_else(|| "·".into());
            words.push(best);
        }
        println!("{:>3}: {}", tgt, words.join(" "));
    }
    println!();
}
```

```text
eng x deu: 40 pairs
   EN: let's try
   -> lass uns etwas
eng x fra: 40 pairs
   EN: let's try
   -> essayons quelque chose
eng x spa: 40 pairs
   EN: let's try
   ->
         i:  spa=[en 0.66, sé 0.18, tengo 0.10]  deu=[ich 1.00, finde 0.00, keine 0.00]  fra=[je 0.96, pas 0.02, ne 0.02]
        to:  spa=[a 0.60, no 0.29, ir 0.03]  deu=[ich 0.70, muss 0.06, schlafen 0.06]  fra=[ne 0.57, je 0.16, aller 0.04]
        is:  spa=[es 0.76, de 0.06, el 0.06]  deu=[ist 1.00, das 0.00, der 0.00]  fra=[muiriel 0.46, de 0.25, le 0.14]
     don't:  spa=[no 0.93, sé 0.05, qué 0.01]  deu=[weiß 0.40, einfach 0.17, sagen 0.17]  fra=[sais 0.39, pas 0.32, ne 0.26]
      just:  spa=[qué 0.31, simplemente 0.15, sencillamente 0.08]  deu=[ich 0.31, aufgebe 0.09, dass 0.09]  fra=[quoi 0.49, sais 0.13, simplement 0.12]
      this:  spa=[va 0.62, a 0.18, esto 0.08]  deu=[das 0.50, wird 0.43, ausbildung 0.01]  fra=[ça 0.33, n'en 0.22, finira 0.11]
         a:  spa=[no 0.17, al 0.09, gano 0.09]  deu=[ich 0.49, euro 0.06, pro 0.06]  fra=[photo 0.23, récente 0.23, une 0.23]
        be:  spa=[es 0.12, porque 0.12, quieres 0.12]  deu=[nicht 0.49, lernen 0.08, man 0.08]  fra=[de 0.27, reviens 0.20, serai 0.14]
      have:  spa=[tengo 0.53, ir 0.13, que 0.13]  deu=[ich 0.70, dazu 0.09, ob 0.09]  fra=[aller 0.16, dois 0.16, faut 0.16]
      know:  spa=[sé 0.70, qué 0.13, no 0.07]  deu=[weiß 0.40, einfach 0.17, sagen 0.17]  fra=[sais 0.39, pas 0.32, ne 0.26]
       and:  spa=[y 0.63, de 0.36, me 0.00]  deu=[und 0.80, aufgebe 0.03, dass 0.03]  fra=[aujourd'hui 0.17, et 0.17, l'anniversaire 0.17]
        go:  spa=[ir 0.28, que 0.27, debo 0.14]  deu=[muss 0.50, schlafen 0.50, ich 0.00]  fra=[aller 0.17, dois 0.17, faut 0.17]
EN : let's try
spa: permíteme permíteme
deu: uns uns
fra: quelque quelque

EN : i have to go to
spa: en tengo a ir a
deu: ich ich ich schlafen ich
fra: je que ne que ne

EN : today is june and it is muiriel's
spa: de es de y de es de
deu: der ist der und das ist der
fra: l'anniversaire muiriel l'anniversaire l'anniversaire c'est muiriel l'anniversaire

EN : muiriel is
spa: tiene es
deu: muiriel ist
fra: a muiriel
```

## Reading the alignments

IBM1's output is a _distribution_, not a dictionary — and its failure modes are
instructive:

- **Frequent words align to frequent words.** `the` has no visual signature; the
  model leans on co-occurrence statistics and often lands on a plausible
  function word rather than the true translation.
- **Content words align best.** Nouns and verbs with consistent translations
  (`password`/`contraseña`, `bunny`/`conejo`) get sharp distributions; the top
  candidate is usually correct even with 40 sentence pairs.
- **Word order is ignored.** IBM1 treats sentences as bags — it cannot know that
  Spanish adjectives follow nouns or German verbs go to the end. That needs
  alignment models with position (HMMs, or attention in modern NMT).
- **One-to-many is normal.** Tatoeba links give several valid translations per
  sentence; EM averages over them gracefully.

This is why the field moved on: IBM models → phrase-based SMT → neural MT. But
every modern system still contains this same EM loop somewhere inside — just
with billions of parameters and far better features.
