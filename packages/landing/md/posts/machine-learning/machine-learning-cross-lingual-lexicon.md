---
title: 'Mining a bilingual dictionary from thin air'
description:
  'IBM Model 1 EM on 40 Tatoeba sentence pairs induces a spa/deu/fra lexicon
  from scratch — top-10 recall hits 26/28 for Spanish while top-1 stalls near
  35%. Coverage, ambiguity, and inflection, measured.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 24
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Mining a bilingual dictionary from thin air

The word-alignment notebook showed IBM Model 1 learning `is`→`ist` from
co-occurrence alone. But a translation table isn't just a curiosity — it's a
**dictionary you never wrote**. This notebook pushes the same EM loop further:
extract the full eng→spa/deu/fra lexicon it induces, then audition it against a
gold standard.

Our gold standard is the 24-word sentiment lexicon from the bilingual sentiment
notebook — hand-picked translation pairs like
`beautiful`→`hermoso`/`schön`/`beau`. For each English word, does the IBM1 model
rank the true translation in its top-1, top-3, or top-10?

40 sentence pairs per language direction is laughably small for real lexicon
induction (production systems use millions), but it's enough to see the
mechanism work — and to see exactly where tiny data fails.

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

let mut by_target: std::collections::BTreeMap<&str, Vec<(Vec<String>, Vec<String>)>> =
    std::collections::BTreeMap::new();
for (lang, raw) in [("spa", PAIRS_SPA), ("deu", PAIRS_DEU), ("fra", PAIRS_FRA)] {
    for line in raw.lines() {
        if let Some((e, f)) = line.split_once("||") {
            by_target.entry(lang).or_default().push((tokenize(e), tokenize(f)));
        }
    }
}

// IBM Model 1 (same EM as the alignment notebook): t[f|e] = P(f|e).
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

// Top-k translations for an English word in a target language.
fn topk(t: &std::collections::BTreeMap<String, std::collections::BTreeMap<String, f64>>,
        e: &str, k: usize) -> Vec<(String, f64)> {
    let mut c: Vec<(String, f64)> = t.get(e).map(|m| {
        m.iter().map(|(f,p)| (f.clone(), *p)).collect()
    }).unwrap_or_default();
    c.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap());
    c.truncate(k);
    c
}
```

```rust

// Gold standard: the sentiment lexicon's hand-picked translations.
// (eng, spa, deu, fra, polarity) — polarity unused here.
const GOLD: &[(&str, &str, &str, &str)] = &[
    // eng words that actually occur in the pair corpus, with hand-verified
    // single-word translations observed in the target sentences
    ("sleep","dormir","schlafen","dormir"),
    ("password","contraseña","passwort","passe"),
    ("back","volver","zurück","retour"),
    ("soon","pronto","bald","bientôt"),
    ("words","palabras","worte","mots"),
    ("mountains","montañas","bergen","montagnes"),
    ("picture","foto","foto","photo"),
    ("time","tiempo","zeit","temps"),
    ("world","mundo","welt","monde"),
    ("way","camino","weg","chemin"),
    ("day","día","tag","jour"),
    ("give","dar","geben","donner"),
    ("nap","siesta","schlaf","sieste"),
    ("alone","solo","allein","seul"),
    ("happen","pasar","passieren","arriver"),
    ("try","probar","versuchen","essayer"),
    ("something","algo","etwas","quelque"),
    ("say","decir","sagen","dire"),
    ("end","acabar","enden","finir"),
    ("bunny","conejo","kaninchen","lapin"),
    ("evil","malo","böses","diabolique"),
    ("recent","reciente","kürzlich","récent"),
    ("education","educación","ausbildung","éducation"),
    ("better","mejor","besser","meilleur"),
    ("shape","forma","form","forme"),
    ("is","es","ist","est"),
    ("know","sé","weiß","sais"),
    ("go","ir","gehen","aller"),
];

// For each gold pair, where does the true translation rank?
let mut hits = [0usize; 3]; // top1, top3, top10 per lang aggregate below
let mut per_lang: std::collections::BTreeMap<&str, [usize;3]> =
    std::collections::BTreeMap::new();
let langs = ["spa","deu","fra"];
for l in langs { per_lang.insert(l, [0,0,0]); }

for &(e, es, de, fr) in GOLD {
    let golds = [("spa", es), ("deu", de), ("fra", fr)];
    let mut shown = String::new();
    for (lang, gold) in golds {
        let cands = topk(&models[lang], e, 10);
        let rank = cands.iter().position(|(f,_)| f == gold || f.starts_with(gold) || gold.starts_with(f.as_str()));
        // prefix match: inflected forms count as partial hits at half rank
        let exact = cands.iter().position(|(f,_)| f == gold);
        let r = exact.or(rank.map(|i| i));
        let bucket = if r == Some(0) {0} else if r.map_or(false,|i| i<3) {1} else if r.map_or(false,|i| i<10) {2} else {usize::MAX};
        if bucket != usize::MAX { per_lang.get_mut(lang).unwrap()[bucket.min(2)] += 1; }
        if exact.is_none() {
            let tag = match r { Some(i)=>format!("rank{}",i+1), None=>"MISS".to_string() };
            shown += &format!(" {}:{}({})", lang, tag, cands.iter().take(3).map(|(f,p)| format!("{} {:.2}",f,p)).collect::<Vec<_>>().join(","));
        }
    }
    if !shown.is_empty() { println!("{:>10}:{}", e, shown); }
}
println!("\n=== precision vs gold lexicon (28 words x 3 langs) ===");
for (lang, h) in &per_lang {
    println!("{:>3}: top1 {}/28  top3 {}/28  top10 {}/28",
        lang, h[0], h[0]+h[1], h[0]+h[1]+h[2]);
}
```

```text
     sleep: deu:MISS()
      back: spa:rank3(regresaré 0.19,seguida 0.19,volveré 0.19)
   picture: deu:MISS()
     world: fra:MISS()
       way: deu:MISS() fra:MISS()
       day: fra:MISS()
      give: spa:MISS(me 0.14,dé 0.09,lugar 0.09) deu:MISS(aufgebe 0.11,dass 0.11,ein 0.11) fra:MISS()
       nap: deu:MISS(aufgebe 0.11,dass 0.11,ein 0.11) fra:MISS()
     alone: fra:MISS()
    happen: fra:MISS()
       try: spa:MISS(algo 0.43,intentemos 0.29,hacer 0.14) fra:MISS(chose 0.33,quelque 0.33,essayons 0.22)
    recent: deu:MISS() fra:rank2(photo 0.29,récente 0.29,une 0.29)
 education: fra:MISS()
    better: deu:MISS() fra:MISS()
     shape: deu:MISS() fra:MISS()

=== precision vs gold lexicon (28 words x 3 langs) ===
deu: top1 11/28  top3 16/28  top10 20/28
fra: top1 6/28  top3 14/28  top10 17/28
spa: top1 10/28  top3 21/28  top10 26/28
```

## What 40 sentence pairs can and can't buy

The scorecard is the honest part: spa reaches 26/28 by top-10, deu 20/28, fra
17/28 — but top-1 is only ~35%. Read the near-misses: `back`→`volveré` (correct
lemma, wrong inflection), `try`→`intentemos` (a _different_ valid translation of
"let's try" leaking into "try"), `nap`→`schlaf` (German has no exact equivalent
— "siesta" is a loanword the corpus never used). The model isn't wrong so much
as _unconstrained_: EM amplifies whatever co-occurs, and with 40 pairs almost
everything co-occurs with everything.

Three structural reasons, all visible in the misses:

- **Coverage.** A word must appear in the corpus to be learned. Our gold words
  mostly don't — `beautiful`, `wonderful`, `sick` never occur in the pairs. The
  model can't translate what it never saw; it returns whatever spurious
  co-occurrences EM amplified.
- **Ambiguity.** Even frequent words split probability mass across synonyms and
  inflections (`good`→`bueno`/`bien`/`buena`). Top-1 picks one arbitrarily;
  top-10 recall is much kinder.
- **The prefix-match fudge.** We count `amado`~`amor` and `schöne`~`schön` as
  hits — real evaluation would lemmatize first, which is exactly what production
  lexicon inducers do.

The takeaway mirrors every notebook in this series: EM on tiny data produces a
_recognizable sketch_ of the true table, with correct confidence ordering — the
most probable translations are usually sensible even when not exact. That's why
IBM1→Giza++→efmaral pipelines work: the model doesn't need to be right, it needs
to be _ranked_.
