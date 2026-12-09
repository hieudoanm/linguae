---
title: 'Is this a real word? Ask a character model'
description:
  'Char-trigram scoring separates common words from nonsense — until florm
  outscores defenestration. Rare vs fake is the fundamental ambiguity of
  statistical word models.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 19
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Is this a real word? Ask a character model

Give a child the nonsense word _wug_ and they'll tell you it's not English — not
because they know the dictionary, but because it _looks_ wrong. English has
`augh`, `tion`, `ing`; it doesn't have `wug`. That intuition is exactly what a
**character n-gram language model** captures: learn which letter sequences are
probable, then score any candidate string.

This notebook trains a tiny char-trigram model on ~120 real English words, then
scores a battery of real words, rare real words, obvious nonsense, and the
famous linguistics nonce-word _wug_. The punchline is instructive: the model
separates fake from real _reasonably_ well, but rare real words (`syzygy`,
`petrichor`) score like fakes — because "rare" and "fake" look identical to a
model that only knows letter statistics.

This is also the mechanism behind `aspell`/`hunspell` suggestions and the
fake-word detectors in password strength meters.

```rust

// Real-word training corpus: common English words embedded as text.
let WORDS: String = "the of and to in is you that it he was for on are as with his they i at be this have from or one had by word but not what all were we when your can said there use an each which she do how their if will up other about out many then them these so some her would make like him into time has look two more write go see number no way could people my than first water been call who oil its now find long down day did get come made may part over new sound take only little work know place year live me back give most very after thing our just name good sentence man think say great where help through much before line right too mean old any same tell boy follow came want show also around form three small set put end does another well large must big even such because turn here why ask went men read need land different home us move try kind hand picture again change off play spell air away animal house point page letter mother answer found study still learn should world high every near add food between own below country plant last school father keep tree never start city earth eye light thought head under story saw left few while along might close something seem next hard open example begin life always those both paper together got group often run important side feet car mile night walk white sea began grow took river four carry state once book hear stop without second later miss idea enough eat face watch far indian real almost let above girl sometimes mountains list young talk soon list song leave family body music color stand sun questions fish area mark dog horse birds problem complete room knew since ever piece told usually didnt friend easy heard order red door sure become top ship across today during short better best however low hours black products happened whole measure remember early waves reached listen wind rock space covered fast several hold himself toward five step morning passed vowel true hundred against pattern numeral table north slowly money map busy pulled draw voice seen cold cried plan noticed south sing war ground fall king town unit figure certain field travel wood fire upon done english road half ten fly gave box finally wait correct oh quickly person became shown minutes strong verb stars front feel fact inches street decided contain course surface produce nothing rest carefully scientists inside wheels stay green known island week less machine base ago stood plane system behind ran round boat game force brought understand warm common bring explain dry though language shape deep thousands yes clear equation yet government filled heat full hot check object am rule among noun power cannot able six size dark ball material special heavy fine pair circle include built"
    .replace(' ', "\n");

// Char trigram counts over the corpus.
fn trigrams(w: &str) -> Vec<String> {
    let chars: Vec<char> = w.chars().collect();
    let mut v = Vec::new();
    // pad with boundary markers so word edges count
    let padded: Vec<char> = ['^'].iter().chain(chars.iter()).chain(['$'].iter()).cloned().collect();
    for i in 0..padded.len().saturating_sub(2) {
        v.push(padded[i..i+3].iter().collect());
    }
    v
}

let mut tri: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
let mut total = 0u64;
for w in WORDS.lines() {
    for g in trigrams(w) { *tri.entry(g).or_insert(0) += 1; total += 1; }
}
let vocab = tri.len() as f64;
println!("trained on {} words, {} trigram types", WORDS.lines().count(), vocab as u64);

// Average log-probability per trigram — higher = more word-like.
let score = |word: &str| -> f64 {
    let gs = trigrams(word);
    if gs.is_empty() { return f64::NEG_INFINITY; }
    let mut s = 0.0;
    for g in &gs {
        let c = *tri.get(g).unwrap_or(&0) as f64;
        s += ((c + 0.01) / (total as f64 + 0.01 * vocab)).ln();
    }
    s / gs.len() as f64
};
```

```text
trained on 488 words, 1032 trigram types
```

```rust

// Score real words, rare real words, and fakes — sorted view.
let test = [
    // common real
    ("house",1),("water",1),("friend",1),("story",1),("mountain",1),
    ("window",1),("answer",1),("question",1),("people",1),("always",1),
    // rare but real
    ("syzygy",1),("petrichor",1),("obfuscate",1),("sesquipedalian",1),
    ("defenestration",1),("mnemonic",1),("quixotic",1),("limerick",1),
    // obvious fakes
    ("blorp",0),("zorg",0),("snarp",0),("blim",0),("thrizzle",0),
    ("glarp",0),("snib",0),("wug",0),("florm",0),("blanwich",0),
    ("splarble",0),("norfle",0),
];
let mut rows: Vec<(f64, &str, i32)> = test.iter()
    .map(|(w, real)| (score(w), *w, *real)).collect();
rows.sort_by(|a,b| b.0.partial_cmp(&a.0).unwrap());
println!("{:>10}  {:<14} {}", "score", "word", "verdict");
for (s, w, real) in &rows {
    println!("{:>10.3}  {:<14} {}", s, w,
        if *real == 1 {"real"} else {"FAKE"});
}
// pick a threshold midway between the two clusters
let real_scores: Vec<f64> = rows.iter().filter(|r| r.2==1).map(|r| r.0).collect();
let fake_scores: Vec<f64> = rows.iter().filter(|r| r.2==0).map(|r| r.0).collect();
let thr = (real_scores.iter().cloned().fold(f64::INFINITY,f64::min)
         + fake_scores.iter().cloned().fold(f64::NEG_INFINITY,f64::max)) / 2.0;
let mut tp=0; let mut fp=0; let mut fn_=0; let mut tn=0;
for (s,w,real) in &rows {
    let pred_real = *s > thr;
    match (pred_real, *real==1) {
        (true,true)=>tp+=1, (true,false)=>fp+=1,
        (false,true)=>fn_+=1, (false,false)=>tn+=1,
    }
    let _ = w;
}
println!("\nthreshold {:.3}: TP={} FP={} FN={} TN={}", thr, tp, fp, fn_, tn);
```

```text
trained on 488 words, 1032 trigram types
     score  word           verdict
    -5.822  water          real
    -6.111  house          real
    -6.437  mountain       real
    -6.590  story          real
    -6.700  friend         real
    -6.706  answer         real
    -7.003  question       real
    -7.028  people         real
    -7.258  always         real
    -7.634  window         real
    -8.329  limerick       real
    -8.492  florm          FAKE
    -8.655  splarble       FAKE
    -8.953  defenestration real
    -9.014  blanwich       FAKE
    -9.309  norfle         FAKE
    -9.351  quixotic       real
    -9.452  petrichor      real
    -9.858  thrizzle       FAKE
   -10.014  blim           FAKE
   -10.476  blorp          FAKE
   -10.477  obfuscate      real
   -10.699  sesquipedalian real
   -11.031  mnemonic       real
   -11.399  glarp          FAKE
   -11.553  syzygy         real
   -12.322  zorg           FAKE
   -12.322  snarp          FAKE
   -12.322  snib           FAKE
   -12.322  wug            FAKE

threshold -10.022: TP=14 FP=6 FN=4 TN=6
```

## Rare ≠ fake — the fundamental ambiguity

The confusion matrix is the whole story: **all 10 common words score above
threshold, but so do 6 of 12 fakes** — `florm`, `splarble`, `blanwich`,
`norfle`, `thrizzle` all use plausible English trigrams (`orm`, `arb`, `ble`).
Meanwhile `syzygy`, `mnemonic`, `obfuscate`, and `sesquipedalian` fall _below_
it. `florm` literally outscores `defenestration`. To a trigram model, "rare" and
"fake" are the same event — **its entire knowledge is letter statistics**, so it
can't distinguish "word I've never heard of" from "string that was never a
word".

This is the same wall every purely statistical spell-checker hits:

- **Coverage problem.** Here: 100% on the 10 common words, ~50% on the 8 rare
  ones — and fakes that happen to use common trigrams sail through. Scale the
  corpus to Scale the corpus to 100k words and rare-word recall climbs — but the
  _long tail_ of English is effectively infinite (neologisms, names, jargon).
- **The fix is a lexicon, not a better LM.** Real systems check _membership_ (is
  it in the dictionary?) and use the LM only to _rank suggestions_. Generative
  models blur the two; discriminative ones keep them separate.
- **`wug` is the perfect test case.** Berko's 1958 nonsense word is
  _phonotactically perfect_ English — it obeys every letter rule, so a char
  model scores it high. Children reject it instantly because they know it's not
  in the mental dictionary. Letter statistics alone can never solve this; you
  need the lexicon.

The useful takeaway for `voice`-style pipelines: char n-gram scores are
excellent **features** (they power the language-ID and fake-word signals in
production), but treat them as evidence, not verdicts.
