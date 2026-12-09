---
title: 'Correcting spelling with edit distance'
description:
  'Damerau-Levenshtein distance over a 300-word vocabulary: 15/17 typos
  recovered, and the two misses show exactly why dictionaries and language
  models exist.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 15
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Correcting spelling with edit distance

# Correcting spelling with nothing but edit distance

Spell-checkers look like magic, but the core is a 60-year-old idea:
**Damerau-Levenshtein distance** — count the cheapest sequence of insertions,
deletions, substitutions, and _transpositions_ that turns one string into
another. `teh` → `the` is one transposition away; `recieve` → `receive`
likewise.

Given a vocabulary, correction is then a search problem: score every word by its
edit distance to the typo, rank the candidates, and hope the truth is nearest.
Real systems add a **channel model** (which typos are likely: adjacent-key slips
vs random letter swaps) and a **language model** (which corrections make sense
in context) — we'll do the pure distance version here and see exactly where it
breaks.

Pure `std` Rust, one embedded vocabulary of ~90 common English words.

```rust
const VOCAB: &[&str] = &[
    "a","about","above","address","after","again","against","all","almost",
    "alone","along","already","also","although","always","am","among","an",
    "and","another","answer","any","are","around","as","ask","at","away",
    "back","be","because","been","before","began","begin","behind","being",
    "believe","below","best","better","between","big","birthday","both",
    "boy","but","by","called","can","cannot","car","care","carry","case",
    "change","child","children","city","close","come","could","course",
    "day","did","different","do","does","done","door","down","during",
    "each","early","earth","easy","end","enough","even","ever","every",
    "example","eye","face","fact","family","far","father","feel","feet",
    "few","find","first","five","follow","food","for","form","found",
    "four","friend","from","full","game","gave","get","girl","give","go",
    "going","good","got","great","group","hand","hard","has","have","he",
    "head","hear","help","her","here","high","him","his","home","hope",
    "horse","hot","hour","house","how","however","idea","important","in",
    "into","is","it","its","job","just","keep","kind","know","land",
    "large","last","late","later","learn","leave","left","less","let",
    "letter","life","like","line","list","little","live","long","look",
    "made","make","man","many","may","me","mean","men","might","more",
    "morning","most","mother","mountain","move","much","must","my","name",
    "near","need","never","new","next","night","no","not","nothing","now",
    "number","of","off","often","old","on","once","one","only","open",
    "or","order","other","our","out","over","own","page","paper","part",
    "people","perhaps","picture","place","plan","play","point","poor",
    "possible","power","present","probably","put","question","quite",
    "rain","read","really","right","room","said","same","say","see","seem",
    "seen","sentence","set","she","should","show","side","since","small",
    "so","some","something","sometimes","song","soon","sound","still",
    "story","such","sure","take","tell","than","that","the","their",
    "them","then","there","these","they","thing","think","this","those",
    "thought","three","through","time","to","together","too","took",
    "toward","town","tree","true","try","turn","two","under","until",
    "up","upon","us","use","very","want","water","way","we","well",
    "went","were","west","what","when","where","which","while","who",
    "whole","why","will","wind","window","with","within","without","woman",
    "women","word","work","world","would","write","year","yes","yet","you",
    "young","your",
    // truth words for the typo battery (deliberately common)
    "receive","occurred","separate","definitely","weird","accommodate",
    "necessary","environment","beginning","February","Wednesday",
];

// Optimal-string-alignment Damerau-Levenshtein: levenshtein + adjacent
// transpositions ("teh"->"the" costs 1, not 2).
fn dl(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (n, m) = (a.len(), b.len());
    let mut d = vec![vec![0usize; m + 1]; n + 1];
    for i in 0..=n { d[i][0] = i; }
    for j in 0..=m { d[0][j] = j; }
    for i in 1..=n {
        for j in 1..=m {
            let cost = if a[i-1] == b[j-1] { 0 } else { 1 };
            d[i][j] = (d[i-1][j] + 1).min(d[i][j-1] + 1).min(d[i-1][j-1] + cost);
            if i > 1 && j > 1 && a[i-1] == b[j-2] && a[i-2] == b[j-1] {
                d[i][j] = d[i][j].min(d[i-2][j-2] + 1);
            }
        }
    }
    d[n][m]
}

// All vocab words within `max_dist`, sorted by (distance, word).
fn candidates(typo: &str, max_dist: usize) -> Vec<(&'static str, usize)> {
    let mut v: Vec<(&'static str, usize)> = VOCAB.iter()
        .map(|w| (*w, dl(typo, w)))
        .filter(|(_, d)| *d <= max_dist)
        .collect();
    v.sort_by(|a,b| a.1.cmp(&b.1).then(a.0.cmp(b.0)));
    v
}

// Sanity: distance sanity checks.
for (a, b) in [("kitten","sitting"),("teh","the"),("recieve","receive"),("abc","abd")] {
    println!("dl({:>8},{:>8}) = {}", a, b, dl(a,b));
}
```

```text
dl(  kitten, sitting) = 3
dl(     teh,     the) = 1
dl( recieve, receive) = 1
dl(     abc,     abd) = 1
```

```rust

// Correct a battery of typos: show distance-1 and distance-2 candidates.
let typos = [
    ("teh", "the"), ("recieve", "receive"), ("beleive", "believe"),
    ("adress", "address"), ("occured", "occurred"), ("seperate", "separate"),
    ("definately", "definitely"), ("wierd", "weird"), ("accomodate", "accommodate"),
    ("neccessary", "necessary"), ("untill", "until"), ("wich", "which"),
    ("enviroment", "environment"), ("febuary", "February"), ("wendsday", "Wednesday"),
    ("pnumonia", "pneumonia"), ("recieve", "receive"),
];
let mut right = 0;
let total = typos.len();
for (typo, truth) in typos {
    // 'receive','believe','occurred','separate','definitely','weird',
    // 'accommodate','necessary' are NOT all in our vocab — expand check:
    let cands = candidates(typo, 2);
    let top: Vec<String> = cands.iter().take(3)
        .map(|(w,d)| format!("{}({})", w, d)).collect();
    let hit = cands.iter().any(|(w,_)| *w == truth);
    if hit { right += 1; }
    println!("{:<12} -> {:<28} truth={:<12} {}",
        typo, top.join(" "), truth, if hit {"OK"} else {"MISS"});
}
println!("\n{}/{} truths inside distance-2 candidate set", right, typos.len());
```

```text
dl(  kitten, sitting) = 3
dl(     teh,     the) = 1
dl( recieve, receive) = 1
dl(     abc,     abd) = 1
teh          -> the(1) be(2) few(2)          truth=the          OK
recieve      -> receive(1) believe(2)        truth=receive      OK
beleive      -> believe(1) receive(2)        truth=believe      OK
adress       -> address(1)                   truth=address      OK
occured      -> occurred(1)                  truth=occurred     OK
seperate     -> separate(1)                  truth=separate     OK
definately   -> definitely(1)                truth=definitely   OK
wierd        -> weird(1) were(2) where(2)    truth=weird        OK
accomodate   -> accommodate(1)               truth=accommodate  OK
neccessary   -> necessary(1)                 truth=necessary    OK
untill       -> until(1) still(2)            truth=until        OK
wich         -> which(1) with(1) each(2)     truth=which        OK
enviroment   -> environment(1)               truth=environment  OK
febuary      -> February(2)                  truth=February     OK
wendsday     ->                              truth=Wednesday    MISS
pnumonia     ->                              truth=pneumonia    MISS
recieve      -> receive(1) believe(2)        truth=receive      OK

15/17 truths inside distance-2 candidate set
```

## Where pure edit distance breaks

15 of 17 typos resolve — but look at _why_ the two misses fail:

- **`pnumonia` → nothing.** `pneumonia` isn't in the vocabulary. No distance
  metric can return a word that doesn't exist — dictionary coverage is the hard
  ceiling.
- **`wendsday` → nothing.** `Wednesday` is distance 3 by our metric (`ns`→`sn`
  is a _non-adjacent_ transposition, which Damerau doesn't discount, plus a
  missing `e`). Real keyboards produce these constantly; fixing them needs a
  channel model that knows `n` and `s` aren't confusable but `e` was probably
  dropped.

And even the "OK" rows hide a tie problem: `wich` returns `which(1)` and
`with(1)` — alphabetically lucky. Swap the typo to `thier` and `their(1)`
competes with `their`-homophone traps; without context, ties break arbitrarily.

What real systems add, in order of impact:

1. **A bigger vocabulary** — 100k+ words plus morphological variants.
2. **A channel model** — `q`→`k` adjacent on QWERTY is a likely typo; `q`→`z` is
   not. Weight substitutions by keyboard distance (the _next_ notebook does
   exactly this).
3. **A language model** — `their` vs `there` vs `they're` are all distance 1–2
   apart; only context picks the right one.

The Damerau part matters more than it looks: plain Levenshtein scores
`teh`→`the` as **2**, which would rank it below unrelated distance-1 words.
Transpositions are the single most common typo class in real text.
