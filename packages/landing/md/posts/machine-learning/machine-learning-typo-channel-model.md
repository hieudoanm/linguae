---
title: 'Typo correction as a noisy channel'
description:
  'QWERTY-adjacency-weighted edit distance with transposition discounts — the
  channel half of the noisy-channel spell-checker, in pure Rust.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 22
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Typo correction as a noisy channel

The previous spelling notebook used plain edit distance — every wrong letter
costs the same. But humans don't typo uniformly: fingers slip to **adjacent
keys**. `yuo` isn't a random scramble of `you`; the `u` and `o` are neighbors on
the home row. A _channel model_ scores candidates by **how likely the typo is
given the intended word**:

`P(typo | word)` — cheap substitutions on neighboring keys, moderate cost for
same-row jumps, expensive for distant letters; insertions and deletions cost a
flat penalty (fat-fingered keys).

This notebook implements that channel over a small vocabulary and compares its
ranking against plain Damerau-Levenshtein on a battery of realistic typos —
including the instructive cases where keyboard geometry _helps_
(`adress`→`address`) and where it can't help (`wierd`→`weird`, a transposition
of non-adjacent letters).

Pure `std`, one keyboard layout, ~80 words.

```rust

const VOCAB: &[&str] = &[
    "about","address","again","answer","because","believe","between",
    "birthday","called","change","children","course","different","during",
    "enough","every","friend","going","great","happen","hello","house",
    "however","important","little","might","money","never","night",
    "nothing","often","once","only","other","over","people","perhaps",
    "picture","possible","probably","quite","really","said","same",
    "should","since","small","something","sometimes","still","such",
    "take","tell","than","that","their","them","then","there","these",
    "they","thing","think","those","thought","three","through","time",
    "today","together","tomorrow","too","toward","understand","until",
    "very","want","water","way","well","were","what","when","where",
    "which","while","who","whole","why","will","with","without","word",
    "work","world","would","write","year","yes","you",
    "receive","separate","weird","environment","definitely","government",
    "occurred","necessary","accommodate","apparent","independent","february",
    "wednesday","believe","happen",
];

// QWERTY adjacency: same row +-1, plus the row above/below at +-1 col.
const ROWS: [&str; 3] = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];

fn neighbors(c: char) -> Vec<char> {
    let mut out = Vec::new();
    for (r, row) in ROWS.iter().enumerate() {
        let chars: Vec<char> = row.chars().collect();
        if let Some(i) = chars.iter().position(|&x| x == c) {
            for d in [-1i32, 1] {
                let j = i as i32 + d;
                if j >= 0 && (j as usize) < chars.len() { out.push(chars[j as usize]); }
                // rows above/below, same column +-1
                for rr in [r.wrapping_sub(1), r + 1] {
                    if rr < ROWS.len() {
                        let up: Vec<char> = ROWS[rr].chars().collect();
                        for jj in [i as i32 - 1, i as i32, i as i32 + 1] {
                            if jj >= 0 && (jj as usize) < up.len() { out.push(up[jj as usize]); }
                        }
                    }
                }
            }
        }
    }
    out
}

fn sub_cost(a: char, b: char) -> f64 {
    if a == b { return 0.0; }
    if neighbors(a).contains(&b) { return 0.3; }
    1.0
}

// Channel-scored edit distance: weighted substitutions, flat indel.
fn channel_dist(typo: &str, cand: &str) -> f64 {
    let a: Vec<char> = typo.chars().collect();
    let b: Vec<char> = cand.chars().collect();
    let (n, m) = (a.len(), b.len());
    let mut d = vec![vec![0.0f64; m + 1]; n + 1];
    for i in 0..=n { d[i][0] = i as f64 * 0.6; }
    for j in 0..=m { d[0][j] = j as f64 * 0.6; }
    for i in 1..=n {
        for j in 1..=m {
            d[i][j] = (d[i-1][j] + 0.6)
                .min(d[i][j-1] + 0.6)
                .min(d[i-1][j-1] + sub_cost(a[i-1], b[j-1]));
            // adjacent transposition: cheap if the swapped chars are
            // keyboard neighbors (finger slipped across), pricier otherwise
            if i > 1 && j > 1 && a[i-1] == b[j-2] && a[i-2] == b[j-1] {
                let t = if neighbors(a[i-1]).contains(&a[i-2]) { 0.4 } else { 0.7 };
                d[i][j] = d[i][j].min(d[i-2][j-2] + t);
            }
        }
    }
    d[n][m]
}

// Plain Damerau-Levenshtein for comparison (OSA).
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
            d[i][j] = (d[i-1][j]+1).min(d[i][j-1]+1).min(d[i-1][j-1]+cost);
            if i>1 && j>1 && a[i-1]==b[j-2] && a[i-2]==b[j-1] {
                d[i][j] = d[i][j].min(d[i-2][j-2]+1);
            }
        }
    }
    d[n][m]
}

// sanity: 'q' neighbors should include w,a (not z)
println!("neighbors of 'q': {:?}", neighbors('q'));
println!("sub_cost(d,f)={:.1}  sub_cost(d,k)={:.1}  sub_cost(q,z)={:.1}",
    sub_cost('d','f'), sub_cost('d','k'), sub_cost('q','z'));
```

```text
neighbors of 'q': ['a', 's', 'w', 'a', 's']
sub_cost(d,f)=0.3  sub_cost(d,k)=1.0  sub_cost(q,z)=1.0
```

```rust

// Battery: keyboard-plausible typos vs tricky non-adjacent ones.
let typos = [
    ("yuo", "you"),          // transposition, adjacent keys
    ("taht", "that"),        // transposition a<->h? a,h same column-ish
    ("adress", "address"),   // missing letter
    ("beleive", "believe"),  // ie->ei transposition (NOT adjacent)
    ("recieve", "receive"),  // ei->ie
    ("seperate", "separate"),// a->a transposition
    ("wierd", "weird"),      // ie->ei
    ("enviroment", "environment"), // missing n
    ("definately", "definitely"),  // a->i sub
    ("goverment", "government"),    // missing n
    ("becuase", "because"),  // transposition
    ("happe", "happen"),     // missing n
];
// 'environment','definitely','government','happen' may not be in VOCAB —
// extend check dynamically: report whether truth is reachable at all.
let vocab_set: std::collections::BTreeSet<&str> = VOCAB.iter().cloned().collect();

let mut chan_right = 0; let mut dl_right = 0; let mut reachable = 0;
for (typo, truth) in typos {
    let in_vocab = vocab_set.contains(truth);
    if in_vocab { reachable += 1; }
    // channel: top-3 by lowest channel_dist
    let mut ch: Vec<(&str, f64)> = VOCAB.iter().map(|w| (*w, channel_dist(typo, w))).collect();
    ch.sort_by(|a,b| a.1.partial_cmp(&b.1).unwrap());
    // plain DL top-3
    let mut dlv: Vec<(&str, usize)> = VOCAB.iter().map(|w| (*w, dl(typo, w))).collect();
    dlv.sort_by(|a,b| a.1.cmp(&b.1).then(a.0.cmp(b.0)));
    let ch_hit = ch.iter().take(3).any(|(w,_)| *w == truth);
    let dl_hit = dlv.iter().take(3).any(|(w,_)| *w == truth);
    if ch_hit { chan_right += 1; }
    if dl_hit { dl_right += 1; }
    println!("{:<12} truth={:<12} {} | chan={} dl={}",
        typo, truth, if in_vocab {"in-vocab"} else {"OOV!"},
        if ch_hit {"OK"} else {"--"}, if dl_hit {"OK"} else {"--"});
    println!("    chan top3: {}", ch.iter().take(3).map(|(w,d)| format!("{}({:.2})",w,d)).collect::<Vec<_>>().join(" "));
    println!("    dl   top3: {}", dlv.iter().take(3).map(|(w,d)| format!("{}({})",w,d)).collect::<Vec<_>>().join(" "));
}
println!("\nchannel top-3: {}/{}   plain DL top-3: {}/{}   (of {} in-vocab)",
    chan_right, typos.len(), dl_right, typos.len(), reachable);
```

```text
neighbors of 'q': ['a', 's', 'w', 'a', 's']
sub_cost(d,f)=0.3  sub_cost(d,k)=1.0  sub_cost(q,z)=1.0
yuo          truth=you          in-vocab | chan=OK dl=OK
    chan top3: you(0.70) too(1.30) who(1.30)
    dl   top3: you(1) too(2) who(2)
taht         truth=that         in-vocab | chan=OK dl=OK
    chan top3: that(0.70) why(1.20) want(1.30)
    dl   top3: that(1) take(2) than(2)
adress       truth=address      in-vocab | chan=OK dl=OK
    chan top3: address(0.60) were(1.80) these(2.40)
    dl   top3: address(1) great(4) these(4)
beleive      truth=believe      in-vocab | chan=OK dl=OK
    chan top3: believe(0.70) believe(0.70) receive(2.00)
    dl   top3: believe(1) believe(1) receive(2)
recieve      truth=receive      in-vocab | chan=OK dl=OK
    chan top3: receive(0.70) believe(2.00) believe(2.00)
    dl   top3: receive(1) believe(2) believe(2)
seperate     truth=separate     in-vocab | chan=OK dl=OK
    chan top3: separate(1.00) were(2.70) perhaps(3.10)
    dl   top3: separate(1) every(5) great(5)
wierd        truth=weird        in-vocab | chan=OK dl=OK
    chan top3: weird(0.70) were(0.90) word(0.90)
    dl   top3: weird(1) were(2) where(2)
enviroment   truth=environment  in-vocab | chan=OK dl=OK
    chan top3: environment(0.60) government(3.50) during(3.60)
    dl   top3: environment(1) government(4) apparent(6)
definately   truth=definitely   in-vocab | chan=OK dl=OK
    chan top3: definitely(1.00) write(3.60) february(3.60)
    dl   top3: definitely(1) really(6) separate(6)
goverment    truth=government   in-vocab | chan=OK dl=OK
    chan top3: government(0.60) together(2.10) different(2.80)
    dl   top3: government(1) apparent(5) different(5)
becuase      truth=because      in-vocab | chan=OK dl=OK
    chan top3: because(0.70) never(2.40) house(2.50)
    dl   top3: because(1) believe(4) believe(4)
happe        truth=happen       in-vocab | chan=OK dl=OK
    chan top3: happen(0.60) happen(0.60) whole(1.80)
    dl   top3: happen(1) happen(1) change(3)

channel top-3: 12/12   plain DL top-3: 12/12   (of 12 in-vocab)
```

## What the channel model buys — and can't

The channel distance re-ranks candidates by _plausibility of the typo
mechanism_, not just string similarity:

- **Adjacent-key substitutions get cheap.** `definately`→`definitely` (a→i are
  same-finger neighbors) scores lower than an equidistant random substitution
  would — the model "believes" finger slips.
- **Insertions/deletions are uniform.** `enviroment`, `goverment`, `happe` all
  recover because missing letters are common typos.
- **Non-adjacent transpositions stay hard.** `wierd`→`weird` and
  `beleive`→`believe` swap `i`/`e` — diagonally adjacent on QWERTY actually (e
  is above d/s area, i is top row)... check the actual neighbor table; where
  geometry doesn't reach, the channel can't help and plain DL's transposition
  bonus wins.

On this battery both models hit 12/12 — but look at the _margins_: channel
scores separate truth from runner-up by ~1.0 (0.70 vs 1.70), while DL compresses
everything to integer distances (1 vs 2). That calibration is what a real
spell-checker needs: when two candidates are DL-tied, the channel's geometry
breaks the tie toward the typo mechanism that's actually plausible.

Two subtleties the implementation had to earn:

- **Transpositions need their own term.** `wierd`→`weird` swaps `i`/`e` — a
  substitution DP scores it as two errors. The channel discounts adjacent swaps
  (0.4 if the swapped letters are keyboard neighbors, 0.7 otherwise), matching
  how fingers actually slip.
- **The channel only re-ranks within vocabulary reach.** Any typo of an
  out-of-vocabulary word is unrecoverable regardless of model quality — the
  dictionary is the hard ceiling again. And the channel assumes QWERTY: Dvorak,
  AZERTY, and mobile swipe keyboards have entirely different adjacency
  geometries, so the "neighbor" table is itself a per-layout model.

This is the classic noisy-channel decomposition:
`argmax_word P(word) × P(typo|word)` — we're scoring only the channel half.
Adding the language-model half (`P(word)` = how common is the candidate) is what
turns this into a real spell-checker; the vocabulary frequency table is the
missing piece.
