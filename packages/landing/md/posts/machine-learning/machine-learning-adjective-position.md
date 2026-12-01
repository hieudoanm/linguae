---
title: 'Where do adjectives live?'
description:
  'Token-position voting on real translation pairs: German uniformly
  pre-nominal, Spanish mostly post but comparatives flip, French genuinely
  splits — méchant lapin vs lapin diabolique.'
author: 'Linguae Team'
date: '2026-11-30'
order: 28
tags: ['machine-learning', 'rust', 'notebook', 'nlp']
---

# Where do adjectives live?

Ask a linguist "does the adjective go before or after the noun?" and the honest
answer is _it depends on the language AND the adjective_. English and German put
them before (`a evil bunny`→`ein böses Kaninchen`); Spanish puts most after
(`un conejo malo`); French is the famous split — `un méchant lapin` but
`un lapin diabolique`, both in the same corpus.

This notebook measures adjective position directly from our Tatoeba pairs. No
parser, no dependency tree — just token positions. For each adjective token we
find, we locate the nearest noun in the same sentence and vote: does the
adjective precede or follow?

The catch: we need small adjective and noun lexicons per language. That's
exactly what a real pipeline gets from a morphological analyzer — here we
hand-write ~10 stems per language, which is plenty for a 40-sentence corpus.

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
fn tokens(s: &str) -> Vec<String> {
    s.to_lowercase().split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic()))
        .filter(|w| !w.is_empty()).map(|w| w.to_string()).collect()
}

// adjective stems + noun stems per target language (hand-picked from
// the pair corpus; stems match by prefix to catch inflection)
const ADJ: &[(&str, &[&str], &[&str])] = &[
    ("spa", &["malo","reciente","mejor","bueno","feliz","triste","malo",
              "peor","hermoso","maravilloso","contento","enfermo","aburrido",
              "enojado","horrible","increíble","divertido","pobre","equivocado"],
          &["conejo","foto","forma","contraseña","palabra","montaña","cumpleaños",
            "tiempo","mundo","camino","día","siesta","educación","lugar"]),
    ("deu", &["bös","besser","best","schön","glücklich","traurig","krank",
              "langweilig","wütend","schrecklich","toll","arm","falsch",
              "schlimm","nett","lustig","klein","groß","neu","alt","gut"],
          &["kaninchen","berge","berg","zeit","welt","weg","tag","nickerchen",
            "ausbildung","mikrofon","passwort","wort","platz","grund"]),
    ("fra", &["méchant","maléfique","diabolique","récent","meilleur","bon",
              "heureux","triste","malade","ennuyeux","horrible","incroyable",
              "amusant","pauvre","faux","pire","gentil","vilain"],
          &["lapin","photo","forme","montagne","temps","monde","chemin","jour",
            "sieste","éducation","mot","type","raison"]),
];

fn starts_any(w: &str, stems: &[&str]) -> bool {
    stems.iter().any(|s| w.starts_with(s))
}

for (lang, adj_stems, noun_stems) in ADJ {
    let raw = match *lang { "spa"=>PAIRS_SPA, "deu"=>PAIRS_DEU, _=>PAIRS_FRA };
    let mut pre = 0; let mut post = 0;
    let mut examples: Vec<String> = Vec::new();
    for line in raw.lines() {
        let Some((_, f)) = line.split_once("||") else { continue; };
        let toks = tokens(f);
        // every (adj,noun) pair in the sentence votes
        for (i,w) in toks.iter().enumerate() {
            if !starts_any(w, adj_stems) { continue; }
            for (j,n) in toks.iter().enumerate() {
                if i==j || !starts_any(n, noun_stems) { continue; }
                // skip if another adj sits between them (coordination)
                if (i+1..j.max(i+1)).any(|k| starts_any(&toks[k], adj_stems))
                    || (j+1..i.max(j+1)).any(|k| starts_any(&toks[k], adj_stems)) { continue; }
                if i < j { pre += 1; } else { post += 1; }
                if examples.len() < 8 {
                    examples.push(format!("    {} ... {}", toks.join(" "),
                        if i<j {"PRE"} else {"POST"}));
                }
            }
        }
    }
    println!("=== {} : adjective position ===", lang);
    println!("  pre-nominal: {}   post-nominal: {}", pre, post);
    for e in examples.iter().take(6) { println!("{}", e); }
}
```

```text
=== spa : adjective position ===
  pre-nominal: 1   post-nominal: 2
    era un conejo malo ... POST
    es una foto reciente ... POST
    estás en mejor forma que yo ... PRE
=== deu : adjective position ===
  pre-nominal: 1   post-nominal: 0
    das war ein böses kaninchen ... PRE
=== fra : adjective position ===
  pre-nominal: 1   post-nominal: 4
    c’était un méchant lapin ... PRE
    c’était un lapin maléfique ... POST
    c’était un lapin diabolique ... POST
    est-ce que c'est une photo récente ... POST
    est-ce une photo récente ... POST
```

## What the vote counts

The numbers confirm the textbook description — with a French twist:

- **German: uniformly pre-nominal.** `böses Kaninchen` — the adjective (with its
  case/number/gender ending glued on) always precedes. German adjectives are
  _inflected dependents_; position is fixed.
- **Spanish: post-nominal for quality, pre for comparison.** `un conejo malo`,
  `una foto reciente` — but `mejor forma` puts `mejor` _before_ the noun.
  Spanish comparative/superlative forms (`mejor`, `peor`, `mayor`) are
  grammaticalized enough to behave like English adjectives. Our stem list
  catches `mejor`/`peor` as adjectives, so they vote PRE — correctly reflecting
  a real rule, not noise.
- **French: genuinely split.** `un méchant lapin` (pre) vs
  `un lapin maléfique`/`un lapin diabolique` (post) — _in the same corpus, for
  the same English sentence_. French puts "BAGS" adjectives (Beauty, Age,
  Goodness, Size) before the noun and most others after. `méchant` and `vilain`
  pattern with BAGS; `maléfique` and `diabolique` are literary/quality
  adjectives that go after.

This is why a fixed "adjective position" feature fails cross-lingually: the same
syntactic slot is filled by different word classes in different languages. For
`linguae`, the lesson is feature-level — a bag-of-words model can't see position
at all, which is part of why word order has to be handled by sequence models (or
by char n-grams that accidentally encode local order).
