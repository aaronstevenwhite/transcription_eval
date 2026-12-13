# The example study

The [checks](../../../examples/asr/synthetic/asr_example/checks.qvr.md) and the simulations
use this study to fill `StudyData` in the evaluation chapters. The sections below give the
components of [the finite-state representation](machines.qvr.md) in the order used to
construct the study.

- The message and transcription alphabets
- The symbol classes over which the perception parameters are shared and the substitution classes
- The reading of each written symbol
- The token vocabulary and its counts
- The prior over messages used to interpret the references
- The recordings
- The resource limits for computing path sums

We use the trusted reference of each recording, which needs no separate declaration. We
can check each component by hand. The alphabet distinguishes two tones on each vowel,
allowing us to check the measures for changes in tone and quality.

## Alphabets

The message alphabet $\Sigma_\#$ (the object `Sigma`) has two vowel qualities, each with
a low and a high tone, two consonants, and the word boundary $\#$. The transcription
alphabet $\Gamma_\#$ uses the same tone marking and writes the velar consonant as *c*.
A transcription of a message containing this consonant can thus differ from the message
even when perception is accurate.

```qvr
import std.strings as S

export object Sigma : {a, "á", i, "í", b, k, "#"}
export object Gamma : {a, "á", i, "í", b, c, "#"}
```

## Classes of symbols and of substitutions

The perception component shares deletion and substitution probabilities among the symbols
of a class. It distributes a symbol's substitutions over the symbols that may replace it
in proportion to the share for each substitution class. Table 1 gives the study's three
symbol classes and four substitution classes.

| Class | Members |
| --- | --- |
| symbol class 0 | the vowels *a*, *á*, *i*, *í* |
| symbol class 1 | the consonants *b*, *k* |
| symbol class 2 | the word boundary $\#$ |
| substitution class 0 (tone) | a vowel for the vowel of the same quality and the other tone |
| substitution class 1 (quality) | a vowel for the vowel of the other quality and the same tone |
| substitution class 2 (both) | a vowel for the vowel of the other quality and the other tone |
| substitution class 3 (consonant) | a consonant for the other consonant |

We give each symbol of $\Sigma$ one row in the order of the alphabet. The row records the
symbol's class and the class of each substitution for it. We use $-1$ for substitutions
excluded by the component. The component excludes every substitution for the word boundary,
so its row is $-1$ throughout. The plate `Group` has one entry for each symbol class and
indexes the priors of the
[recognizer](recognizer.qvr.md).

```qvr
export object Group : FinSet 3

export define symbols() : (Int * Int[Sigma])[Sigma] !{} =
    let classes : Int[Sigma] = [0, 0, 0, 0, 1, 1, 2]
    let substitutions : Int[Sigma, Sigma] = [[-1, 0, 1, 2, -1, -1, -1], [0, -1, 2, 1, -1, -1, -1], [1, 2, -1, 0, -1, -1, -1], [2, 1, 0, -1, -1, -1, -1], [-1, -1, -1, -1, -1, 3, -1], [-1, -1, -1, -1, 3, -1, -1], [-1, -1, -1, -1, -1, -1, -1]]
    return for s : Sigma. (classes[s], substitutions[s])
```

## Reading

To obtain the reading of a transcription, we map each grapheme to the symbol of $\Sigma$
given in the table. The table has exactly one row per symbol of $\Gamma$, so this reading
is functional and unambiguous.

```qvr
export relation spelling [algebra=markov] from "../data/spelling.tsv"
    input Gamma
    output Sigma
    entries [words=(grapheme, phone)]
```

## Vocabulary

The vocabulary table lists each subword token with its count in the text used to estimate
the vocabulary. We read the table once with each token weighted by its count and once with
each token weighted by one, allowing the [preference](preference.qvr.md) to add a smoothing
constant to every count. Tokens with a high-tone vowel are rare in this text, and the
preference accounts for this skew in the recognizer's errors.

```qvr
export relation pieces [algebra=markov] from "../data/vocabulary.tsv"
    output Gamma
    entries [words=(piece), weight=count, reading=text]

export relation tokens [algebra=markov] from "../data/vocabulary.tsv"
    output Gamma
    entries [words=(piece), reading=text]
```

The counts come from 75 utterances, and we use a smoothing constant of one.

```qvr
export define utterances() : Real !{} =
    return 75.0

export define smoothing() : Real !{} =
    return 1.0
```

## The message prior

When the references are noisy, the posterior combines their evidence with a prior over
messages (see [the references chapter](references.qvr.md)). We define the prior and the
recognizer's preference separately for two reasons. First, the prior is a distribution
over messages, i.e. strings over $\Sigma_\#$ segmented into units of the language. The
preference is a distribution over transcriptions segmented into the recognizer's subword
tokens. Second, we keep the reference model independent of the system under evaluation.
A prior derived from the recognizer's preference would let its vocabulary determine
which messages the references support.

We estimate the prior as a smoothed unigram distribution over the units of the study's
48 intended messages. The table counts each word, the word boundary, and each single
symbol, which ensures positive prior probability for every message. We read this table
twice, as with the vocabulary, to apply the same smoothing.

```qvr
export relation units [algebra=markov] from "../data/message_units.tsv"
    output Sigma
    entries [words=(unit), weight=count, reading=text]

export relation unit_list [algebra=markov] from "../data/message_units.tsv"
    output Sigma
    entries [words=(unit), reading=text]

export define messages_counted() : Real !{} =
    return 48.0
```

## Recordings

The recordings file is a JSON array with one object per recording. Each object has two
fields, `reference` for the reference transcription and `recognized` for the
recognizer's transcription. Both are written over $\Gamma_\#$ with `#` between words.

The example file (`../data/recordings.json`) fixes one draw of 48 recordings under the
skewed vocabulary. Every chapter that fits or scores these recordings reads this file.
The [recovery simulation](../../asr_simulations/asr_simulations/recovery.qvr.md) draws new
transcriptions for the same messages. Recordings from a real recognizer use the same
format, and the fits infer the number of recordings from the data. For a different sample
size, update the `Fin 48` arguments of the [whole-study
summaries](../../asr_simulations/asr_simulations/configuration.qvr.md#study-inputs) to
match the file, then recompute the woven results in the chapters that read it.

## Resource limits

We use one set of limits for all path sums. These limits suffice for messages of up to
a few dozen symbols on the machines in this study. With a larger vocabulary or longer
messages, increase `states` and `work`.

```qvr
export define limits() : S.Limits !{} =
    return {states = 200000, work = 4000000, closure = 256}
```

## Checks

The token counts sum to 300 over 11 tokens, and the message-unit counts sum to 92 over
43 units. We also check that the reading maps the written velar consonant *c* to *k*.

```qvr
export define counted() : Real !{} =
    let lim <- limits()
    pieces.weight(pieces.any0, {}, lim)

export define listed() : Real !{} =
    let lim <- limits()
    tokens.weight(tokens.any0, {}, lim)

export define read_as(grapheme : String, phone : String) : Real !{} =
    let lim <- limits()
    spelling.weight(spelling.tape0(grapheme), spelling.tape1(phone), {}, lim)

export define units_counted() : Real !{} =
    let lim <- limits()
    units.weight(units.any0, {}, lim)

export define units_listed() : Real !{} =
    let lim <- limits()
    unit_list.weight(unit_list.any0, {}, lim)
```

```qvr example
expect counted() == 300.0 within 1e-9
expect listed() == 11.0 within 1e-9
expect read_as("c", "k") == 1.0 within 1e-12
expect read_as("c", "b") == 0.0 within 1e-12
expect units_counted() == 92.0 within 1e-9
expect units_listed() == 43.0 within 1e-9
```
