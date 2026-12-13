<!-- draft. open items:
     1. the bootstrap over recordings or speakers is not written; each resample can be bound to
        its fit as the replicates of the recovery simulation are, but the resampling draw is
        not yet a program of the chapter. -->

# Error rates

We report error rates derived from the fitted perception component alongside raw rates
and quantify uncertainty in the fitted rates. We use the same reference-only posteriors
and scoring rule for every system we compare.

## Rates implied by the perception component

We index the error classes by $k$ (e.g. substitutions of one tone for another). For each
class, $d_k(\mathbf{m},\mathbf{r})$ counts errors that relate the intended message
$\mathbf{m}$ to the perceived message $\mathbf{r}$, and $n_k(\mathbf{m})$ counts the
opportunities for errors of that class in the intended message. We estimate the rate as
the expected number of errors per expected opportunity.

$$\widehat{R}_k = \frac{\sum_i \sum_{\mathbf{m}} q_i(\mathbf{m}) \sum_{\mathbf{r}} \text{perceive}_{\text{ASR},\widehat\theta}(\mathbf{r} \mid \mathbf{m})\, d_k(\mathbf{m}, \mathbf{r})}{\sum_i \sum_{\mathbf{m}} q_i(\mathbf{m})\, n_k(\mathbf{m})}$$

The rate depends on the perception component and the messages the references support.
We omit the recognizer's token preference and leave its transcription unobserved.

Two definitions of $d_k$ can yield different counts. First, we can take the expected
number of traversals of the arcs in class $k$ over all alignments of $\mathbf{m}$ with
$\mathbf{r}$. The expectation semiring computes this count exactly
[@eisner2002parameter]. Second, we can count edits in a minimum-cost alignment, which
requires sampling perceived messages and aligning each sample. The first count tends to
be larger since it includes alignments that use more edits than the minimum.

We use the expected traversal count. With the perceived message unobserved, the expected
traversals of the arcs of {qvr:ref}`perceived` (the reading followed by the perception
component) give the inner sum of the numerator for one message. QVR reports an expected
count for each relation weight, one per symbol for copies, deletions, and insertions and
one per pair of symbols for substitutions. Exactly one copy, deletion, or substitution
arc consumes each intended symbol. The expected number of these traversals for a symbol
thus equals the number of times it occurs in the message, which {qvr:ref}`intended`
computes from the same counts.

The study's table of classes gives masks over symbols for deletions and insertions and
over pairs of symbols for substitutions. For each class, we sum the expected counts and
opportunities selected by the mask. The same definitions thus apply to each study's own
table of classes.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
import transcription_eval.machines as M
import transcription_eval.recognizer as R

export record Tally {errors : Real, opportunities : Real}

export define members(symbols : (Int * Int[Study.Sigma])[Study.Sigma], c : Int) : Real[Study.Sigma] !{} =
    return map(symbols, r -> select(r[0] == c, 1.0, 0.0))

export define every(symbols : (Int * Int[Study.Sigma])[Study.Sigma]) : Real[Study.Sigma] !{} =
    return map(symbols, r -> 1.0)

export define changes[k : Nat](symbols : (Int * Int[Study.Sigma])[Study.Sigma], kinds : Real[Fin k]) : Real[Study.Sigma, Study.Sigma] !{} =
    return map(symbols, r -> map(r[1], p -> select(p >= 0, kinds[max(p, 0)], 0.0)))

export define intended(copy : Real[Study.Sigma], delete : Real[Study.Sigma], substitute : Real[Study.Sigma, Study.Sigma]) : Real[Study.Sigma] !{} =
    return copy + delete + map(substitute, row -> sum(row))

export define deletions(units : Real[Study.Sigma], copy : Real[Study.Sigma], delete : Real[Study.Sigma], substitute : Real[Study.Sigma, Study.Sigma]) : Tally !{} =
    let n <- intended(copy, delete, substitute)
    return {errors = sum(units * delete), opportunities = sum(units * n)}

export define insertions(units : Real[Study.Sigma], copy : Real[Study.Sigma], delete : Real[Study.Sigma], insert : Real[Study.Sigma], substitute : Real[Study.Sigma, Study.Sigma]) : Tally !{} =
    let n <- intended(copy, delete, substitute)
    return {errors = sum(units * insert), opportunities = sum(units * n)}

export define substitutions(mask : Real[Study.Sigma, Study.Sigma], copy : Real[Study.Sigma], delete : Real[Study.Sigma], substitute : Real[Study.Sigma, Study.Sigma]) : Tally !{} =
    let n <- intended(copy, delete, substitute)
    let exposed = map(mask, row -> select(sum(row) > 0.0, 1.0, 0.0))
    return {errors = sum(map(mask * substitute, row -> sum(row))), opportunities = sum(exposed * n)}
```

The opportunities for a substitution class are the occurrences of symbols with at least
one substitution in that class. For instance, the opportunities for a change of tone
include only symbols that can undergo a tone change.

## Tone and quality

For rates concerning a class of units (e.g. tone and quality in tone-bearing units), we
fix the alignment and the treatment of insertions and deletions before computing rates.
For each class, we report substitutions, losses, and insertions per intended unit.

We report substitutions conditional on survival only when explicitly requested. That
rate uses the expected number of surviving intended units as its denominator.

In the example study, the vowels are the tone-bearing units. The tone measure includes
substitutions that change tone alone and those that change both tone and quality. The
quality measure includes substitutions that change quality alone and those that change
both. Thus a substitution of *í* for *a* counts once toward each measure. Another study
can define its own measures from its table of classes.

```qvr
export record Measures {vowel_deletion : Tally, consonant_deletion : Tally, tone : Tally, quality : Tally, consonant_substitution : Tally, vowel_insertion : Tally, insertion : Tally}

export define measures(copy : Real[Study.Sigma], delete : Real[Study.Sigma], insert : Real[Study.Sigma], substitute : Real[Study.Sigma, Study.Sigma]) : Measures !{} =
    let table <- Study.symbols()
    let vowels <- members(table, 0)
    let consonants <- members(table, 1)
    let all <- every(table)
    let tonal <- changes(table, [1.0, 0.0, 1.0, 0.0])
    let qualitative <- changes(table, [0.0, 1.0, 1.0, 0.0])
    let consonantal <- changes(table, [0.0, 0.0, 0.0, 1.0])
    let vd <- deletions(vowels, copy, delete, substitute)
    let cd <- deletions(consonants, copy, delete, substitute)
    let tn <- substitutions(tonal, copy, delete, substitute)
    let ql <- substitutions(qualitative, copy, delete, substitute)
    let cs <- substitutions(consonantal, copy, delete, substitute)
    let vi <- insertions(vowels, copy, delete, insert, substitute)
    let ai <- insertions(all, copy, delete, insert, substitute)
    return {vowel_deletion = vd, consonant_deletion = cd, tone = tn, quality = ql, consonant_substitution = cs, vowel_insertion = vi, insertion = ai}

export relation perceived = compose(M.read, M.perceive)

export define implied(t : String, w : perceived.Weights, lim : S.Limits) : Measures !{} =
    let counts <- perceived.expected_counts(perceived.tape0(t), perceived.any1, w, lim)
    measures(counts.copy, counts.delete, counts.insert, counts.substitute)

export record Rates {vowel_deletion : Real, consonant_deletion : Real, tone : Real, quality : Real, consonant_substitution : Real, vowel_insertion : Real, insertion : Real}

export define rates(m : Measures) : Rates !{} =
    return {vowel_deletion = m.vowel_deletion.errors / m.vowel_deletion.opportunities, consonant_deletion = m.consonant_deletion.errors / m.consonant_deletion.opportunities, tone = m.tone.errors / m.tone.opportunities, quality = m.quality.errors / m.quality.opportunities, consonant_substitution = m.consonant_substitution.errors / m.consonant_substitution.opportunities, vowel_insertion = m.vowel_insertion.errors / m.vowel_insertion.opportunities, insertion = m.insertion.errors / m.insertion.opportunities}

export define listed(r : Rates) : Real[Fin 7] !{} =
    return [r.vowel_deletion, r.consonant_deletion, r.tone, r.quality, r.consonant_substitution, r.vowel_insertion, r.insertion]
```

We can check these rates by hand using the perception parameters of [the finite-state
representation](machines.qvr.md). We use 0.10 for insertion, 0.10 for deletion, 0.15 for
substitution, and shares of 0.5, 0.3, and 0.2 for changes of tone, of quality, and of
both. For the reference *ba*, the vowel *a* is deleted with probability 0.10 and
substituted with probability 0.15. Tone changes (to *á* or *í*) take shares $0.5 + 0.2$,
and quality changes (to *i* or *í*) take shares $0.3 + 0.2$, giving rates 0.105 and 0.075.

Insertions are possible before each of the two symbols and before the end. The number of
insertions at each position is geometric with mean $0.1 / 0.9$, giving $1/3$ insertions
in expectation, or $1/6$ per intended symbol. Four sevenths are vowels, yielding $4/21$
inserted vowels per intended vowel. The reference *bá#ci* has five symbols and six
insertion positions, giving $6/9 \cdot 1/5 = 2/15$ insertions per intended symbol. The
rates per vowel are unchanged. The [checks on both references](../../../examples/asr/synthetic/asr_example/checks.qvr.md#error-rates)
index the rates in the order of {qvr:ref}`listed`.

```qvr
export define example_rate(t : String, k : Int) : Real !{} =
    let w <- M.example_perception()
    let lim <- Study.limits()
    let m <- implied(t, w, lim)
    let r <- rates(m)
    let v <- listed(r)
    return v[k]
```

For a set of recordings, we sum the tallies before dividing. Each rate is thus a ratio
of expected totals, as in the definition of $\widehat{R}_k$.

```qvr
export define added[n : Nat](xs : Tally[Fin n]) : Tally !{} =
    return {errors = sum(map(xs, t -> t.errors)), opportunities = sum(map(xs, t -> t.opportunities))}

export define summed[n : Nat](ms : Measures[Fin n]) : Measures !{} =
    let vd <- added(map(ms, m -> m.vowel_deletion))
    let cd <- added(map(ms, m -> m.consonant_deletion))
    let tn <- added(map(ms, m -> m.tone))
    let ql <- added(map(ms, m -> m.quality))
    let cs <- added(map(ms, m -> m.consonant_substitution))
    let vi <- added(map(ms, m -> m.vowel_insertion))
    let ai <- added(map(ms, m -> m.insertion))
    return {vowel_deletion = vd, consonant_deletion = cd, tone = tn, quality = ql, consonant_substitution = cs, vowel_insertion = vi, insertion = ai}

export define implied_rates(recordings : R.Recording[Fin 48]) : Rates !{} =
    let w <- M.example_perception()
    let lim <- Study.limits()
    let ms <- traverse(recordings, r -> implied(r.reference, w, lim))
    let total <- summed(ms)
    rates(total)
```

## Raw rates

We report raw rates alongside the fitted rates. As in the standard evaluation, the raw
rates use a minimum-cost alignment under unit edit costs, applied here to the readings
of the reference and the recognizer's transcription. Comparing the rates shows how much
of the raw rate the model attributes to the token preference and the references.

We use the same transducer and tallies so that the raw and fitted rates share their error
classes and opportunities. Composing the reading and perception with the inverse reading
gives a machine from the reference to the recognizer's transcription. We set the weight
of a copy to one and the weight of every edit to the same small constant, then count the
edits along the best path. A substitution costs less than a deletion followed by an
insertion, as in standard edit distance. Among paths of equal cost, the search returns
the first it finds.

```qvr
export relation aligned = compose(perceived, invert(M.read))

export define unit_costs() : aligned.Weights !{} =
    let table <- Study.symbols()
    return {copy = map(table, r -> 1.0), delete = map(table, r -> 0.01), insert = map(table, r -> 0.01), substitute = map(table, r -> map(r[1], p -> 0.01)), stop = 1.0}

export define raw(r : R.Recording, w : aligned.Weights, lim : S.Limits) : Measures !{} =
    let path <- aligned.best(aligned.tape0(r.reference), aligned.tape1(r.recognized), w, lim)
    measures(path.counts.copy, path.counts.delete, path.counts.insert, path.counts.substitute)

export define raw_pair(reference : String, recognized : String) : Rates !{} =
    let w <- unit_costs()
    let lim <- Study.limits()
    let m <- raw({reference = reference, recognized = recognized}, w, lim)
    rates(m)

export define raw_rates(recordings : R.Recording[Fin 48]) : Rates !{} =
    let w <- unit_costs()
    let lim <- Study.limits()
    let ms <- traverse(recordings, r -> raw(r, w, lim))
    let total <- summed(ms)
    rates(total)
```

For instance, aligning the recognizer's *ba#ci* with the reference *bá#ci* gives exactly
one edit, a change of tone with two intended vowels.

```qvr
experiment raw_example
    link StudyData = transcription_eval.example_study
    program raw_pair
    fix reference = "bá#ci"
    fix recognized = "ba#ci"
    infer sample
    seed 1
```

```{experiment} raw_example
:hash: 4b38abd63b7f10d94b84bf818b6c0251ed330e9ad567be2cdd2cd053a887db96
:program: 44beabd561f33d88adb7604e11d248085d2495d77b835fe0055847a8db611f1d
value = {"consonant_deletion": 0.0, "consonant_substitution": 0.0, "insertion": 0.0, "quality": 0.0, "tone": 0.5, "vowel_deletion": 0.0, "vowel_insertion": 0.0}
```

For the example study, we compare the raw rates with those implied by the perception
component that generated the recordings, using the same references for both.

```qvr
experiment raw_study
    link StudyData = transcription_eval.example_study
    program raw_rates
    data recordings <- "../data/recordings.json"
    infer sample
    seed 1

experiment implied_study
    link StudyData = transcription_eval.example_study
    program implied_rates
    data recordings <- "../data/recordings.json"
    infer sample
    seed 1
```

```{experiment} raw_study
:hash: 0b67d604555f53681f7f5456fc0ee77083bc0b64e5a5e181774312e33c26ea7a
:program: 54526cdf331f912e7393224e4038ad7b11bf53a44bdda1a524f17c6822743521
:data: recordings@blake3:7ea0f4421c4e6cc4188a5778ca78a125d8d4b8e4adee8eaae4f86cc57ba1628f
value = {"consonant_deletion": 0.20930232558139536, "consonant_substitution": 0.05813953488372093, "insertion": 0.0, "quality": 0.031578947368421054, "tone": 0.07368421052631578, "vowel_deletion": 0.35789473684210527, "vowel_insertion": 0.0}
```

```{experiment} implied_study
:hash: bb1e6f533efedb401c75062d3316914a7bb0f553d4f1203609b0764fe046ecac
:program: 11b389d4f8ccc8fb2a01aa356bb19ff30fcf332fa34302512686b26a8a968d70
:data: recordings@blake3:7ea0f4421c4e6cc4188a5778ca78a125d8d4b8e4adee8eaae4f86cc57ba1628f
value = {"consonant_deletion": 0.10000000000000002, "consonant_substitution": 0.15000000000000005, "insertion": 0.13738368910782697, "quality": 0.07500000000000002, "tone": 0.10500000000000002, "vowel_deletion": 0.10000000000000002, "vowel_insertion": 0.16775271512113613}
```

The minimum-cost alignments give 34 deletions among the 95 intended vowels (0.358) and
18 among the 86 intended consonants (0.209). Both rates exceed the 0.10 implied by the
perception component. The alignments give an insertion rate of zero, compared with 0.137
per intended symbol under the perception component. A preference for short
transcriptions may account for part of these differences.

The alignments give seven changes of tone and three of quality, or 0.074 and 0.032 per
intended vowel, respectively. The perception component implies 0.105 and 0.075. Five
consonants are substituted (0.058 against 0.15). These comparisons depend on the
preference that [the recognizer's fit](recognizer.qvr.md) separates from perception and
on the edits assigned by the alignment.

## Uncertainty

There are two sources of uncertainty. First, the posterior over the perception
parameters induces a posterior over each rate. We report an interval from that
posterior conditional on the reference model.

To compute a rate, we extract the perception weights from the full recognizer fit.

```qvr
export define perceived_weights(w : R.trusted.Weights) : perceived.Weights !{} =
    return {copy = w.copy, delete = w.delete, insert = w.insert, substitute = w.substitute, stop = w.stop}
```

At each retained draw of the [recognizer fit](recognizer.qvr.md), we compute the rates
from the perception weights implied by that draw. We report the posterior mean and
standard deviation of each rate.

```qvr
object Out : Real 1

export define implied_by(r : R.Recording, w : perceived.Weights, lim : S.Limits) : Measures !{} =
    implied(r.reference, w, lim)

export define rate_list[n : Nat](ms : Measures[Fin n]) : Real[Fin 7] !{} =
    let total <- summed(ms)
    let rated <- rates(total)
    listed(rated)

export program fit_rates[n : Nat](recordings : R.Recording[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- R.recognizer_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let scores <- traverse(recordings, r -> R.scored(r, w, lim))
    let total = fold(scores, 0.0, acc -> s -> acc + weight_value(s))
    score likelihood = total
    let perception <- perceived_weights(w)
    let ms <- traverse(recordings, r -> implied_by(r, perception, lim))
    let rated <- rate_list(ms)
    report vowel_deletion = rated[0]
    report consonant_deletion = rated[1]
    report tone = rated[2]
    report quality = rated[3]
    report consonant_substitution = rated[4]
    report vowel_insertion = rated[5]
    report insertion_rate = rated[6]
    return insertion
```

```qvr
experiment rates_example
    link StudyData = transcription_eval.example_study
    program fit_rates
    data recordings <- "../data/recordings.json"
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

```{experiment} rates_example
:hash: 409b297d8fe0516421b8f14bfaf0962349d40944db965e1969a003ee755951c1
:program: 2d455b10abc888ee41c12a58b89ce68eed2ef27fa9d9b2c9f8e51b572db51940
:data: recordings@blake3:7ea0f4421c4e6cc4188a5778ca78a125d8d4b8e4adee8eaae4f86cc57ba1628f
consonant_deletion: mean 0.08022 sd 0.02088
consonant_substitution: mean 0.1347 sd 0.04442
deletion: mean [0.07043, 0.08022, 0.1368] sd [0.0166, 0.02088, 0.05095]
insertion: mean 0.08636 sd 0.08616
insertion_rate: mean 0.1332 sd 0.1796
kept: mean [0.1891, 0.1463, 0.4858] sd [0.07669, 0.0475, 0.2996]
quality: mean 0.09152 sd 0.04269
shares: mean [0.3775, 0.1181, 0.3142, 0.1901] sd [0.1183, 0.08787, 0.1387, 0.1236]
tone: mean 0.1499 sd 0.0659
vowel_deletion: mean 0.07043 sd 0.0166
vowel_insertion: mean 0.1627 sd 0.2193
```

The parameters have the same posterior as in the recognizer chapter because the fit and
seed are the same and the reports leave the likelihood unchanged. The generating rates
are 0.10 for both deletions, 0.105 for changes of tone, 0.075 for changes of quality,
0.15 for consonant substitutions, 0.137 for insertions, and 0.168 for vowel insertions
(the implied rates above).

Every posterior mean lies within about two posterior standard deviations of its
generating value. The mean farthest from its generating value is the vowel deletion
rate (0.070, standard deviation 0.017). Changes of tone and of quality are estimated
above their generating rates (0.15 and 0.092), within one standard deviation. The
insertion rates are weakly constrained by 48 recordings, with standard deviations of
0.18 and 0.22 that exceed their means. This mirrors the weak identification of the
insertion probability in the recognizer chapter. In each draw, the deletion rate equals
the corresponding deletion probability because the intended symbols in that class are
the opportunities for deletion.

Second, a bootstrap over recordings or speakers would account for uncertainty in the
reference model and sampling of recordings. For each resample, we would refit every
estimated component, including the reference channels when estimated. Each resample can
be bound to its fit using the approach of [the recovery
simulation](../../asr_simulations/asr_simulations/recovery.qvr.md). That would require a
separate program to draw the resamples.
