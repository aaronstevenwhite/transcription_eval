<!-- draft. open items:
     1. the estimation designs with several transcribers, missing references, and an
        adjudicated subset remain open. The references chapter implements the paired
        likelihood with separately calibrated channels.
 -->

# What the references identify

With one reference per recording and an unknown reference channel, different
message distributions and transcriber error rates can give the same distribution
over references. [The diagnostics chapter](../../transcription_eval/transcription_eval/diagnostics.qvr.md)
describes this identification problem. We ask how precisely we can estimate the
transcriber's perception rates from one reference per recording when we fix the
message prior to the one from the [example study](../../transcription_eval/transcription_eval/example_study.qvr.md).

## Design

We draw one reference transcription for each of the study's 48 messages from the reference
channel of [the references chapter](../../transcription_eval/transcription_eval/references.qvr.md), with the perception rates of
the simulations (insertion 0.10, deletion 0.10, substitution 0.15, and shares 0.5, 0.3, and 0.2
for changes of tone, of quality, and of both). For the variational fit, we marginalize the message under the fixed prior
to obtain the reference likelihood $\mathcal{L}_\text{ref}$.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
link StudyData = transcription_eval.example_study
import transcription_eval.machines as M
import transcription_eval.references as Ref

define transcribed(m : String, w : Ref.reference.Weights, lim : S.Limits) : String !{random} =
    let path <- Ref.reference.sample(Ref.reference.tape0(m), Ref.reference.any1, w, lim)
    let t <- Ref.reference.text1(path.tape1)
    return t

export define simulate_references(messages : String[Fin 48]) : String[Fin 48] !{random} =
    let w <- M.example_perception()
    let lim <- Study.limits()
    let ts <- traverse(messages, m -> transcribed(m, w, lim))
    return ts

object Out : Real 1

export define posterior_weights[c : Nat, k : Nat](insertion : Real, deletion : Real[Fin c], kept : Real[Fin c], shares : Real[Fin k]) : Ref.posterior.Weights !{} =
    let table <- Study.symbols()
    let inserted <- M.uniform(table)
    let p <- M.perception(table, insertion, inserted, deletion, (1.0 - deletion) * kept, shares)
    let q <- Ref.prior_weights()
    return {copy = p.copy, delete = p.delete, insert = p.insert, substitute = p.substitute, stop = p.stop, per_count = q.per_count, per_token = q.per_token, end = q.end}

define marginal(t : String, w : Ref.posterior.Weights, lim : S.Limits) : Real !{} =
    Ref.posterior.weight(Ref.posterior.any0, Ref.posterior.tape1(t), w, lim)

export program fit_reference[n : Nat](references : String[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- posterior_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let likelihoods <- traverse(references, t -> marginal(t, w, lim))
    let total = fold(likelihoods, 0.0, acc -> x -> acc + log(x))
    score likelihood = total
    return insertion
```

```qvr
experiment draw_references
    program simulate_references
    data messages <- "../data/messages.json"
    infer sample
    seed 21

experiment one_reference
    program fit_reference
    data references <- experiment draw_references
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

## Result

```{experiment} one_reference
:hash: 3167133b6c750f5019f2a6eb10a55bd027bdbf0150c6e4a01ff1c8c001fb5bf4
:program: 6b0dc0158ad8995c19dc402e90b42b86fdc30ccc5429f01d60cb19731b1da5f8
deletion: mean [0.1271, 0.187, 0.1923] sd [0.04415, 0.05396, 0.1365]
insertion: mean 0.08857 sd 0.03137
kept: mean [0.1818, 0.09614, 0.4858] sd [0.1546, 0.09181, 0.2996]
shares: mean [0.3071, 0.2703, 0.2039, 0.2187] sd [0.2245, 0.2024, 0.1765, 0.1753]
```

The first entry of each plate belongs to the vowels, the second to the
consonants, and the third to the word boundary. We consider two questions
about the fit. First, how well do we recover the rates of insertion and
deletion? The posterior mean of the insertion probability is 0.089
(standard deviation 0.031), close to the generating value of 0.10. The
corresponding estimates of deletion are 0.127 (0.044) for vowels and
0.187 (0.054) for consonants. The posterior mean for consonant deletion is about 1.6 posterior
standard deviations above its generating value.

Second, which substitutions can we distinguish? Averaging the product
of the probability of surviving deletion and `kept` over posterior draws
gives substitution probabilities of 0.158 (0.134) for vowels and 0.079
(0.077) for consonants. The generating probability is 0.15 for both.
Conditional on a vowel substitution, the [normalized
probabilities](../../../examples/asr/synthetic/asr_example/substitutions.qvr.md) of a change in
tone alone, quality alone, and both are 0.388 (0.251), 0.352 (0.247),
and 0.260 (0.213), respectively. Their posterior standard deviations
are close to the prior standard deviation of 0.236 for each probability.

With one reference for each of these 48 recordings, the fit thus leaves
considerable uncertainty about the kinds of vowel substitution, even
with the prior over messages fixed. This result describes posterior precision at one sample size.
The [identification question](../../transcription_eval/transcription_eval/diagnostics.qvr.md#what-the-references-identify)
asks whether two sets of parameters induce the same distribution over references.

A second transcriber, an adjudicated subset of the recordings, or both
may constrain which errors we attribute to each transcriber. The
[paired reference posterior](../../transcription_eval/transcription_eval/references.qvr.md#two-noisy-references)
implements the likelihood for two transcribers with separately calibrated
weights. To study joint estimation of those weights, we could vary which
recordings each transcriber hears and which messages are adjudicated.

<!-- compile: false, joint channel estimation design -->
```qvr
experiment two_references
    program fit_two_references
    data references <- experiment draw_two_references
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```
