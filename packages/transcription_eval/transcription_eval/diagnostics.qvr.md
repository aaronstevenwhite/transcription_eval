<!-- draft. open items:
     1. the checks run at the generating values on the example recordings; at the fitted
        posterior they become reports of a fit, read on held-out recordings, which are not
        written.
     2. the paired reference example needs repeated held-out pairs for an assessment. -->

# Diagnostics

We consider four checks on the assumptions of the evaluation. First, we ask which
messages the recognizer can express. Second, we compare predicted and observed
confusions on held-out recordings. Third, we test whether the fixed preference is too
weak or too strong. Finally, we assess conditional independence of the references and
state the limits on what they identify.

## Support

An expressible message lies in the image of $\text{read}$ on transcriptions with positive
preference. The probability that the fitted perception component assigns to a message
outside this image is determined by the form of the model. We thus report the proportion
of its probability on expressible messages, averaged over the reference-only posteriors.

We form the image of the preference under the reading relation and take its support.
The resulting acceptor assigns weight one to each expressible message, including messages
with several tokenizations. We join it to the output of perception and leave that output
unobserved, yielding the probability of an expressible percept given one intended message.

In the example study, each symbol of the transcription alphabet is a token, and the reading
covers the message alphabet. Thus every perceived message has an expression, and the
support proportion is one. For a study with a more restricted vocabulary, we compute this
proportion for each message sampled from each reference posterior and average the results.
The candidate average returns `None` for an empty sample.

```qvr
import std.data as D
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
import transcription_eval.preference as Pref
import transcription_eval.machines as M
import transcription_eval.recognizer as R
import transcription_eval.measures as E

relation expressible = support(join(Pref.prefer, M.read, 0, 0))
relation expressible_perception = join(M.perceive, expressible, 1, 0, keep_shared=true)

export define support_for(message : String, p : M.perceive.Weights) : Real !{} =
    let lim <- Study.limits()
    let q <- Pref.study_preference()
    let w <- M.channel_weights(p.copy, p.delete, p.insert, p.substitute, p.stop, q)
    expressible_perception.weight(expressible_perception.tape0(message), expressible_perception.any1, w, lim)

export define support_across[n : Nat](messages : String[Fin n], p : M.perceive.Weights) : D.Option[Real] !{} =
    if length(messages) == 0 then
        return D.None
    else
        let rates <- traverse(messages, m -> support_for(m, p))
        return D.Some(sum(rates) / length(rates))

export define example_support(message : String) : Real !{} =
    let p <- M.example_perception()
    support_for(message, p)

experiment check_support
    link StudyData = transcription_eval.example_study
    program example_support
    fix message = "ba"
    infer sample
    seed 1
```

```{experiment} check_support
:hash: 08da21d3cd34db662eec2b013c0835483747cc0bb49a67603f196bf12b3f49c2
:program: 682d20135aeecf287491b57c29a209e0a594350949b801823aadf609fa782996
value = 1
```

## Held-out confusions

To check the fitted perception component, we compare predicted and observed counts for
each error class on recordings held out of the fit.

Both counts come from the same machine. For the prediction, we leave the recognizer's
transcription unobserved and compute the expected number of traversals of the arcs in the
class under the channel's distribution for the reference's message. For the observed count,
we condition on the recognizer's transcription and compute the expected traversals under
the posterior over alignments. If the model is correct, the two counts agree in expectation
over recordings. We apply the tallies of [the measures chapter](measures.qvr.md) to obtain
rates for the same classes. A minimum-cost alignment, as used for the raw rates, would
change which edits are counted as well as what is observed.

```qvr
export record Confusions {predicted : E.Measures, observed : E.Measures}

export define confusions(r : R.Recording, w : R.trusted.Weights, lim : S.Limits) : Confusions !{} =
    let free <- R.trusted.expected_counts(R.trusted.tape0(r.reference), R.trusted.any1, w, lim)
    let seen <- R.trusted.expected_counts(R.trusted.tape0(r.reference), R.trusted.tape1(r.recognized), w, lim)
    let predicted <- E.measures(free.copy, free.delete, free.insert, free.substitute)
    let observed <- E.measures(seen.copy, seen.delete, seen.insert, seen.substitute)
    return {predicted = predicted, observed = observed}

export record Comparison {predicted : E.Rates, observed : E.Rates}

export define confusion_check(recordings : R.Recording[Fin 48]) : Comparison !{} =
    let w <- M.example_channel()
    let lim <- Study.limits()
    let cs <- traverse(recordings, r -> confusions(r, w, lim))
    let p <- E.summed(map(cs, c -> c.predicted))
    let o <- E.summed(map(cs, c -> c.observed))
    let predicted <- E.rates(p)
    let observed <- E.rates(o)
    return {predicted = predicted, observed = observed}
```

We evaluate the check on the example study's recordings at the parameters used to draw them.

```qvr
experiment confusion_example
    link StudyData = transcription_eval.example_study
    program confusion_check
    data recordings <- "../data/recordings.json"
    infer sample
    seed 1
```

```{experiment} confusion_example
:hash: 4573241cf1fdde02fea4a66fe3c92968e76e75ebdf708bd0c778f41304910b9b
:program: f975acddcc28e3be141efef10229c178f7da9f238c1f21d35e80f8f1d097eba4
:data: recordings@blake3:7ea0f4421c4e6cc4188a5778ca78a125d8d4b8e4adee8eaae4f86cc57ba1628f
value = {"observed": {"consonant_deletion": 0.22653498795106428, "consonant_substitution": 0.09211672743028668, "insertion": 0.008224445747438544, "quality": 0.050464749903127055, "tone": 0.1093832262252729, "vowel_deletion": 0.317193704001568, "vowel_insertion": 0.011930546106831126}, "predicted": {"consonant_deletion": 0.3002962783530297, "consonant_substitution": 0.09174774788401774, "insertion": 0.013527018770345064, "quality": 0.04051746950664548, "tone": 0.07564115513545538, "vowel_deletion": 0.3992209602857102, "vowel_insertion": 0.013555060975553182}}
```

The predicted rates are rates in the recognizer's transcriptions under the channel with
its preference. At the generating values, the channel predicts that 40 per cent of vowels
and 30 per cent of consonants are missing from the transcriptions. The perception
component's rate for each is 10 per cent, as described in [the measures
chapter](measures.qvr.md). The higher rates under the full channel reflect the preference
for short transcriptions of frequent tokens.

The observed rates are close to the predicted rates for consonant substitutions (0.092
against 0.092) and vowel insertions (0.012 against 0.014). The observed rates are higher for
changes of tone (0.11 against 0.076) and of quality (0.050 against 0.041). They are lower
for insertions overall (0.008 against 0.014) and for deletions (0.32 against 0.40 for vowels,
0.23 against 0.30 for consonants). To assess whether these differences exceed the variation
between draws of 48 recordings, we need an interval for the predicted rates. The repeated
draws in [the simulations](../../asr_simulations/asr_simulations/index.qvr.md) provide that
interval for a given design.

## The fixed preference

Since the preference is fixed during the fit, we can assess it using the fitted model.
For each recording, we compute (i) the residual, the expected number of errors given the
recognizer's transcription minus the expected number with that transcription unobserved,
and (ii) the cost $-\log \text{prefer}^*$ of transcriptions read as the messages supported by
the references. Residuals that are stable across costs are consistent with the preference
accounting for the effect of the vocabulary. Residuals that increase with cost indicate
that the preference is too weak, and a decrease indicates that it is too strong.

We compute the residual by summing the two expected counts from the confusion check over
every class of edit and taking their difference. To compute the cost, we join the preference
with the reading and observe the message, yielding a sum of preference weights over every
transcription read as that message. We report the slope of the least-squares regression of
residual on cost and its standard error.

```qvr
export relation spoken = join(Pref.prefer, M.read, 0, 0, keep_shared=true)

export define edits[s : Nat](delete : Real[Fin s], insert : Real[Fin s], substitute : Real[Fin s, Fin s]) : Real !{} =
    return sum(delete) + sum(insert) + sum(map(substitute, row -> sum(row)))

export record Residual {residual : Real, cost : Real}

export define residual(r : R.Recording, w : R.trusted.Weights, q : Pref.Preference, lim : S.Limits) : Residual !{} =
    let free <- R.trusted.expected_counts(R.trusted.tape0(r.reference), R.trusted.any1, w, lim)
    let seen <- R.trusted.expected_counts(R.trusted.tape0(r.reference), R.trusted.tape1(r.recognized), w, lim)
    let expected <- edits(free.delete, free.insert, free.substitute)
    let observed <- edits(seen.delete, seen.insert, seen.substitute)
    let spelled <- M.read.best(M.read.tape0(r.reference), M.read.any1, {}, lim)
    let m <- M.read.text1(spelled.tape1)
    let prior <- spoken.weight(spoken.any0, spoken.tape1(m), q, lim)
    return {residual = observed - expected, cost = 0.0 - log(prior)}

export record Trend {slope : Real, standard_error : Real, residuals : Real}

export define trend[n : Nat](rs : Residual[Fin n]) : Trend !{} =
    let k = sum(map(rs, r -> 1.0))
    let mc = sum(map(rs, r -> r.cost)) / k
    let mr = sum(map(rs, r -> r.residual)) / k
    let spread = sum(map(rs, r -> (r.cost - mc) * (r.cost - mc)))
    let b = sum(map(rs, r -> (r.cost - mc) * (r.residual - mr))) / spread
    let unexplained = sum(map(rs, r -> (r.residual - mr - b * (r.cost - mc)) * (r.residual - mr - b * (r.cost - mc))))
    return {slope = b, standard_error = sqrt(unexplained / (k - 2.0) / spread), residuals = mr}

export define preference_check(recordings : R.Recording[Fin 48]) : Trend !{} =
    let w <- M.example_channel()
    let q <- Pref.study_preference()
    let lim <- Study.limits()
    let rs <- traverse(recordings, r -> residual(r, w, q, lim))
    trend(rs)
```

The field `residuals` gives the mean residual, which should be near zero when the model is
correct. We evaluate both quantities at the parameters used to draw the example recordings.

```qvr
experiment preference_example
    link StudyData = transcription_eval.example_study
    program preference_check
    data recordings <- "../data/recordings.json"
    infer sample
    seed 1
```

```{experiment} preference_example
:hash: d5ddcdc308490fe4b5368adea7d7a615206ba90ebe342f94b40cdb46bf1d8ac7
:program: 9c3a734abafc0ee0294cb69b03c95807554c7437a8c58dd789006aa86b4b1450
:data: recordings@blake3:7ea0f4421c4e6cc4188a5778ca78a125d8d4b8e4adee8eaae4f86cc57ba1628f
value = {"residuals": -0.2671267347216059, "slope": 0.01242906239743469, "standard_error": 0.04023288415768514}
```

The slope is 0.012 edits per unit of cost, with a standard error of 0.040. The estimate
provides no evidence of a trend, as expected when we use the preference that generated
the data. The mean residual is $-0.27$ edits per recording. This is consistent with the
shortfall of deletions in the confusion check, partly offset by the excess of changes of
tone. Assessing whether the mean is far from zero for 48 recordings requires the interval
from the simulations.

## Independence of the references

The reference-only posterior assumes that the references are independent given the message.
To check this assumption, we compare how often two transcribers deviate from the posterior's
most probable message at the same position with how often the fitted reference model predicts
they would. A reliable excess of shared deviations suggests that the references make
correlated errors.

One way to relax the assumption is to add a latent variable $z_i$ for the difficulty of
recording $i$, on which every transcriber's perception component depends. The transcriptions
are then assumed to be independent given both the message and $z_i$, and the posterior is
computed over the pair.

The [paired reference posterior](references.qvr.md#two-noisy-references) assigns separate
calibrated weights to the two channels. We align each transcription to the estimated
message so that the two alignments can identify a deviation at the same message symbol or
insertion gap. To generate predictive pairs, we draw messages from the posterior and
transcriptions from the fitted channels. We apply the same message inference and alignment
to each generated pair, thereby using both transcriptions to estimate its message before
counting shared deviations.

The [paired reference example](paired_diagnostic.qvr.md) compares one observed pair with
one predictive replicate, counting the gaps and message symbols that both alignments mark
as deviations.

## What the references identify

We distinguish fitting the reference model from identifying its parameters. First, with
one reference and an unknown channel, the distribution of messages and the transcriber's
errors are generally confounded. Second, with two unrestricted channels, the allocation of
disagreements between them is generally underdetermined. Finally, the identifying value
of three transcribers or of a connected pattern of overlap depends on whether the overlap
covers the distinctions whose error rates we estimate.

A transcriber with no overlap and no calibration data must borrow information through
assumptions that tie their parameters to those of other transcribers. An adjudicated subset
of recordings may serve as an anchor. By default, we calibrate the references independently
of the recognizer. Using the recognizer as an additional view would make that calibration
depend on the system under evaluation.

To assess identification for a particular study, we draw data from the model using the
study's actual pattern of overlap and ask whether we recover the parameters that generated
the data.
