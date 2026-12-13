# Conventions and errors

Can we distinguish a recognizer's writing convention from its errors of perception?
When the reading of a recognizer's transcriptions is unknown, [the
recognizer chapter](../../transcription_eval/transcription_eval/recognizer.qvr.md)
uses an explicit writing transducer. Restrictions on that transducer keep it
from absorbing arbitrary errors of recognition.

We test those restrictions on a convention in which the recognizer writes a
high-toned vowel as the corresponding low-toned vowel with a fixed probability,
a convention we call *tone dropping*. A dropped tone and a perceived change
from high to low produce the same transcription, so distinguishing them
depends on how the model constrains the two processes.

## Design

We represent the writing convention as a transducer from perceived messages
to messages as written. The transducer keeps each symbol, with the option of
replacing a vowel with the vowel of the same quality and the other tone. We
compose it between the perception component and the inverse of the reading.

$$\text{perceive}_\theta \circ \text{write}_\kappa \circ \text{read}^{-1}$$

We join the composition with the preference and normalize over transcriptions
to obtain the recognizer's channel, as in [the finite-state
representation](../../transcription_eval/transcription_eval/machines.qvr.md).

```qvr
import std.strings as S
import transcription_eval.study_contract
import transcription_eval.example_study as Study
link StudyData = transcription_eval.example_study
import transcription_eval.preference as Pref
import transcription_eval.machines as M
import transcription_eval.recognizer as R

export relation write [algebra=markov]
    input Study.Sigma
    output Study.Sigma
    state q
    initial q [weight=1.0]
    arc q -> q [labels=(a, a), weight=low_kept]
    arc q -> q [labels=(a, "á"), weight=raising]
    arc q -> q [labels=("á", "á"), weight=high_kept]
    arc q -> q [labels=("á", a), weight=lowering]
    arc q -> q [labels=(i, i), weight=low_kept]
    arc q -> q [labels=(i, "í"), weight=raising]
    arc q -> q [labels=("í", "í"), weight=high_kept]
    arc q -> q [labels=("í", i), weight=lowering]
    arc q -> q [labels=(b, b), weight=1.0]
    arc q -> q [labels=(k, k), weight=1.0]
    arc q -> q [labels=("#", "#"), weight=1.0]
    final q [weight=1.0]

relation heard_written = compose(compose(M.perceive, write), invert(M.read))
export relation channel_written = join(heard_written, Pref.prefer, 1, 0, keep_shared=true)
export relation trusted_written = compose(M.read, channel_written)
```

The convention has two parameters. Writing a perceived high-toned vowel with
a low tone has probability $\kappa_\downarrow$, and writing a perceived low-toned
vowel with a high tone has probability $\kappa_\uparrow$. Tone dropping sets
$\kappa_\downarrow = 0.3$ and $\kappa_\uparrow = 0$. The transducer writes the
other symbols as perceived.

```qvr
export define written_weights[c : Nat, k : Nat](insertion : Real, deletion : Real[Fin c], kept : Real[Fin c], shares : Real[Fin k], lowering : Real, raising : Real) : trusted_written.Weights !{} =
    let table <- Study.symbols()
    let inserted <- M.uniform(table)
    let p <- M.perception(table, insertion, inserted, deletion, (1.0 - deletion) * kept, shares)
    let q <- Pref.study_preference()
    return {copy = p.copy, delete = p.delete, insert = p.insert, substitute = p.substitute, stop = p.stop, low_kept = 1.0 - raising, raising = raising, high_kept = 1.0 - lowering, lowering = lowering, per_count = q.per_count, per_token = q.per_token, end = q.end}

export define written_truth() : trusted_written.Weights !{} =
    written_weights(0.1, [0.1, 0.1, 0.1], [0.15 / 0.9, 0.15 / 0.9, 0.0], [0.5, 0.3, 0.2, 1.0], 0.3, 0.0)

export define written_total(m : String) : Real !{} =
    let lim <- Study.limits()
    write.weight(write.tape0(m), write.any1, {low_kept = 1.0, raising = 0.0, high_kept = 0.7, lowering = 0.3}, lim)
```

For each perceived message, we check that the probabilities of its possible
written forms sum to one.

```qvr example
expect written_total("bá#kí") == 1.0 within 1e-12
```

We draw the 48 recordings from this channel at the perception rates of
[the simulation design](index.qvr.md) and fit the same recordings three ways.
First, we use the recognizer chapter's trusted-reference fit, which attributes
all tone changes to perception. We expect it to estimate a share of tone changes
above its generating value of 0.5.

Second, we let the writing convention lower tones, with
$\kappa_\downarrow \sim \text{Beta}(1, 1)$ and $\kappa_\uparrow = 0$. We expect
this fit to recover both $\kappa_\downarrow$ and the share of tone changes. The
perception component changes tone in both directions at one rate because high
and low vowels share a class of tone substitutions. The writing convention in
this fit changes tone in only one direction.

Third, we allow lowering and raising, with independent uniform priors. A
convention that allows both can mimic a symmetric change of tone, so we expect
the two sources of tone change to be confounded in this fit.

```qvr
define drawn(m : String, w : trusted_written.Weights, lim : S.Limits) : R.Recording !{random} =
    let spelled <- M.read.best(M.read.any0, M.read.tape1(m), {}, lim)
    let path <- channel_written.sample(channel_written.tape0(m), channel_written.any1, w, lim)
    let reference <- M.read.text0(spelled.tape0)
    let recognized <- channel_written.text1(path.tape1)
    return {reference = reference, recognized = recognized}

export define simulate_dropping(messages : String[Fin 48]) : R.Recording[Fin 48] !{random} =
    let w <- written_truth()
    let lim <- Study.limits()
    let rs <- traverse(messages, m -> drawn(m, w, lim))
    return rs

object Out : Real 1

define scored_written(r : R.Recording, w : trusted_written.Weights, lim : S.Limits) : LogWeight !{} =
    trusted_written.log_prob(trusted_written.tape0(r.reference), trusted_written.tape1(r.recognized), w, lim)

export program fit_lowering[n : Nat](recordings : R.Recording[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let lowering <- sample Beta(concentration1=1.0, concentration0=1.0)
    let w <- written_weights(insertion, deletion, kept, shares, lowering, 0.0)
    let lim <- Study.limits()
    let scores <- traverse(recordings, r -> scored_written(r, w, lim))
    let total = fold(scores, 0.0, acc -> s -> acc + weight_value(s))
    score likelihood = total
    return insertion

export program fit_both[n : Nat](recordings : R.Recording[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let lowering <- sample Beta(concentration1=1.0, concentration0=1.0)
    let raising <- sample Beta(concentration1=1.0, concentration0=1.0)
    let w <- written_weights(insertion, deletion, kept, shares, lowering, raising)
    let lim <- Study.limits()
    let scores <- traverse(recordings, r -> scored_written(r, w, lim))
    let total = fold(scores, 0.0, acc -> s -> acc + weight_value(s))
    score likelihood = total
    return insertion
```

```qvr
experiment draw_dropping
    program simulate_dropping
    data messages <- "../data/messages.json"
    infer sample
    seed 31

experiment ignoring_convention
    program R.fit_trusted
    data recordings <- experiment draw_dropping
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment lowering_only
    program fit_lowering
    data recordings <- experiment draw_dropping
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment lowering_and_raising
    program fit_both
    data recordings <- experiment draw_dropping
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

We test three limits of the design. First, to assess how much estimates vary
across draws, we draw ten further sets of recordings, as in [the recovery
chapter](recovery.qvr.md), and fit all three models to each set.

```qvr
define replicates_dropping(messages : String[Fin 48]) : R.Recording[Fin 10, Fin 48] !{random} =
    traverse([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], i -> simulate_dropping(messages))

export define replicate_of(draws : R.Recording[Fin 10, Fin 48], replicate : Int) : R.Recording[Fin 48] !{} =
    return draws[replicate]

experiment draw_dropping_replicates
    program replicates_dropping
    data messages <- "../data/messages.json"
    infer sample
    seed 32

experiment dropping_replicate
    program replicate_of
    data draws <- experiment draw_dropping_replicates
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer sample
    seed 1

experiment ignoring_replicates
    program R.fit_trusted
    data recordings <- experiment dropping_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment lowering_replicates
    program fit_lowering
    data recordings <- experiment dropping_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment both_replicates
    program fit_both
    data recordings <- experiment dropping_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

Second, the variational approximation fits each parameter's posterior
separately and may thus obscure a trade-off between $\kappa_\downarrow$ and the
share of tone changes. We use posterior sampling to fit the model that allows
only lowering to the first draw.

```qvr
experiment lowering_sampled
    program fit_lowering
    data recordings <- experiment draw_dropping
    infer nuts(warmup = 200, draws = 200, chains = 1)
    seed 5
```

Third, a perceived high-toned vowel provides an opportunity for lowering. We thus vary the
number of high-toned vowels in the intended messages. In `../data/messages_high.json`, we change
the tones of the same 48 messages so that 64 of the 95 vowels bear high tone, compared with
30 in the original design. We fit the same three models to this second set of messages.

```qvr
experiment draw_high
    program simulate_dropping
    data messages <- "../data/messages_high.json"
    infer sample
    seed 33

experiment ignoring_high
    program R.fit_trusted
    data recordings <- experiment draw_high
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment lowering_high
    program fit_lowering
    data recordings <- experiment draw_high
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment both_high
    program fit_both
    data recordings <- experiment draw_high
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

To assess variation across draws in this design, we draw ten further sets of
recordings and fit all three models to each set.

```qvr
experiment draw_high_replicates
    program replicates_dropping
    data messages <- "../data/messages_high.json"
    infer sample
    seed 34

experiment high_replicate
    program replicate_of
    data draws <- experiment draw_high_replicates
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer sample
    seed 1

experiment ignoring_high_replicates
    program R.fit_trusted
    data recordings <- experiment high_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment lowering_high_replicates
    program fit_lowering
    data recordings <- experiment high_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment both_high_replicates
    program fit_both
    data recordings <- experiment high_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

## Results

We estimate (i) how much tone lowering the fit attributes to perception when
it ignores the writing convention and (ii) whether restricting the convention
to lowering lets us recover the two sources of tone changes. The estimates use
draws from the simulations run with Quivers `6ffebc425` and ArcWeight
`9b0a42b`, which the experiment records below identify. The [example fit](../../../examples/asr/synthetic/asr_example/substitutions.qvr.md)
illustrates the calculation under the pinned Quivers 0.88.0 runtime.

We report both the probability of a change of tone alone given a vowel
substitution and the probability of a substitution per intended vowel. A vowel
substitution can change tone, quality, or both. Let $s_j$ be entry $j$ of
`shares`, counting from zero. The [perception
component](../../transcription_eval/transcription_eval/machines.qvr.md)
normalizes the weights over the substitutions available to the symbol, so the
probability of a change of tone alone given a vowel substitution is

$$p_T = \frac{s_0}{s_0+s_1+s_2}.$$

The fourth weight applies only to consonants. A change in both tone and
quality also counts toward the [tone error rate](../../transcription_eval/transcription_eval/measures.qvr.md),
whose numerator thus includes substitutions of both kinds.

`kept[0]` gives the probability of substituting a vowel given that it
survives deletion. The probability of a substitution per intended vowel is
$(1-\delta_0)\,\text{kept}[0]$, where $\delta_0$ is `deletion[0]`. We
compute both quantities at each posterior draw and then average over the
draws. The generating values are 0.50 for $p_T$, 0.15 for substitution,
0.10 for deletion, 0.30 for lowering, and zero for raising.

### The original set of messages

For the first set of 48 recordings, the posterior mean of $p_T$ is 0.589
when we ignore the convention, 0.339 when we allow only lowering, and 0.321
when we allow both lowering and raising. The corresponding probabilities
of a vowel substitution are 0.234, 0.108, and 0.110. Thus ignoring the
convention inflates both estimates on this draw, while allowing for it
places both below their generating values.

```{experiment} ignoring_convention
:hash: 23e2584412c82f1d336ec148c7c911fcf5326f1903560d8da487848120a4250c
:program: 15820ed924eda73502c57aa4e003971c121ce05404cabf0f298a97fde0751129
deletion: mean [0.08417, 0.154, 0.1173] sd [0.01804, 0.03248, 0.04554]
insertion: mean 0.1585 sd 0.1077
kept: mean [0.2555, 0.05868, 0.4858] sd [0.0903, 0.03983, 0.2996]
shares: mean [0.4785, 0.1994, 0.1379, 0.1842] sd [0.1297, 0.1143, 0.101, 0.1074]
```

```{experiment} lowering_only
:hash: eaad585b0667ce640205c09d7c68c0da4efcbcf4551ba3792d4dc5dfa9aed5e6
:program: 1018ab0707ed98b83bf7d62807c39d9710b31576dc7f1b450b98ebd9a7683189
deletion: mean [0.1228, 0.1738, 0.1038] sd [0.0248, 0.04704, 0.04614]
insertion: mean 0.1541 sd 0.1062
kept: mean [0.1232, 0.07717, 0.5703] sd [0.05878, 0.0487, 0.3105]
lowering: mean 0.2578 sd 0.1426
shares: mean [0.2409, 0.2484, 0.2357, 0.2749] sd [0.1731, 0.1884, 0.1844, 0.1807]
```

```{experiment} lowering_and_raising
:hash: ce8e079e42c96ef6f34533cad02f2e0bbe8b7d9a72f5b533eb4b2c3af906c1ae
:program: 31b3b9cf574a12388f067412a23b2c62769755b654ba14a630b2c03cb6c3eaa0
deletion: mean [0.1026, 0.1513, 0.1067] sd [0.021, 0.02369, 0.04436]
insertion: mean 0.1542 sd 0.106
kept: mean [0.1229, 0.07405, 0.4587] sd [0.04881, 0.0529, 0.2828]
lowering: mean 0.2719 sd 0.1091
raising: mean 0.115 sd 0.09524
shares: mean [0.2206, 0.2456, 0.2466, 0.2873] sd [0.1325, 0.1624, 0.187, 0.209]
```

We next fit the three models to each of ten further sets of 48 recordings.
Table 1 gives the mean of the ten posterior means, with their standard
deviation across replicates in parentheses.

| Fit | Tone alone given substitution | Vowel substitution | Vowel deletion | Lowering | Raising |
| --- | --- | --- | --- | --- | --- |
| Ignoring the convention | 0.682 (0.106) | 0.295 (0.052) | 0.074 (0.013) | — | — |
| Lowering only | 0.385 (0.071) | 0.109 (0.045) | 0.116 (0.027) | 0.418 (0.157) | Fixed at 0 |
| Lowering and raising | 0.372 (0.068) | 0.111 (0.045) | 0.101 (0.024) | 0.458 (0.179) | 0.128 (0.025) |

The posterior mean of $p_T$ exceeds 0.50 in all ten fits that ignore the
convention (range 0.515 to 0.838). When we allow only lowering, the mean
falls below 0.50 in every replicate (0.289 to 0.491), and the estimated
probability of lowering averages 0.418. Across the ten replicates, the fit thus
overestimates the probability of lowering and underestimates the proportion
of vowel substitutions that change tone alone. Allowing raising as well yields a similar
estimate of $p_T$ and assigns a mean probability of 0.128 to raising, which
never occurs in the generating channel.

```{experiment} ignoring_replicates
:hash: 8df377dc0ca2a31954ba17291c094655619b735ff3b01af2e38a64b0fd5cf746
:program: 15820ed924eda73502c57aa4e003971c121ce05404cabf0f298a97fde0751129
[replicate=0] deletion: mean [0.0796, 0.1212, 0.1591] sd [0.01662, 0.02711, 0.05717]
[replicate=0] insertion: mean 0.08117 sd 0.08465
[replicate=0] kept: mean [0.354, 0.1725, 0.4858] sd [0.09241, 0.05515, 0.2996]
[replicate=0] shares: mean [0.4851, 0.1514, 0.191, 0.1725] sd [0.1042, 0.0834, 0.1017, 0.09673]
[replicate=1] deletion: mean [0.07478, 0.1128, 0.05832] sd [0.01574, 0.026, 0.0282]
[replicate=1] insertion: mean 0.08111 sd 0.08303
[replicate=1] kept: mean [0.4358, 0.1373, 0.4858] sd [0.0934, 0.0475, 0.2996]
[replicate=1] shares: mean [0.5759, 0.1346, 0.12, 0.1695] sd [0.09977, 0.07475, 0.07398, 0.08053]
[replicate=2] deletion: mean [0.07366, 0.1125, 0.1183] sd [0.01623, 0.02602, 0.04582]
[replicate=2] insertion: mean 0.1486 sd 0.105
[replicate=2] kept: mean [0.2391, 0.2417, 0.4858] sd [0.08578, 0.06002, 0.2996]
[replicate=2] shares: mean [0.4483, 0.09057, 0.2783, 0.1828] sd [0.1169, 0.07048, 0.1262, 0.1149]
[replicate=3] deletion: mean [0.05347, 0.1929, 0.1618] sd [0.01216, 0.03931, 0.05844]
[replicate=3] insertion: mean 0.2842 sd 0.1329
[replicate=3] kept: mean [0.2938, 0.1934, 0.4858] sd [0.09115, 0.06282, 0.2996]
[replicate=3] shares: mean [0.6554, 0.08936, 0.07907, 0.1761] sd [0.1142, 0.07635, 0.06852, 0.09048]
[replicate=4] deletion: mean [0.06825, 0.09903, 0.2211] sd [0.01582, 0.02457, 0.07441]
[replicate=4] insertion: mean 0.2108 sd 0.1177
[replicate=4] kept: mean [0.2832, 0.1636, 0.4858] sd [0.09093, 0.05203, 0.2996]
[replicate=4] shares: mean [0.5678, 0.1633, 0.09184, 0.177] sd [0.1162, 0.09835, 0.07505, 0.09265]
[replicate=5] deletion: mean [0.1015, 0.08902, 0.1003] sd [0.02021, 0.02165, 0.04058]
[replicate=5] insertion: mean 0.07457 sd 0.07757
[replicate=5] kept: mean [0.3478, 0.2015, 0.4858] sd [0.09572, 0.05461, 0.2996]
[replicate=5] shares: mean [0.6922, 0.08906, 0.0447, 0.174] sd [0.1083, 0.07497, 0.0481, 0.08562]
[replicate=6] deletion: mean [0.0715, 0.09272, 0.1199] sd [0.01633, 0.02312, 0.04659]
[replicate=6] insertion: mean 0.2823 sd 0.134
[replicate=6] kept: mean [0.3428, 0.226, 0.4858] sd [0.08823, 0.05426, 0.2996]
[replicate=6] shares: mean [0.4231, 0.285, 0.1168, 0.1751] sd [0.1062, 0.1147, 0.08365, 0.09404]
[replicate=7] deletion: mean [0.07035, 0.1283, 0.1843] sd [0.01613, 0.02943, 0.06443]
[replicate=7] insertion: mean 0.1871 sd 0.1076
[replicate=7] kept: mean [0.2466, 0.07214, 0.4858] sd [0.08789, 0.03872, 0.2996]
[replicate=7] shares: mean [0.623, 0.1393, 0.05694, 0.1808] sd [0.1237, 0.09959, 0.06026, 0.09621]
[replicate=8] deletion: mean [0.08784, 0.09767, 0.1013] sd [0.01888, 0.02374, 0.04105]
[replicate=8] insertion: mean 0.2083 sd 0.1176
[replicate=8] kept: mean [0.3298, 0.181, 0.4858] sd [0.09174, 0.05159, 0.2996]
[replicate=8] shares: mean [0.5281, 0.2067, 0.08808, 0.1771] sd [0.1152, 0.1072, 0.07321, 0.09288]
[replicate=9] deletion: mean [0.06271, 0.1075, 0.2164] sd [0.0146, 0.02623, 0.07285]
[replicate=9] insertion: mean 0.1462 sd 0.1016
[replicate=9] kept: mean [0.3216, 0.1126, 0.4858] sd [0.0925, 0.04552, 0.2996]
[replicate=9] shares: mean [0.607, 0.1353, 0.08506, 0.1727] sd [0.1088, 0.08466, 0.06918, 0.08645]
```

```{experiment} lowering_replicates
:hash: 805c565b1775bc4d69c0b92bdf6e8c8e9052ebfc6b43e78ccceb471d92bfd593
:program: 1018ab0707ed98b83bf7d62807c39d9710b31576dc7f1b450b98ebd9a7683189
[replicate=0] deletion: mean [0.126, 0.1365, 0.1443] sd [0.02527, 0.03982, 0.05796]
[replicate=0] insertion: mean 0.08244 sd 0.08736
[replicate=0] kept: mean [0.1795, 0.1956, 0.5703] sd [0.06448, 0.06333, 0.3105]
[replicate=0] lowering: mean 0.453 sd 0.2125
[replicate=0] shares: mean [0.2213, 0.2047, 0.3019, 0.2721] sd [0.1539, 0.1735, 0.2011, 0.1839]
[replicate=1] deletion: mean [0.1312, 0.1261, 0.04824] sd [0.02648, 0.038, 0.02761]
[replicate=1] insertion: mean 0.0786 sd 0.08341
[replicate=1] kept: mean [0.1707, 0.1603, 0.5703] sd [0.07074, 0.056, 0.3105]
[replicate=1] lowering: mean 0.7124 sd 0.2566
[replicate=1] shares: mean [0.28, 0.2012, 0.2498, 0.269] sd [0.1707, 0.173, 0.1882, 0.1794]
[replicate=2] deletion: mean [0.1043, 0.1264, 0.1047] sd [0.02152, 0.03833, 0.04627]
[replicate=2] insertion: mean 0.1465 sd 0.1042
[replicate=2] kept: mean [0.122, 0.2679, 0.5703] sd [0.05319, 0.06922, 0.3105]
[replicate=2] lowering: mean 0.2457 sd 0.1437
[replicate=2] shares: mean [0.2124, 0.1228, 0.4076, 0.2572] sd [0.1551, 0.1246, 0.2076, 0.181]
[replicate=3] deletion: mean [0.07906, 0.2132, 0.1466] sd [0.01714, 0.0548, 0.0594]
[replicate=3] insertion: mean 0.2543 sd 0.1223
[replicate=3] kept: mean [0.07173, 0.2209, 0.5703] sd [0.05338, 0.07491, 0.3105]
[replicate=3] lowering: mean 0.3216 sd 0.1419
[replicate=3] shares: mean [0.3463, 0.1443, 0.2508, 0.2585] sd [0.2086, 0.1433, 0.1889, 0.1783]
[replicate=4] deletion: mean [0.09934, 0.1112, 0.2057] sd [0.02164, 0.03636, 0.07672]
[replicate=4] insertion: mean 0.1969 sd 0.1122
[replicate=4] kept: mean [0.1055, 0.1822, 0.5703] sd [0.0546, 0.05948, 0.3105]
[replicate=4] lowering: mean 0.3172 sd 0.1527
[replicate=4] shares: mean [0.275, 0.2359, 0.2155, 0.2737] sd [0.1822, 0.1852, 0.1781, 0.1791]
[replicate=5] deletion: mean [0.1724, 0.09965, 0.0871] sd [0.0318, 0.03209, 0.04034]
[replicate=5] insertion: mean 0.07271 sd 0.07622
[replicate=5] kept: mean [0.06572, 0.2253, 0.5703] sd [0.05568, 0.06301, 0.3105]
[replicate=5] lowering: mean 0.6453 sd 0.258
[replicate=5] shares: mean [0.3603, 0.1659, 0.2087, 0.265] sd [0.215, 0.1607, 0.1796, 0.1804]
[replicate=6] deletion: mean [0.1028, 0.105, 0.1058] sd [0.02235, 0.03499, 0.04691]
[replicate=6] insertion: mean 0.2572 sd 0.124
[replicate=6] kept: mean [0.2095, 0.2486, 0.5703] sd [0.06549, 0.06299, 0.3105]
[replicate=6] lowering: mean 0.2878 sd 0.1447
[replicate=6] shares: mean [0.2043, 0.347, 0.178, 0.2707] sd [0.1418, 0.1988, 0.1577, 0.1699]
[replicate=7] deletion: mean [0.1037, 0.1435, 0.1686] sd [0.02215, 0.0428, 0.06559]
[replicate=7] insertion: mean 0.183 sd 0.1039
[replicate=7] kept: mean [0.06533, 0.08862, 0.5703] sd [0.04769, 0.04597, 0.3105]
[replicate=7] lowering: mean 0.3075 sd 0.1557
[replicate=7] shares: mean [0.3227, 0.2114, 0.195, 0.271] sd [0.2068, 0.18, 0.1734, 0.1802]
[replicate=8] deletion: mean [0.1409, 0.1098, 0.08822] sd [0.02832, 0.03518, 0.04117]
[replicate=8] insertion: mean 0.1896 sd 0.1083
[replicate=8] kept: mean [0.1438, 0.2014, 0.5703] sd [0.06506, 0.05966, 0.3105]
[replicate=8] lowering: mean 0.4697 sd 0.2217
[replicate=8] shares: mean [0.2585, 0.2472, 0.2169, 0.2774] sd [0.1763, 0.1907, 0.1802, 0.1817]
[replicate=9] deletion: mean [0.09578, 0.1202, 0.2007] sd [0.02119, 0.03832, 0.07456]
[replicate=9] insertion: mean 0.141 sd 0.09993
[replicate=9] kept: mean [0.1067, 0.1306, 0.5703] sd [0.05556, 0.05261, 0.3105]
[replicate=9] lowering: mean 0.4202 sd 0.1882
[replicate=9] shares: mean [0.2893, 0.2146, 0.2235, 0.2726] sd [0.1865, 0.1794, 0.1823, 0.1806]
```

```{experiment} both_replicates
:hash: 0db61f973cc08129e40c68a2c4a405d48331a708dde84715145ab96437fcb771
:program: 31b3b9cf574a12388f067412a23b2c62769755b654ba14a630b2c03cb6c3eaa0
[replicate=0] deletion: mean [0.108, 0.1214, 0.1443] sd [0.0217, 0.02022, 0.05606]
[replicate=0] insertion: mean 0.07352 sd 0.08169
[replicate=0] kept: mean [0.1764, 0.203, 0.4587] sd [0.05346, 0.06129, 0.2828]
[replicate=0] lowering: mean 0.4962 sd 0.1476
[replicate=0] raising: mean 0.1185 sd 0.09969
[replicate=0] shares: mean [0.2125, 0.1924, 0.3083, 0.2868] sd [0.116, 0.1488, 0.2016, 0.2126]
[replicate=1] deletion: mean [0.1154, 0.1149, 0.05214] sd [0.02378, 0.01971, 0.02614]
[replicate=1] insertion: mean 0.06818 sd 0.07414
[replicate=1] kept: mean [0.1751, 0.1645, 0.4587] sd [0.05759, 0.05504, 0.2828]
[replicate=1] lowering: mean 0.7959 sd 0.1366
[replicate=1] raising: mean 0.1393 sd 0.1175
[replicate=1] shares: mean [0.281, 0.1901, 0.2508, 0.2781] sd [0.1296, 0.1466, 0.1819, 0.2008]
[replicate=2] deletion: mean [0.09137, 0.1126, 0.1073] sd [0.0194, 0.01959, 0.04452]
[replicate=2] insertion: mean 0.1409 sd 0.1023
[replicate=2] kept: mean [0.1225, 0.2824, 0.4587] sd [0.04469, 0.06496, 0.2828]
[replicate=2] lowering: mean 0.2518 sd 0.108
[replicate=2] raising: mean 0.08311 sd 0.07329
[replicate=2] shares: mean [0.1987, 0.1088, 0.4122, 0.2803] sd [0.1191, 0.1003, 0.2105, 0.2132]
[replicate=3] deletion: mean [0.06631, 0.1903, 0.1469] sd [0.01486, 0.02815, 0.05756]
[replicate=3] insertion: mean 0.2768 sd 0.1235
[replicate=3] kept: mean [0.06906, 0.227, 0.4587] sd [0.04004, 0.07253, 0.2828]
[replicate=3] lowering: mean 0.3595 sd 0.1059
[replicate=3] raising: mean 0.1838 sd 0.119
[replicate=3] shares: mean [0.3088, 0.1585, 0.2471, 0.2857] sd [0.163, 0.134, 0.1865, 0.2083]
[replicate=4] deletion: mean [0.08757, 0.1016, 0.1997] sd [0.01947, 0.01893, 0.07481]
[replicate=4] insertion: mean 0.2002 sd 0.1116
[replicate=4] kept: mean [0.106, 0.1909, 0.4587] sd [0.0439, 0.05849, 0.2828]
[replicate=4] lowering: mean 0.3447 sd 0.1125
[replicate=4] raising: mean 0.1327 sd 0.104
[replicate=4] shares: mean [0.25, 0.236, 0.2291, 0.2849] sd [0.1384, 0.1605, 0.1803, 0.2057]
[replicate=5] deletion: mean [0.1521, 0.09031, 0.09088] sd [0.02871, 0.01642, 0.03891]
[replicate=5] insertion: mean 0.06581 sd 0.07224
[replicate=5] kept: mean [0.06549, 0.2373, 0.4587] sd [0.04219, 0.06081, 0.2828]
[replicate=5] lowering: mean 0.7181 sd 0.1493
[replicate=5] raising: mean 0.1239 sd 0.1022
[replicate=5] shares: mean [0.3401, 0.1597, 0.2162, 0.284] sd [0.1671, 0.1356, 0.1761, 0.2043]
[replicate=6] deletion: mean [0.08911, 0.09535, 0.1087] sd [0.01964, 0.01813, 0.04526]
[replicate=6] insertion: mean 0.2657 sd 0.1231
[replicate=6] kept: mean [0.2053, 0.2615, 0.4587] sd [0.05533, 0.05992, 0.2828]
[replicate=6] lowering: mean 0.3056 sd 0.1088
[replicate=6] raising: mean 0.1296 sd 0.1023
[replicate=6] shares: mean [0.1896, 0.3396, 0.1941, 0.2766] sd [0.1079, 0.176, 0.1654, 0.1981]
[replicate=7] deletion: mean [0.09163, 0.1296, 0.167] sd [0.0199, 0.02202, 0.06383]
[replicate=7] insertion: mean 0.189 sd 0.1051
[replicate=7] kept: mean [0.06292, 0.08641, 0.4587] sd [0.0364, 0.04807, 0.2828]
[replicate=7] lowering: mean 0.3366 sd 0.1138
[replicate=7] raising: mean 0.1208 sd 0.09583
[replicate=7] shares: mean [0.291, 0.2142, 0.208, 0.2868] sd [0.1596, 0.1558, 0.1752, 0.2066]
[replicate=8] deletion: mean [0.1233, 0.09938, 0.0919] sd [0.02498, 0.01809, 0.03959]
[replicate=8] insertion: mean 0.1907 sd 0.1064
[replicate=8] kept: mean [0.1426, 0.211, 0.4587] sd [0.05129, 0.05808, 0.2828]
[replicate=8] lowering: mean 0.5169 sd 0.1498
[replicate=8] raising: mean 0.1116 sd 0.0962
[replicate=8] shares: mean [0.2365, 0.2478, 0.231, 0.2847] sd [0.1302, 0.1658, 0.1814, 0.2063]
[replicate=9] deletion: mean [0.08515, 0.1102, 0.1956] sd [0.01924, 0.02003, 0.07286]
[replicate=9] insertion: mean 0.1369 sd 0.09683
[replicate=9] kept: mean [0.1073, 0.1326, 0.4587] sd [0.04458, 0.05297, 0.2828]
[replicate=9] lowering: mean 0.4585 sd 0.1307
[replicate=9] raising: mean 0.136 sd 0.1073
[replicate=9] shares: mean [0.266, 0.2129, 0.2367, 0.2844] sd [0.1398, 0.1543, 0.1819, 0.2053]
```

To assess whether the variational approximation obscures a trade-off between
the two sources of tone changes, we also fit the model with lowering alone to
the first set of recordings. We draw 200 samples from a single chain after
200 warmup iterations. The posterior
means of $p_T$ and $\kappa_\downarrow$ are 0.371 and 0.284, respectively,
compared with 0.339 and 0.258 under the variational approximation. Their
sample correlation is $-0.094$. Since this comparison uses one set of
recordings, it leaves open how much the approximation contributes to the
bias across replicates.

```{experiment} lowering_sampled
:hash: 91a5f923189194230200121341fba39475bec90566b260c5b01b890ea740dffb
:program: 1018ab0707ed98b83bf7d62807c39d9710b31576dc7f1b450b98ebd9a7683189
deletion: mean [0.1165, 0.149, 0.09663] sd [0.02743, 0.03406, 0.03559]
insertion: mean 0.1238 sd 0.09371
kept: mean [0.1691, 0.06782, 0.5123] sd [0.08341, 0.03576, 0.297]
lowering: mean 0.2836 sd 0.1429
shares: mean [0.2659, 0.2935, 0.1571, 0.2834] sd [0.1689, 0.1772, 0.1435, 0.2154]
```

### Increasing the number of high-toned vowels

In the first draw with 64 high-toned vowels, allowing only lowering gives
a posterior mean of 0.474 for $p_T$, close to its generating value. But
the estimated probability of lowering is 0.609, about twice its generating
value. Allowing raising as well gives nearly the same estimate of $p_T$
(0.477) and raises the estimate of lowering to 0.676.

```{experiment} ignoring_high
:hash: a3c3416928dc987c527a1748b070f6b9b1ab510d3e30a4c72965040556a3552e
:program: 15820ed924eda73502c57aa4e003971c121ce05404cabf0f298a97fde0751129
deletion: mean [0.06696, 0.1415, 0.1901] sd [0.01502, 0.03143, 0.0663]
insertion: mean 0.343 sd 0.1418
kept: mean [0.5192, 0.1375, 0.4858] sd [0.1071, 0.05184, 0.2996]
shares: mean [0.681, 0.0653, 0.07235, 0.1814] sd [0.08401, 0.05411, 0.04849, 0.06964]
```

```{experiment} lowering_high
:hash: 5d3612b981193f655c065816387190c7f0b4069f39b2b6886f297f9d0c690920
:program: 1018ab0707ed98b83bf7d62807c39d9710b31576dc7f1b450b98ebd9a7683189
deletion: mean [0.1104, 0.1576, 0.1727] sd [0.02334, 0.04531, 0.06733]
insertion: mean 0.2868 sd 0.1223
kept: mean [0.1025, 0.1598, 0.5703] sd [0.06627, 0.06183, 0.3105]
lowering: mean 0.6085 sd 0.1798
shares: mean [0.3456, 0.169, 0.2224, 0.263] sd [0.1985, 0.1601, 0.1815, 0.1776]
```

```{experiment} both_high
:hash: d151dfbdd7a19c0d1e2a97cd3d0b2c525c591eed7ab53e49299319f3c75571ed
:program: 31b3b9cf574a12388f067412a23b2c62769755b654ba14a630b2c03cb6c3eaa0
deletion: mean [0.0958, 0.1439, 0.1712] sd [0.02045, 0.02311, 0.06563]
insertion: mean 0.3129 sd 0.1233
kept: mean [0.1181, 0.1626, 0.4587] sd [0.05544, 0.06166, 0.2828]
lowering: mean 0.6758 sd 0.1075
raising: mean 0.2458 sd 0.1764
shares: mean [0.3338, 0.1624, 0.2237, 0.2801] sd [0.152, 0.1345, 0.1741, 0.199]
```

Table 2 gives the corresponding estimates across ten further draws, with
the same conventions as Table 1.

| Fit | Tone alone given substitution | Vowel substitution | Vowel deletion | Lowering | Raising |
| --- | --- | --- | --- | --- | --- |
| Ignoring the convention | 0.706 (0.060) | 0.362 (0.098) | 0.087 (0.015) | — | — |
| Lowering only | 0.390 (0.049) | 0.127 (0.064) | 0.138 (0.028) | 0.398 (0.165) | Fixed at 0 |
| Lowering and raising | 0.384 (0.024) | 0.141 (0.064) | 0.115 (0.024) | 0.455 (0.181) | 0.190 (0.078) |

Increasing the number of high-toned vowels reduces the spread of the
estimates of $p_T$ across replicates in all three fits. For instance, in
the fit that allows only lowering, the standard deviation falls from
0.071 to 0.049. The mean changes little, from 0.385 to 0.390. And the
posterior mean of $p_T$ again exceeds 0.50 in every replicate that ignores
the convention and falls below 0.50 in every replicate of either model
that allows for it.

```{experiment} ignoring_high_replicates
:hash: 786f609e2efdcd5af39c896757976c08e6741ad7272a00af607c4c3582584b93
:program: 15820ed924eda73502c57aa4e003971c121ce05404cabf0f298a97fde0751129
[replicate=0] deletion: mean [0.1106, 0.08332, 0.1184] sd [0.02363, 0.02001, 0.04591]
[replicate=0] insertion: mean 0.2307 sd 0.1294
[replicate=0] kept: mean [0.2945, 0.109, 0.4858] sd [0.09584, 0.04576, 0.2996]
[replicate=0] shares: mean [0.5006, 0.1419, 0.1777, 0.1797] sd [0.104, 0.09486, 0.1013, 0.09839]
[replicate=1] deletion: mean [0.07176, 0.1057, 0.09993] sd [0.01582, 0.02478, 0.04053]
[replicate=1] insertion: mean 0.1856 sd 0.1202
[replicate=1] kept: mean [0.3486, 0.1483, 0.4858] sd [0.09745, 0.05207, 0.2996]
[replicate=1] shares: mean [0.5881, 0.09684, 0.1406, 0.1744] sd [0.08484, 0.0678, 0.07576, 0.07873]
[replicate=2] deletion: mean [0.1035, 0.1346, 0.1645] sd [0.0211, 0.02854, 0.0594]
[replicate=2] insertion: mean 0.238 sd 0.129
[replicate=2] kept: mean [0.4457, 0.1972, 0.4858] sd [0.1143, 0.0575, 0.2996]
[replicate=2] shares: mean [0.5845, 0.09204, 0.1522, 0.1713] sd [0.09032, 0.06789, 0.0824, 0.08323]
[replicate=3] deletion: mean [0.09958, 0.1237, 0.2179] sd [0.02051, 0.02693, 0.07299]
[replicate=3] insertion: mean 0.1858 sd 0.1194
[replicate=3] kept: mean [0.4143, 0.1385, 0.4858] sd [0.1093, 0.05128, 0.2996]
[replicate=3] shares: mean [0.5803, 0.08386, 0.1611, 0.1747] sd [0.09064, 0.06615, 0.08336, 0.08353]
[replicate=4] deletion: mean [0.08289, 0.1021, 0.184] sd [0.01731, 0.02306, 0.06383]
[replicate=4] insertion: mean 0.08898 sd 0.09008
[replicate=4] kept: mean [0.321, 0.2996, 0.4858] sd [0.09025, 0.06459, 0.2996]
[replicate=4] shares: mean [0.6121, 0.1174, 0.08941, 0.181] sd [0.09508, 0.07882, 0.06134, 0.07912]
[replicate=5] deletion: mean [0.09804, 0.09191, 0.1188] sd [0.0209, 0.02184, 0.04607]
[replicate=5] insertion: mean 0.2489 sd 0.1315
[replicate=5] kept: mean [0.3215, 0.1629, 0.4858] sd [0.09532, 0.05049, 0.2996]
[replicate=5] shares: mean [0.6068, 0.1098, 0.1057, 0.1776] sd [0.09904, 0.08086, 0.07249, 0.08477]
[replicate=6] deletion: mean [0.08404, 0.09909, 0.07005] sd [0.01774, 0.02289, 0.03166]
[replicate=6] insertion: mean 0.08713 sd 0.08909
[replicate=6] kept: mean [0.3442, 0.1128, 0.4858] sd [0.09292, 0.04376, 0.2996]
[replicate=6] shares: mean [0.5611, 0.1123, 0.15, 0.1766] sd [0.08546, 0.07236, 0.07762, 0.07931]
[replicate=7] deletion: mean [0.06916, 0.1334, 0.1734] sd [0.01521, 0.02951, 0.06213]
[replicate=7] insertion: mean 0.2063 sd 0.1207
[replicate=7] kept: mean [0.3303, 0.1627, 0.4858] sd [0.09822, 0.0575, 0.2996]
[replicate=7] shares: mean [0.6733, 0.05662, 0.09336, 0.1767] sd [0.09143, 0.05642, 0.0633, 0.07825]
[replicate=8] deletion: mean [0.08741, 0.1245, 0.1603] sd [0.01763, 0.02682, 0.05736]
[replicate=8] insertion: mean 0.08812 sd 0.08961
[replicate=8] kept: mean [0.5246, 0.2823, 0.4858] sd [0.1085, 0.06131, 0.2996]
[replicate=8] shares: mean [0.5913, 0.03689, 0.2092, 0.1626] sd [0.07054, 0.03648, 0.08004, 0.07631]
[replicate=9] deletion: mean [0.06748, 0.1063, 0.1376] sd [0.01464, 0.0248, 0.05119]
[replicate=9] insertion: mean 0.08017 sd 0.08237
[replicate=9] kept: mean [0.614, 0.1186, 0.4858] sd [0.09954, 0.04333, 0.2996]
[replicate=9] shares: mean [0.5108, 0.1685, 0.145, 0.1757] sd [0.07016, 0.07049, 0.06648, 0.0683]
```

```{experiment} lowering_high_replicates
:hash: 98e3e6f584b391ad67abb253b2de959bd8783cf293fc51b4d42e8777843e1e5f
:program: 1018ab0707ed98b83bf7d62807c39d9710b31576dc7f1b450b98ebd9a7683189
[replicate=0] deletion: mean [0.1508, 0.09341, 0.1046] sd [0.02814, 0.03027, 0.04649]
[replicate=0] insertion: mean 0.2253 sd 0.1283
[replicate=0] kept: mean [0.1755, 0.1292, 0.5703] sd [0.06839, 0.0546, 0.3105]
[replicate=0] lowering: mean 0.1148 sd 0.05741
[replicate=0] shares: mean [0.3751, 0.1781, 0.2129, 0.2339] sd [0.1442, 0.1362, 0.1515, 0.1432]
[replicate=1] deletion: mean [0.1064, 0.1195, 0.08651] sd [0.02169, 0.03724, 0.04036]
[replicate=1] insertion: mean 0.1805 sd 0.1162
[replicate=1] kept: mean [0.1106, 0.17, 0.5703] sd [0.05444, 0.06252, 0.3105]
[replicate=1] lowering: mean 0.3016 sd 0.1088
[replicate=1] shares: mean [0.2595, 0.1837, 0.2878, 0.269] sd [0.1668, 0.1621, 0.1961, 0.1807]
[replicate=2] deletion: mean [0.1829, 0.1541, 0.1481] sd [0.03371, 0.04276, 0.06013]
[replicate=2] insertion: mean 0.2082 sd 0.1145
[replicate=2] kept: mean [0.1547, 0.2272, 0.5703] sd [0.08038, 0.0698, 0.3105]
[replicate=2] lowering: mean 0.5674 sd 0.2008
[replicate=2] shares: mean [0.2809, 0.1752, 0.2735, 0.2704] sd [0.1821, 0.164, 0.1967, 0.1839]
[replicate=3] deletion: mean [0.1693, 0.141, 0.2014] sd [0.03176, 0.04051, 0.07501]
[replicate=3] insertion: mean 0.1667 sd 0.1118
[replicate=3] kept: mean [0.1506, 0.1644, 0.5703] sd [0.0725, 0.06211, 0.3105]
[replicate=3] lowering: mean 0.4973 sd 0.1873
[replicate=3] shares: mean [0.2662, 0.1759, 0.2873, 0.2706] sd [0.1741, 0.1631, 0.1986, 0.1836]
[replicate=4] deletion: mean [0.134, 0.1164, 0.1692] sd [0.02545, 0.03511, 0.06515]
[replicate=4] insertion: mean 0.08741 sd 0.08984
[replicate=4] kept: mean [0.08514, 0.3397, 0.5703] sd [0.04975, 0.07748, 0.3105]
[replicate=4] lowering: mean 0.3544 sd 0.1351
[replicate=4] shares: mean [0.2755, 0.2156, 0.2366, 0.2723] sd [0.1813, 0.1785, 0.1858, 0.1809]
[replicate=5] deletion: mean [0.1568, 0.1047, 0.1048] sd [0.02995, 0.03314, 0.0465]
[replicate=5] insertion: mean 0.2215 sd 0.1179
[replicate=5] kept: mean [0.08907, 0.1853, 0.5703] sd [0.05584, 0.06009, 0.3105]
[replicate=5] lowering: mean 0.3479 sd 0.1353
[replicate=5] shares: mean [0.2785, 0.1951, 0.2534, 0.273] sd [0.1878, 0.1724, 0.1925, 0.1841]
[replicate=6] deletion: mean [0.1203, 0.1106, 0.05856] sd [0.0236, 0.03401, 0.03091]
[replicate=6] insertion: mean 0.09221 sd 0.0949
[replicate=6] kept: mean [0.1284, 0.1323, 0.5703] sd [0.05647, 0.0518, 0.3105]
[replicate=6] lowering: mean 0.2579 sd 0.09466
[replicate=6] shares: mean [0.2539, 0.2426, 0.246, 0.2575] sd [0.1546, 0.1717, 0.1772, 0.1671]
[replicate=7] deletion: mean [0.103, 0.1515, 0.1572] sd [0.02089, 0.04348, 0.06326]
[replicate=7] insertion: mean 0.1956 sd 0.1148
[replicate=7] kept: mean [0.06431, 0.1883, 0.5703] sd [0.04835, 0.06971, 0.3105]
[replicate=7] lowering: mean 0.3254 sd 0.1188
[replicate=7] shares: mean [0.3299, 0.1507, 0.2547, 0.2646] sd [0.2027, 0.1502, 0.1918, 0.1815]
[replicate=8] deletion: mean [0.1482, 0.1408, 0.145] sd [0.02816, 0.04004, 0.0582]
[replicate=8] insertion: mean 0.09542 sd 0.0985
[replicate=8] kept: mean [0.2103, 0.3242, 0.5703] sd [0.07069, 0.07417, 0.3105]
[replicate=8] lowering: mean 0.6099 sd 0.1941
[replicate=8] shares: mean [0.2495, 0.1485, 0.3459, 0.2562] sd [0.1455, 0.144, 0.1975, 0.1741]
[replicate=9] deletion: mean [0.1125, 0.1187, 0.1225] sd [0.02331, 0.03686, 0.0514]
[replicate=9] insertion: mean 0.07813 sd 0.08287
[replicate=9] kept: mean [0.3102, 0.139, 0.5703] sd [0.08294, 0.05187, 0.3105]
[replicate=9] lowering: mean 0.6028 sd 0.1895
[replicate=9] shares: mean [0.2509, 0.2668, 0.2256, 0.2566] sd [0.133, 0.183, 0.1722, 0.1661]
```

```{experiment} both_high_replicates
:hash: c479714df31f64d525ff95f3d13d2956d993e4d3ab54db2f67fbde586a1b7700
:program: 31b3b9cf574a12388f067412a23b2c62769755b654ba14a630b2c03cb6c3eaa0
[replicate=0] deletion: mean [0.1046, 0.08198, 0.1081] sd [0.0208, 0.01509, 0.04495]
[replicate=0] insertion: mean 0.2434 sd 0.1355
[replicate=0] kept: mean [0.1618, 0.132, 0.4587] sd [0.06899, 0.05554, 0.2828]
[replicate=0] lowering: mean 0.1666 sd 0.05455
[replicate=0] raising: mean 0.3634 sd 0.1566
[replicate=0] shares: mean [0.2637, 0.161, 0.2948, 0.2805] sd [0.1431, 0.1348, 0.1926, 0.205]
[replicate=1] deletion: mean [0.09017, 0.1059, 0.0905] sd [0.01855, 0.01843, 0.03889]
[replicate=1] insertion: mean 0.182 sd 0.114
[replicate=1] kept: mean [0.1262, 0.1766, 0.4587] sd [0.05082, 0.06107, 0.2828]
[replicate=1] lowering: mean 0.3408 sd 0.0795
[replicate=1] raising: mean 0.1637 sd 0.1318
[replicate=1] shares: mean [0.2533, 0.1788, 0.2851, 0.2828] sd [0.1351, 0.1438, 0.1909, 0.2049]
[replicate=2] deletion: mean [0.1563, 0.1335, 0.1481] sd [0.02894, 0.02078, 0.05827]
[replicate=2] insertion: mean 0.2179 sd 0.1134
[replicate=2] kept: mean [0.1754, 0.2345, 0.4587] sd [0.06952, 0.06595, 0.2828]
[replicate=2] lowering: mean 0.6515 sd 0.1231
[replicate=2] raising: mean 0.1443 sd 0.1321
[replicate=2] shares: mean [0.2756, 0.1709, 0.2692, 0.2843] sd [0.1405, 0.1403, 0.1894, 0.2063]
[replicate=3] deletion: mean [0.1426, 0.1224, 0.1968] sd [0.02667, 0.01965, 0.07324]
[replicate=3] insertion: mean 0.1687 sd 0.1107
[replicate=3] kept: mean [0.1653, 0.1679, 0.4587] sd [0.06304, 0.06052, 0.2828]
[replicate=3] lowering: mean 0.5597 sd 0.1202
[replicate=3] raising: mean 0.1429 sd 0.128
[replicate=3] shares: mean [0.2618, 0.1703, 0.2825, 0.2854] sd [0.1364, 0.1415, 0.1929, 0.2077]
[replicate=4] deletion: mean [0.113, 0.1012, 0.1665] sd [0.02148, 0.01715, 0.06305]
[replicate=4] insertion: mean 0.07961 sd 0.08548
[replicate=4] kept: mean [0.09425, 0.3473, 0.4587] sd [0.04409, 0.06958, 0.2828]
[replicate=4] lowering: mean 0.3999 sd 0.08867
[replicate=4] raising: mean 0.1216 sd 0.1102
[replicate=4] shares: mean [0.2592, 0.2125, 0.2413, 0.287] sd [0.1433, 0.1579, 0.1843, 0.2074]
[replicate=5] deletion: mean [0.134, 0.09254, 0.1076] sd [0.02585, 0.01642, 0.04478]
[replicate=5] insertion: mean 0.2336 sd 0.1188
[replicate=5] kept: mean [0.09882, 0.1917, 0.4587] sd [0.05002, 0.05815, 0.2828]
[replicate=5] lowering: mean 0.3929 sd 0.09282
[replicate=5] raising: mean 0.119 sd 0.1077
[replicate=5] shares: mean [0.2639, 0.1927, 0.2554, 0.288] sd [0.1496, 0.1518, 0.189, 0.2095]
[replicate=6] deletion: mean [0.09569, 0.09729, 0.06309] sd [0.01884, 0.01683, 0.02965]
[replicate=6] insertion: mean 0.08375 sd 0.09013
[replicate=6] kept: mean [0.1471, 0.1345, 0.4587] sd [0.05508, 0.05143, 0.2828]
[replicate=6] lowering: mean 0.2893 sd 0.07227
[replicate=6] raising: mean 0.2316 sd 0.1541
[replicate=6] shares: mean [0.2553, 0.1904, 0.2726, 0.2816] sd [0.1312, 0.1454, 0.1871, 0.203]
[replicate=7] deletion: mean [0.08836, 0.133, 0.1561] sd [0.01801, 0.02143, 0.06137]
[replicate=7] insertion: mean 0.2079 sd 0.1171
[replicate=7] kept: mean [0.07353, 0.1943, 0.4587] sd [0.04489, 0.06778, 0.2828]
[replicate=7] lowering: mean 0.3778 sd 0.08375
[replicate=7] raising: mean 0.1685 sd 0.1332
[replicate=7] shares: mean [0.3107, 0.1484, 0.255, 0.2859] sd [0.1624, 0.132, 0.1878, 0.2081]
[replicate=8] deletion: mean [0.1259, 0.1226, 0.1445] sd [0.02384, 0.01962, 0.05616]
[replicate=8] insertion: mean 0.08443 sd 0.08878
[replicate=8] kept: mean [0.2282, 0.3338, 0.4587] sd [0.06194, 0.06741, 0.2828]
[replicate=8] lowering: mean 0.6878 sd 0.1151
[replicate=8] raising: mean 0.1696 sd 0.1418
[replicate=8] shares: mean [0.2574, 0.1605, 0.3059, 0.2763] sd [0.1142, 0.1349, 0.1901, 0.1999]
[replicate=9] deletion: mean [0.09548, 0.1084, 0.1245] sd [0.01963, 0.01888, 0.04972]
[replicate=9] insertion: mean 0.06919 sd 0.07609
[replicate=9] kept: mean [0.3174, 0.1424, 0.4587] sd [0.07248, 0.05181, 0.2828]
[replicate=9] lowering: mean 0.6886 sd 0.1164
[replicate=9] raising: mean 0.2788 sd 0.1967
[replicate=9] shares: mean [0.252, 0.2127, 0.2624, 0.273] sd [0.1057, 0.1551, 0.1838, 0.1992]
```

Ignoring the writing convention inflates the estimated share of tone changes
as predicted. Under both designs, the fit restricted to lowering still yields
biased estimates. One question is whether we could distinguish the two sources
of change more reliably by observing how the recognizer writes a subset of
known percepts or by increasing the number of high-toned vowels in the
intended messages.
