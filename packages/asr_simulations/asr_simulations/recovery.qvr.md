# Parameter recovery

We ask whether the trusted-reference fit of [the recognizer
chapter](../../transcription_eval/transcription_eval/recognizer.qvr.md) recovers the
perception rates that generate the data. We also ask whether the adjusted rates
stay stable when a change in vocabulary shifts the unadjusted rates.

At the rates given in [the design](index.qvr.md), we draw two sets of 48
recordings. One uses the example study's skewed vocabulary. The other uses a
vocabulary in which each high-toned token is as frequent as its low-toned
counterpart. We fit each set twice, once with the preference in the channel
(adjusted) and once with the perception component and reading alone
(unadjusted). We expect the adjusted estimates to recover the generating rates
under both vocabularies and the unadjusted estimates to depart further from them
under the skewed vocabulary.

## The two vocabularies

In the example study's skewed vocabulary, the count of each low-toned token is
between ten and forty times that of its high-toned counterpart. The even vocabulary uses
the same tokens and assigns each high-toned token the count of its low-toned
counterpart, giving the pair equal probability under the preference. We change
only the table of counts and construct the even preference from the three
constant-weight acceptors (`counted`, `listed`, and `halt`) of
[the preference chapter](../../transcription_eval/transcription_eval/preference.qvr.md).

```qvr
import std.strings as S
import transcription_eval.study_contract
import transcription_eval.example_study as Study
link StudyData = transcription_eval.example_study
import transcription_eval.preference as Pref
import transcription_eval.machines as M
import transcription_eval.recognizer as R

relation pieces_even [algebra=markov] from "../data/vocabulary_even.tsv"
    output Study.Gamma
    entries [words=(piece), weight=count, reading=text]

relation tokens_even [algebra=markov] from "../data/vocabulary_even.tsv"
    output Study.Gamma
    entries [words=(piece), reading=text]

relation token_even = union(concatenate(Pref.counted, pieces_even), concatenate(Pref.listed, tokens_even))
relation prefer_even = concatenate(closure(token_even), Pref.halt)
relation channel_even = join(M.heard, prefer_even, 1, 0, keep_shared=true)
relation trusted_even = compose(M.read, channel_even)
relation trusted_unadjusted = compose(M.read, M.heard)
```

The generating channel is the one checked in [the finite-state
representation](../../transcription_eval/transcription_eval/machines.qvr.md), with the preference chosen by the vocabulary.
We draw each simulated recording in two steps. We first spell the intended message
according to the study's reading to obtain the trusted reference. We then sample the
recognizer's transcription from the channel conditional on that message.

```qvr

export define even_preference() : Pref.Preference !{} =
    let lim <- Study.limits()
    let total <- pieces_even.weight(pieces_even.any0, {}, lim)
    let size <- tokens_even.weight(tokens_even.any0, {}, lim)
    let utterances <- Study.utterances()
    let alpha <- Study.smoothing()
    Pref.preference_weights(total, size, utterances, alpha)

export define truth(even : Bool) : M.channel.Weights !{} =
    let p <- M.example_perception()
    let skewed <- Pref.study_preference()
    let flat <- even_preference()
    let q = {per_count = select(even, flat.per_count, skewed.per_count), per_token = select(even, flat.per_token, skewed.per_token), end = select(even, flat.end, skewed.end)}
    M.channel_weights(p.copy, p.delete, p.insert, p.substitute, p.stop, q)

define drawn_skewed(m : String, w : M.channel.Weights, lim : S.Limits) : R.Recording !{random} =
    let spelled <- M.read.best(M.read.any0, M.read.tape1(m), {}, lim)
    let path <- M.channel.sample(M.channel.tape0(m), M.channel.any1, w, lim)
    let reference <- M.read.text0(spelled.tape0)
    let recognized <- M.channel.text1(path.tape1)
    return {reference = reference, recognized = recognized}

define drawn_even(m : String, w : M.channel.Weights, lim : S.Limits) : R.Recording !{random} =
    let spelled <- M.read.best(M.read.any0, M.read.tape1(m), {}, lim)
    let path <- channel_even.sample(channel_even.tape0(m), channel_even.any1, w, lim)
    let reference <- M.read.text0(spelled.tape0)
    let recognized <- channel_even.text1(path.tape1)
    return {reference = reference, recognized = recognized}

export define simulate_skewed(messages : String[Fin 48]) : R.Recording[Fin 48] !{random} =
    let w <- truth(false)
    let lim <- Study.limits()
    let rs <- traverse(messages, m -> drawn_skewed(m, w, lim))
    return rs

export define simulate_even(messages : String[Fin 48]) : R.Recording[Fin 48] !{random} =
    let w <- truth(true)
    let lim <- Study.limits()
    let rs <- traverse(messages, m -> drawn_even(m, w, lim))
    return rs

object Out : Real 1

export define even_weights[c : Nat, k : Nat](insertion : Real, deletion : Real[Fin c], kept : Real[Fin c], shares : Real[Fin k]) : R.trusted.Weights !{} =
    let table <- Study.symbols()
    let inserted <- M.uniform(table)
    let p <- M.perception(table, insertion, inserted, deletion, (1.0 - deletion) * kept, shares)
    let q <- even_preference()
    M.channel_weights(p.copy, p.delete, p.insert, p.substitute, p.stop, q)

define scored_even(r : R.Recording, w : R.trusted.Weights, lim : S.Limits) : LogWeight !{} =
    trusted_even.log_prob(trusted_even.tape0(r.reference), trusted_even.tape1(r.recognized), w, lim)

define scored_unadjusted(r : R.Recording, w : R.trusted.Weights, lim : S.Limits) : LogWeight !{} =
    trusted_unadjusted.log_prob(trusted_unadjusted.tape0(r.reference), trusted_unadjusted.tape1(r.recognized), w, lim)

export program fit_trusted_even[n : Nat](recordings : R.Recording[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- even_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let scores <- traverse(recordings, r -> scored_even(r, w, lim))
    let total = fold(scores, 0.0, acc -> s -> acc + weight_value(s))
    score likelihood = total
    return insertion

export program fit_unadjusted[n : Nat](recordings : R.Recording[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- R.recognizer_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let scores <- traverse(recordings, r -> scored_unadjusted(r, w, lim))
    let total = fold(scores, 0.0, acc -> s -> acc + weight_value(s))
    score likelihood = total
    return insertion
```

We use a different seed for each vocabulary, keeping the study's 48 messages fixed.

```qvr
experiment draw_skewed
    program simulate_skewed
    data messages <- "../data/messages.json"
    infer sample
    seed 11

experiment draw_even
    program simulate_even
    data messages <- "../data/messages.json"
    infer sample
    seed 12
```

## Fits

Each fit reads the recordings of one draw. The unadjusted fit scores the
recognizer's transcription under the composition of the perception component
and the reading, $\text{read} \circ \text{perceive}_\theta \circ \text{read}^{-1}$.
Every perceived message in the example study has exactly one spelling, so the
weights already sum to one over transcriptions. This makes the score
$\text{perceive}_\theta(\text{read}(\mathbf{h}_i) \mid \mathbf{m}_i)$ the one an
evaluation would fit if it assigned equal prior probability to every
transcription.

All four fits share the priors and inference settings of [the recognizer
chapter](../../transcription_eval/transcription_eval/recognizer.qvr.md). For each
fit, we record which simulation run generates the recordings.

```qvr
experiment adjusted_skewed
    program R.fit_trusted
    data recordings <- experiment draw_skewed
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment unadjusted_skewed
    program fit_unadjusted
    data recordings <- experiment draw_skewed
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment adjusted_even
    program fit_trusted_even
    data recordings <- experiment draw_even
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment unadjusted_even
    program fit_unadjusted
    data recordings <- experiment draw_even
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

## Results

The experiment identifiers below refer to runs with Quivers (`6ffebc425`) and
ArcWeight (`9b0a42b`). A recovery sweep with the pinned workspace runtime
remains to be run.

Each block gives the mean and standard deviation of 200 draws from the mean-field variational
posterior after 300 optimization steps. In `deletion` and `kept`, the entries correspond
to vowels, consonants, and the word boundary, in that order. For vowels and consonants,
`kept` gives the probability $u_c$ of a substitution given that a symbol of class $c$
survives deletion. We thus compute the unconditional probability of substitution
$(1-\delta_c)u_c$ on each draw before averaging over draws. The model excludes the word boundary from substitution, making the likelihood
independent of the corresponding value of `kept`.

The entries of `shares` weight changes of tone alone, of vowel quality alone, of both,
and of one consonant to the other. For instance, *a* can be replaced by *á*, *i*, or
*í*, of which only *á* differs from *a* in tone alone. Since only the first three
substitutions are available to a vowel, we compute the proportion that change tone
alone (the *tone share*) as $s_0/(s_0+s_1+s_2)$ on each draw, where $s_j$ is entry $j$
of `shares`, indexed from zero.

The generating probabilities of deletion and insertion are each 0.10, and that of
substitution is 0.15 for both vowels and consonants. Among vowel substitutions,
the generating proportions are 0.5 for tone alone, 0.3 for quality alone, and 0.2
for both. We give the fits of [the recognizer chapter](../../transcription_eval/transcription_eval/recognizer.qvr.md)
with and without the preference for the skewed and even vocabularies in turn.

**Skewed vocabulary, adjusted fit**

```{experiment} adjusted_skewed
:hash: de5328deffe21687223c2456586264e7c512633adfae78f7f8f6c6d907b00e89
:program: 15820ed924eda73502c57aa4e003971c121ce05404cabf0f298a97fde0751129
deletion: mean [0.2238, 0.113, 0.1038] sd [0.0399, 0.02421, 0.04188]
insertion: mean 0.2476 sd 0.1274
kept: mean [0.2314, 0.1598, 0.4858] sd [0.1145, 0.05651, 0.2996]
shares: mean [0.4836, 0.08849, 0.2293, 0.1986] sd [0.1902, 0.09813, 0.1564, 0.1484]
```

**Skewed vocabulary, unadjusted fit**

```{experiment} unadjusted_skewed
:hash: 75ae7827ed164b9d94310083cb5e5cae58b7e26f2660f06183eeb972fc871367
:program: 6dc49d4f0d4226263cd6d1e63852fc3194711303710fae2b36f1130fb6992831
deletion: mean [0.5659, 0.3795, 0.3963] sd [0.0507, 0.04939, 0.09691]
insertion: mean 0.02665 sd 0.01361
kept: mean [0.1834, 0.1307, 0.4858] sd [0.08353, 0.04765, 0.2996]
shares: mean [0.5153, 0.08539, 0.2066, 0.1927] sd [0.1748, 0.09186, 0.141, 0.1365]
```

**Even vocabulary, adjusted fit**

```{experiment} adjusted_even
:hash: c7a78a39f4801c2dfa0944ce5d7d4ffd9522a4f6fa3e2950723b0e1b8b21f4e9
:program: e5d19f2811a1b91dcf095d4e2f149a44e7042f677987d96d91876fc2cbef3703
deletion: mean [0.09655, 0.1174, 0.08869] sd [0.02027, 0.027, 0.0363]
insertion: mean 0.1566 sd 0.1076
kept: mean [0.1839, 0.2107, 0.4858] sd [0.06363, 0.05933, 0.2996]
shares: mean [0.4348, 0.2331, 0.1442, 0.1879] sd [0.1368, 0.1274, 0.1079, 0.114]
```

**Even vocabulary, unadjusted fit**

```{experiment} unadjusted_even
:hash: 8619ac33741ecbbe0796192771e3f35c24beed42543682112d7905d0c0eb805b
:program: 6dc49d4f0d4226263cd6d1e63852fc3194711303710fae2b36f1130fb6992831
deletion: mean [0.3034, 0.3069, 0.4352] sd [0.04425, 0.04646, 0.09741]
insertion: mean 0.01901 sd 0.01096
kept: mean [0.1777, 0.1612, 0.4858] sd [0.05902, 0.0465, 0.2996]
shares: mean [0.4703, 0.2115, 0.1343, 0.1839] sd [0.131, 0.1153, 0.09863, 0.106]
```

Omitting the preference inflates the estimated probability of deletion under
both vocabularies. Under the skewed vocabulary, the unadjusted fit puts the
probability of deleting a vowel at 0.566 and that of deleting a consonant at
0.380, compared with 0.303 and 0.307 under the even vocabulary. Both fits assign
little probability to insertion (0.027 and 0.019, respectively).

Including the preference brings each deletion estimate closer to 0.10, though
the estimate for vowels under the skewed vocabulary is still 0.224, about
three posterior standard deviations above 0.10. The corresponding estimate
under the even vocabulary is 0.097. The adjusted estimates of vowel substitution
are closer to one another (0.179 and 0.166), as are those of the tone share
(0.603 and 0.538).

This raises the question of how much of the difference in estimated vowel deletion
between the vocabularies we can attribute to the particular transcriptions drawn
under each.

## Which bias drives the inflation

We investigate (i) how much the estimated rates vary across draws under each
vocabulary and (ii) how they change when we vary the probability of ending
a transcription while holding the token counts fixed. Giving the high-toned
tokens the counts of their low-toned counterparts increases the total token
count from 300 to 450. With 75 utterances, 11 tokens in the vocabulary, and a
smoothing constant of one, the probability of ending thus falls from $76/387$
to $76/537$.

For the first comparison, we draw ten sets of transcriptions of the same 48 messages
under each vocabulary. At each point of the sweep we select one set, which the adjusted
and unadjusted fits share.

```qvr
define skewed_row(messages : String[Fin 48], w : M.channel.Weights, lim : S.Limits) : R.Recording[Fin 48] !{random} =
    let rs <- traverse(messages, m -> drawn_skewed(m, w, lim))
    return rs

define even_row(messages : String[Fin 48], w : M.channel.Weights, lim : S.Limits) : R.Recording[Fin 48] !{random} =
    let rs <- traverse(messages, m -> drawn_even(m, w, lim))
    return rs

export define replicates_skewed(messages : String[Fin 48]) : R.Recording[Fin 10, Fin 48] !{random} =
    let w <- truth(false)
    let lim <- Study.limits()
    let rs <- traverse([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], i -> skewed_row(messages, w, lim))
    return rs

export define replicates_even(messages : String[Fin 48]) : R.Recording[Fin 10, Fin 48] !{random} =
    let w <- truth(true)
    let lim <- Study.limits()
    let rs <- traverse([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], i -> even_row(messages, w, lim))
    return rs

export define replicate_of(draws : R.Recording[Fin 10, Fin 48], replicate : Int) : R.Recording[Fin 48] !{} =
    return draws[replicate]
```

```qvr
experiment draw_skewed_replicates
    program replicates_skewed
    data messages <- "../data/messages.json"
    infer sample
    seed 21

experiment draw_even_replicates
    program replicates_even
    data messages <- "../data/messages.json"
    infer sample
    seed 22

experiment skewed_replicate
    program replicate_of
    data draws <- experiment draw_skewed_replicates
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer sample
    seed 1

experiment even_replicate
    program replicate_of
    data draws <- experiment draw_even_replicates
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer sample
    seed 1

experiment adjusted_skewed_replicates
    program R.fit_trusted
    data recordings <- experiment skewed_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment unadjusted_skewed_replicates
    program fit_unadjusted
    data recordings <- experiment skewed_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment adjusted_even_replicates
    program fit_trusted_even
    data recordings <- experiment even_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment unadjusted_even_replicates
    program fit_unadjusted
    data recordings <- experiment even_replicate
    sweep replicate in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

**Skewed vocabulary, ten replicates per fit**

```{experiment} adjusted_skewed_replicates
:hash: b1f467e8a81d86f3c0cfcfb3450db21a297aa6aaa90d41d7a8f6994b43b0e050
:program: 15820ed924eda73502c57aa4e003971c121ce05404cabf0f298a97fde0751129
[replicate=0] deletion: mean [0.08938, 0.09463, 0.07128] sd [0.01927, 0.02299, 0.03221]
[replicate=0] insertion: mean 0.2141 sd 0.1172
[replicate=0] kept: mean [0.2397, 0.2143, 0.4858] sd [0.08728, 0.05587, 0.2996]
[replicate=0] shares: mean [0.584, 0.1268, 0.1075, 0.1816] sd [0.1282, 0.09682, 0.08762, 0.1021]
[replicate=1] deletion: mean [0.1089, 0.08835, 0.1186] sd [0.0238, 0.02154, 0.04612]
[replicate=1] insertion: mean 0.2687 sd 0.129
[replicate=1] kept: mean [0.1127, 0.1391, 0.4858] sd [0.08176, 0.05108, 0.2996]
[replicate=1] shares: mean [0.221, 0.3162, 0.2511, 0.2116] sd [0.1639, 0.1857, 0.173, 0.1585]
[replicate=2] deletion: mean [0.06589, 0.1081, 0.1364] sd [0.01564, 0.02613, 0.05096]
[replicate=2] insertion: mean 0.1395 sd 0.09868
[replicate=2] kept: mean [0.2048, 0.095, 0.4858] sd [0.07954, 0.04438, 0.2996]
[replicate=2] shares: mean [0.5838, 0.1159, 0.116, 0.1843] sd [0.1294, 0.09348, 0.09021, 0.103]
[replicate=3] deletion: mean [0.07135, 0.1197, 0.2911] sd [0.01701, 0.02792, 0.09191]
[replicate=3] insertion: mean 0.3088 sd 0.1406
[replicate=3] kept: mean [0.1492, 0.161, 0.4858] sd [0.07625, 0.06134, 0.2996]
[replicate=3] shares: mean [0.3329, 0.1879, 0.2822, 0.1971] sd [0.1492, 0.1299, 0.1556, 0.138]
[replicate=4] deletion: mean [0.0655, 0.1366, 0.1407] sd [0.01563, 0.03108, 0.05281]
[replicate=4] insertion: mean 0.3971 sd 0.1493
[replicate=4] kept: mean [0.1577, 0.226, 0.4858] sd [0.0764, 0.06527, 0.2996]
[replicate=4] shares: mean [0.5175, 0.1498, 0.1402, 0.1925] sd [0.1572, 0.1234, 0.1152, 0.1242]
[replicate=5] deletion: mean [0.09826, 0.09669, 0.1364] sd [0.0212, 0.02299, 0.0508]
[replicate=5] insertion: mean 0.09484 sd 0.09276
[replicate=5] kept: mean [0.1932, 0.1138, 0.4858] sd [0.08091, 0.04562, 0.2996]
[replicate=5] shares: mean [0.3964, 0.271, 0.1404, 0.1921] sd [0.1342, 0.138, 0.1076, 0.1165]
[replicate=6] deletion: mean [0.09616, 0.1089, 0.2776] sd [0.02057, 0.02529, 0.0898]
[replicate=6] insertion: mean 0.1954 sd 0.1231
[replicate=6] kept: mean [0.2012, 0.2204, 0.4858] sd [0.08814, 0.05944, 0.2996]
[replicate=6] shares: mean [0.4411, 0.1744, 0.1952, 0.1893] sd [0.1432, 0.118, 0.1253, 0.1205]
[replicate=7] deletion: mean [0.06364, 0.1689, 0.1006] sd [0.01474, 0.03482, 0.04089]
[replicate=7] insertion: mean 0.2333 sd 0.126
[replicate=7] kept: mean [0.1275, 0.1908, 0.4858] sd [0.0686, 0.06291, 0.2996]
[replicate=7] shares: mean [0.2709, 0.3161, 0.2102, 0.2028] sd [0.1604, 0.165, 0.1488, 0.1428]
[replicate=8] deletion: mean [0.1, 0.1167, 0.1598] sd [0.02119, 0.02646, 0.05749]
[replicate=8] insertion: mean 0.1475 sd 0.1037
[replicate=8] kept: mean [0.2258, 0.1047, 0.4858] sd [0.0877, 0.04683, 0.2996]
[replicate=8] shares: mean [0.4935, 0.2346, 0.07959, 0.1924] sd [0.1433, 0.1351, 0.08089, 0.1133]
[replicate=9] deletion: mean [0.146, 0.09543, 0.2215] sd [0.02874, 0.02224, 0.07438]
[replicate=9] insertion: mean 0.284 sd 0.1402
[replicate=9] kept: mean [0.3211, 0.1094, 0.4858] sd [0.1076, 0.04592, 0.2996]
[replicate=9] shares: mean [0.2891, 0.2048, 0.3136, 0.1925] sd [0.1311, 0.1142, 0.1498, 0.1316]
```

```{experiment} unadjusted_skewed_replicates
:hash: 84bf16e8a4c80cbef4129db43aa9ca5efff2cc38e6e0d110dd40073d7823674e
:program: 6dc49d4f0d4226263cd6d1e63852fc3194711303710fae2b36f1130fb6992831
[replicate=0] deletion: mean [0.3379, 0.2627, 0.3105] sd [0.04603, 0.04426, 0.09347]
[replicate=0] insertion: mean 0.0228 sd 0.01178
[replicate=0] kept: mean [0.2249, 0.1706, 0.4858] sd [0.06395, 0.04513, 0.2996]
[replicate=0] shares: mean [0.607, 0.117, 0.09825, 0.1777] sd [0.119, 0.08624, 0.07811, 0.09378]
[replicate=1] deletion: mean [0.3984, 0.2756, 0.4361] sd [0.04809, 0.0451, 0.09755]
[replicate=1] insertion: mean 0.02727 sd 0.0133
[replicate=1] kept: mean [0.1162, 0.1157, 0.4858] sd [0.06509, 0.04117, 0.2996]
[replicate=1] shares: mean [0.2722, 0.2711, 0.2532, 0.2036] sd [0.1646, 0.1624, 0.1618, 0.1468]
[replicate=2] deletion: mean [0.2921, 0.2731, 0.476] sd [0.04359, 0.04475, 0.09745]
[replicate=2] insertion: mean 0.01853 sd 0.01064
[replicate=2] kept: mean [0.2025, 0.07799, 0.4858] sd [0.05951, 0.0349, 0.2996]
[replicate=2] shares: mean [0.625, 0.09512, 0.1012, 0.1787] sd [0.1206, 0.07893, 0.07896, 0.09451]
[replicate=3] deletion: mean [0.3198, 0.2987, 0.6773] sd [0.04547, 0.04626, 0.08968]
[replicate=3] insertion: mean 0.02787 sd 0.01315
[replicate=3] kept: mean [0.1595, 0.126, 0.4858] sd [0.06035, 0.04622, 0.2996]
[replicate=3] shares: mean [0.3891, 0.1525, 0.2694, 0.189] sd [0.1382, 0.1029, 0.139, 0.125]
[replicate=4] deletion: mean [0.3083, 0.3116, 0.4784] sd [0.04495, 0.04715, 0.09776]
[replicate=4] insertion: mean 0.034 sd 0.01401
[replicate=4] kept: mean [0.1741, 0.1693, 0.4858] sd [0.06034, 0.04893, 0.2996]
[replicate=4] shares: mean [0.5517, 0.115, 0.1503, 0.183] sd [0.1354, 0.09507, 0.106, 0.1098]
[replicate=5] deletion: mean [0.3769, 0.2852, 0.4759] sd [0.04744, 0.04538, 0.09739]
[replicate=5] insertion: mean 0.0174 sd 0.01092
[replicate=5] kept: mean [0.1797, 0.09148, 0.4858] sd [0.06408, 0.03698, 0.2996]
[replicate=5] shares: mean [0.4621, 0.2268, 0.123, 0.1881] sd [0.1345, 0.1239, 0.09748, 0.1095]
[replicate=6] deletion: mean [0.3708, 0.3004, 0.6677] sd [0.04742, 0.04641, 0.09188]
[replicate=6] insertion: mean 0.02179 sd 0.01223
[replicate=6] kept: mean [0.1915, 0.1724, 0.4858] sd [0.06642, 0.04805, 0.2996]
[replicate=6] shares: mean [0.4808, 0.152, 0.1829, 0.1843] sd [0.1339, 0.1019, 0.1137, 0.1109]
[replicate=7] deletion: mean [0.3403, 0.3772, 0.3947] sd [0.04608, 0.04921, 0.09685]
[replicate=7] insertion: mean 0.02462 sd 0.01268
[replicate=7] kept: mean [0.131, 0.1448, 0.4858] sd [0.05929, 0.04827, 0.2996]
[replicate=7] shares: mean [0.3394, 0.2584, 0.204, 0.1982] sd [0.1672, 0.1465, 0.1419, 0.1366]
[replicate=8] deletion: mean [0.386, 0.3192, 0.5174] sd [0.04794, 0.04701, 0.09696]
[replicate=8] insertion: mean 0.01937 sd 0.01118
[replicate=8] kept: mean [0.2052, 0.08341, 0.4858] sd [0.06629, 0.03752, 0.2996]
[replicate=8] shares: mean [0.5438, 0.2026, 0.06796, 0.1856] sd [0.1329, 0.1195, 0.07011, 0.1036]
[replicate=9] deletion: mean [0.445, 0.3022, 0.6] sd [0.04986, 0.0464, 0.0944]
[replicate=9] insertion: mean 0.027 sd 0.01358
[replicate=9] kept: mean [0.2666, 0.09762, 0.4858] sd [0.07786, 0.03994, 0.2996]
[replicate=9] shares: mean [0.3384, 0.2093, 0.2692, 0.1831] sd [0.1215, 0.1036, 0.1297, 0.1161]
```

**Even vocabulary, ten replicates per fit**

```{experiment} adjusted_even_replicates
:hash: 4bb54fb52013bec1a2947d7f25228a6c83cff2717df8a0ecd3b4cfae48a140ab
:program: e5d19f2811a1b91dcf095d4e2f149a44e7042f677987d96d91876fc2cbef3703
[replicate=0] deletion: mean [0.09635, 0.1036, 0.1054] sd [0.02124, 0.02553, 0.04192]
[replicate=0] insertion: mean 0.2863 sd 0.1312
[replicate=0] kept: mean [0.1443, 0.0937, 0.4858] sd [0.0661, 0.04578, 0.2996]
[replicate=0] shares: mean [0.2168, 0.4242, 0.1538, 0.2052] sd [0.135, 0.1707, 0.1246, 0.1363]
[replicate=1] deletion: mean [0.1242, 0.1158, 0.1697] sd [0.02494, 0.02659, 0.06236]
[replicate=1] insertion: mean 0.2749 sd 0.1372
[replicate=1] kept: mean [0.203, 0.1595, 0.4858] sd [0.07589, 0.05504, 0.2996]
[replicate=1] shares: mean [0.3066, 0.3696, 0.1273, 0.1966] sd [0.1353, 0.1563, 0.1075, 0.1242]
[replicate=2] deletion: mean [0.0836, 0.09074, 0.3815] sd [0.01891, 0.02333, 0.1182]
[replicate=2] insertion: mean 0.1461 sd 0.1013
[replicate=2] kept: mean [0.1288, 0.2665, 0.4858] sd [0.05642, 0.06265, 0.2996]
[replicate=2] shares: mean [0.3694, 0.1405, 0.2946, 0.1955] sd [0.1548, 0.11, 0.1553, 0.138]
[replicate=3] deletion: mean [0.06321, 0.1727, 0.08913] sd [0.01447, 0.03637, 0.03658]
[replicate=3] insertion: mean 0.2044 sd 0.1154
[replicate=3] kept: mean [0.1279, 0.1946, 0.4858] sd [0.05444, 0.06187, 0.2996]
[replicate=3] shares: mean [0.4995, 0.08348, 0.2254, 0.1916] sd [0.1569, 0.08661, 0.1379, 0.1305]
[replicate=4] deletion: mean [0.1504, 0.09052, 0.08911] sd [0.02894, 0.0217, 0.03651]
[replicate=4] insertion: mean 0.1725 sd 0.1102
[replicate=4] kept: mean [0.1504, 0.1598, 0.4858] sd [0.07118, 0.05275, 0.2996]
[replicate=4] shares: mean [0.351, 0.2282, 0.2228, 0.198] sd [0.1616, 0.1455, 0.1473, 0.1378]
[replicate=5] deletion: mean [0.159, 0.1043, 0.169] sd [0.0296, 0.02405, 0.06205]
[replicate=5] insertion: mean 0.2052 sd 0.1121
[replicate=5] kept: mean [0.09136, 0.1841, 0.4858] sd [0.07051, 0.06223, 0.2996]
[replicate=5] shares: mean [0.4121, 0.1589, 0.2218, 0.2072] sd [0.2116, 0.1511, 0.1695, 0.1614]
[replicate=6] deletion: mean [0.09782, 0.1211, 0.2314] sd [0.02029, 0.0275, 0.08038]
[replicate=6] insertion: mean 0.09605 sd 0.09253
[replicate=6] kept: mean [0.1679, 0.1935, 0.4858] sd [0.06495, 0.05769, 0.2996]
[replicate=6] shares: mean [0.2782, 0.1936, 0.3326, 0.1955] sd [0.1295, 0.1142, 0.1545, 0.1351]
[replicate=7] deletion: mean [0.08244, 0.07699, 0.1978] sd [0.01988, 0.02124, 0.07084]
[replicate=7] insertion: mean 0.1971 sd 0.1117
[replicate=7] kept: mean [0.2074, 0.1239, 0.4858] sd [0.06086, 0.04596, 0.2996]
[replicate=7] shares: mean [0.5296, 0.09792, 0.1916, 0.1809] sd [0.13, 0.08019, 0.1131, 0.1094]
[replicate=8] deletion: mean [0.1308, 0.1021, 0.1056] sd [0.02597, 0.02414, 0.042]
[replicate=8] insertion: mean 0.3166 sd 0.1411
[replicate=8] kept: mean [0.1951, 0.2139, 0.4858] sd [0.07376, 0.05853, 0.2996]
[replicate=8] shares: mean [0.3456, 0.3347, 0.1225, 0.1972] sd [0.1502, 0.158, 0.1072, 0.1257]
[replicate=9] deletion: mean [0.1295, 0.1, 0.1219] sd [0.0261, 0.02385, 0.0469]
[replicate=9] insertion: mean 0.1653 sd 0.1194
[replicate=9] kept: mean [0.2314, 0.08322, 0.4858] sd [0.0794, 0.04063, 0.2996]
[replicate=9] shares: mean [0.3494, 0.2712, 0.1897, 0.1897] sd [0.1277, 0.1335, 0.122, 0.1181]
```

```{experiment} unadjusted_even_replicates
:hash: 7e82bb7fee57a745d4996f6f2822d3a25f01166c25819d1cfa9acb1328fec6ab
:program: 6dc49d4f0d4226263cd6d1e63852fc3194711303710fae2b36f1130fb6992831
[replicate=0] deletion: mean [0.285, 0.2756, 0.4787] sd [0.04339, 0.0451, 0.09768]
[replicate=0] insertion: mean 0.02605 sd 0.01245
[replicate=0] kept: mean [0.1389, 0.07863, 0.4858] sd [0.05501, 0.03589, 0.2996]
[replicate=0] shares: mean [0.2632, 0.3909, 0.1497, 0.1963] sd [0.1313, 0.1538, 0.1133, 0.1224]
[replicate=1] deletion: mean [0.3492, 0.322, 0.5985] sd [0.04664, 0.04722, 0.09441]
[replicate=1] insertion: mean 0.02443 sd 0.01265
[replicate=1] kept: mean [0.1992, 0.1284, 0.4858] sd [0.06536, 0.04418, 0.2996]
[replicate=1] shares: mean [0.3491, 0.343, 0.1195, 0.1884] sd [0.1235, 0.1374, 0.09461, 0.1096]
[replicate=2] deletion: mean [0.2548, 0.2459, 0.7921] sd [0.04159, 0.04356, 0.07792]
[replicate=2] insertion: mean 0.01862 sd 0.0106
[replicate=2] kept: mean [0.1258, 0.1988, 0.4858] sd [0.05202, 0.04777, 0.2996]
[replicate=2] shares: mean [0.3917, 0.1297, 0.2863, 0.1922] sd [0.1477, 0.09913, 0.1471, 0.1316]
[replicate=3] deletion: mean [0.2507, 0.3526, 0.4353] sd [0.04114, 0.04837, 0.09748]
[replicate=3] insertion: mean 0.02145 sd 0.01133
[replicate=3] kept: mean [0.127, 0.1475, 0.4858] sd [0.05175, 0.04598, 0.2996]
[replicate=3] shares: mean [0.5233, 0.07209, 0.2177, 0.187] sd [0.1461, 0.0748, 0.1282, 0.1221]
[replicate=4] deletion: mean [0.3768, 0.2964, 0.4376] sd [0.04758, 0.046, 0.09778]
[replicate=4] insertion: mean 0.02021 sd 0.0115
[replicate=4] kept: mean [0.1473, 0.1257, 0.4858] sd [0.0623, 0.04202, 0.2996]
[replicate=4] shares: mean [0.3842, 0.2025, 0.2218, 0.1915] sd [0.148, 0.1243, 0.1347, 0.1255]
[replicate=5] deletion: mean [0.4071, 0.331, 0.5987] sd [0.04863, 0.04756, 0.0944]
[replicate=5] insertion: mean 0.02279 sd 0.01209
[replicate=5] kept: mean [0.09319, 0.1371, 0.4858] sd [0.06037, 0.04754, 0.2996]
[replicate=5] shares: mean [0.4477, 0.1333, 0.2169, 0.2022] sd [0.1944, 0.1301, 0.1573, 0.1502]
[replicate=6] deletion: mean [0.3138, 0.318, 0.6795] sd [0.04479, 0.04691, 0.08963]
[replicate=6] insertion: mean 0.01723 sd 0.01072
[replicate=6] kept: mean [0.151, 0.1469, 0.4858] sd [0.05857, 0.0457, 0.2996]
[replicate=6] shares: mean [0.3217, 0.1744, 0.3109, 0.193] sd [0.1396, 0.1074, 0.1502, 0.1327]
[replicate=7] deletion: mean [0.2398, 0.2181, 0.6372] sd [0.04033, 0.04145, 0.0923]
[replicate=7] insertion: mean 0.02075 sd 0.01092
[replicate=7] kept: mean [0.206, 0.1056, 0.4858] sd [0.05733, 0.03637, 0.2996]
[replicate=7] shares: mean [0.5551, 0.08907, 0.1804, 0.1754] sd [0.1184, 0.0694, 0.1021, 0.09991]
[replicate=8] deletion: mean [0.3495, 0.2993, 0.4778] sd [0.04671, 0.04629, 0.0976]
[replicate=8] insertion: mean 0.02727 sd 0.01304
[replicate=8] kept: mean [0.1989, 0.1717, 0.4858] sd [0.06467, 0.04768, 0.2996]
[replicate=8] shares: mean [0.3856, 0.31, 0.1165, 0.188] sd [0.131, 0.1357, 0.09377, 0.1093]
[replicate=9] deletion: mean [0.3498, 0.3004, 0.5167] sd [0.04638, 0.04624, 0.09691]
[replicate=9] insertion: mean 0.01985 sd 0.01195
[replicate=9] kept: mean [0.2178, 0.07001, 0.4858] sd [0.06899, 0.03336, 0.2996]
[replicate=9] shares: mean [0.3985, 0.2409, 0.1768, 0.1838] sd [0.1231, 0.1177, 0.1097, 0.1075]
```

The table reports the mean of the ten posterior means under each vocabulary,
with their sample standard deviation in parentheses. The final column gives
the difference between these means and its standard error (SE). We draw the
two sets of replicates with different seeds and treat them as independent.

| Parameter | Fit | Skewed | Even | Skewed minus even |
| --- | --- | --- | --- | --- |
| vowel deletion | adjusted | 0.091 (0.026) | 0.112 (0.032) | $-0.021$ (SE 0.013) |
| vowel deletion | unadjusted | 0.358 (0.047) | 0.318 (0.058) | 0.040 (SE 0.023) |
| consonant deletion | adjusted | 0.113 (0.024) | 0.108 (0.026) | 0.006 (SE 0.011) |
| consonant deletion | unadjusted | 0.301 (0.032) | 0.296 (0.040) | 0.005 (SE 0.016) |
| vowel substitution | adjusted | 0.175 (0.051) | 0.146 (0.039) | 0.029 (SE 0.020) |
| vowel substitution | unadjusted | 0.118 (0.026) | 0.109 (0.030) | 0.009 (SE 0.012) |
| consonant substitution | adjusted | 0.139 (0.045) | 0.149 (0.050) | $-0.010$ (SE 0.021) |
| consonant substitution | unadjusted | 0.087 (0.026) | 0.092 (0.029) | $-0.005$ (SE 0.012) |
| insertion | adjusted | 0.228 (0.090) | 0.206 (0.068) | 0.022 (SE 0.036) |
| insertion | unadjusted | 0.024 (0.005) | 0.022 (0.003) | 0.002 (SE 0.002) |
| tone share | adjusted | 0.513 (0.159) | 0.456 (0.115) | 0.057 (SE 0.062) |
| tone share | unadjusted | 0.567 (0.146) | 0.498 (0.106) | 0.070 (SE 0.057) |

We find three patterns across the replicates. First, the adjusted deletion
estimates average between 0.091 and 0.113, close to the generating probability
of 0.10. The unadjusted estimates average between 0.296 and 0.358. The difference
in unadjusted vowel deletion between vocabularies is 0.263 in the first two draws
and 0.040 (SE 0.023) across the replicates. The corresponding difference for
consonants across replicates is smaller (0.005, SE 0.016).

To assess whether the reduction in estimated deletion is greater under the skewed vocabulary,
we subtract the adjusted estimate from the unadjusted estimate within each replicate
and compute the standard error across replicates of these paired differences.
For vowels, the mean reduction in estimated deletion is 0.267 under the skewed
vocabulary and 0.206 under the even one, a difference of 0.061 (SE 0.012). For
consonants, the reductions are nearly identical (0.187 and 0.188). Thus the
prediction that the adjustment matters more under the skewed vocabulary appears
to hold for vowel deletion, though the two vocabularies also differ in their
stopping probabilities.

Second, the adjusted estimates of substitution average between 0.139 and
0.175, near the generating probability of 0.15. For insertion, the estimates
under both vocabularies average more than twice the generating probability of
0.10 in the adjusted fits and less than a quarter of it in the unadjusted
fits.

Third, the estimated tone share is higher under the skewed vocabulary by 0.057
(SE 0.062) for the adjusted fit and 0.070 (SE 0.057) for the unadjusted fit.
This difference amounts to about one standard error in each case, leaving the
effect of the vocabulary on the tone share uncertain at this sample size.

For the second comparison, we keep the skewed vocabulary and vary the number of
utterances that its counts come from. Under the smoothed unigram of
[the preference chapter](../../transcription_eval/transcription_eval/preference.qvr.md), reducing this number
from 75 to 15 lowers the probability of ending from $76/387 \approx 0.20$ to
$16/327 \approx 0.05$. We draw one more set of 48 transcriptions under this
preference and fit it as before.

```qvr
export define stopping_preference(utterances : Real) : Pref.Preference !{} =
    let lim <- Study.limits()
    let total <- Study.pieces.weight(Study.pieces.any0, {}, lim)
    let size <- Study.tokens.weight(Study.tokens.any0, {}, lim)
    let alpha <- Study.smoothing()
    Pref.preference_weights(total, size, utterances, alpha)

export define long_truth(utterances : Real) : M.channel.Weights !{} =
    let p <- M.example_perception()
    let q <- stopping_preference(utterances)
    M.channel_weights(p.copy, p.delete, p.insert, p.substitute, p.stop, q)

export define simulate_long(messages : String[Fin 48]) : R.Recording[Fin 48] !{random} =
    let w <- long_truth(15.0)
    let lim <- Study.limits()
    let rs <- traverse(messages, m -> drawn_skewed(m, w, lim))
    return rs

export define long_weights[c : Nat, k : Nat](insertion : Real, deletion : Real[Fin c], kept : Real[Fin c], shares : Real[Fin k]) : R.trusted.Weights !{} =
    let table <- Study.symbols()
    let inserted <- M.uniform(table)
    let p <- M.perception(table, insertion, inserted, deletion, (1.0 - deletion) * kept, shares)
    let q <- stopping_preference(15.0)
    M.channel_weights(p.copy, p.delete, p.insert, p.substitute, p.stop, q)

export program fit_trusted_long[n : Nat](recordings : R.Recording[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- long_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let scores <- traverse(recordings, r -> R.scored(r, w, lim))
    let total = fold(scores, 0.0, acc -> s -> acc + weight_value(s))
    score likelihood = total
    return insertion
```

```qvr
experiment draw_long
    program simulate_long
    data messages <- "../data/messages.json"
    infer sample
    seed 13

experiment adjusted_long
    program fit_trusted_long
    data recordings <- experiment draw_long
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment unadjusted_long
    program fit_unadjusted
    data recordings <- experiment draw_long
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

**Lower stopping probability, adjusted fit**

```{experiment} adjusted_long
:hash: 52f14ed912aa6ad2cf8f7521eb0c62c75a7c468886fd201ddc006f22aa2aede0
:program: 420373cc6d9ee24e772f4e995a16967bdfd1e5a3611138fcd365cfca64e95a63
deletion: mean [0.06054, 0.1199, 0.245] sd [0.01508, 0.02836, 0.07893]
insertion: mean 0.1699 sd 0.09666
kept: mean [0.143, 0.06804, 0.4858] sd [0.06633, 0.03826, 0.2996]
shares: mean [0.4307, 0.285, 0.0869, 0.1975] sd [0.147, 0.1491, 0.08768, 0.1204]
```

**Lower stopping probability, unadjusted fit**

```{experiment} unadjusted_long
:hash: be8a9ef0d5911a320d6320ad5bab2b713368e2c9f779f26706b1b5dfe9458882
:program: 6dc49d4f0d4226263cd6d1e63852fc3194711303710fae2b36f1130fb6992831
deletion: mean [0.2815, 0.2747, 0.5997] sd [0.04312, 0.04488, 0.09451]
insertion: mean 0.02171 sd 0.01134
kept: mean [0.1602, 0.05886, 0.4858] sd [0.05703, 0.03068, 0.2996]
shares: mean [0.5166, 0.2196, 0.07691, 0.1869] sd [0.1354, 0.124, 0.07711, 0.1066]
```

With the lower stopping probability, the recognizer produces 141 symbols across
the 48 recordings, compared with 110 in the first draw under the skewed vocabulary.
Both sets of references contain 203 symbols, counting word boundaries. The unadjusted
estimate of vowel deletion falls from 0.566 to 0.282, and that of consonant deletion
from 0.380 to 0.275. Both estimates are still well above 0.10.

The adjusted estimate of vowel deletion also falls, from 0.224 to 0.061
(posterior standard deviation 0.015). The estimate of consonant deletion changes
from 0.113 to 0.120. For consonant substitution, the adjusted estimate is
0.060 (posterior standard deviation 0.034), about two and a half posterior
standard deviations below the generating probability of 0.15.

Why might the unadjusted fit still overestimate deletion? Every tokenization
ends once, so the factor for ending cancels when we normalize the channel for a
given message. Reducing the number of utterances multiplies each token's weight
by $387/327$, increasing the weight of a tokenization of length $k$ relative to the
empty tokenization by $(387/327)^k$. Each additional token still contributes a
factor less than one.

To estimate how much of the change in deletion is due to this manipulation,
we would need repeated draws at the lower stopping probability as well.
