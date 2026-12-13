<!-- draft. one draw per noise level and candidate count. Future replicated fits
     can follow the recovery chapter's design. -->

# The two objectives

The [recognizer chapter](../../transcription_eval/transcription_eval/recognizer.qvr.md) predicts that the expected objective
$\mathcal{L}_\text{exp}$ yields higher estimates of the recognizer's error probabilities than
the marginal objective $\mathcal{L}_\text{marg}$. The objectives coincide when a trusted
reference determines the message, so the difference may grow with reference noise. We fit the
recognizer under both objectives using the same recordings at each of three noise levels. We
then vary the number of sampled messages at the highest noise level to assess the approximation
to the marginal objective.

## Design

For each recording, we draw the recognizer's transcription from its channel at
the generating values of [the simulation design](index.qvr.md). We draw a
reference transcription at noise level $\nu$ from the channel of [the references
chapter](../../transcription_eval/transcription_eval/references.qvr.md), then draw
four messages from the posterior given that reference transcription.

The reference transcriber inserts and deletes with probability $\nu$ and
substitutes with probability $1.5\nu$, using the shares of the recognizer's
perception component. Thus at $\nu = 0.10$ the reference transcriber is as
noisy as the recognizer. We compute the posterior using the study's message
prior and the known reference channel at that noise level.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
link StudyData = transcription_eval.example_study
import transcription_eval.machines as M
import transcription_eval.recognizer as R
import transcription_eval.references as Ref

export record Noisy {reference : String, recognized : String, candidates : String[Fin 4]}

export define reference_perception(noise : Real) : Ref.reference.Weights !{} =
    let table <- Study.symbols()
    let inserted <- M.uniform(table)
    let p <- M.perception(table, noise, inserted, [noise, noise, noise], [1.5 * noise, 1.5 * noise, 0.0], [0.5, 0.3, 0.2, 1.0])
    return {copy = p.copy, delete = p.delete, insert = p.insert, substitute = p.substitute, stop = p.stop}

export define reference_posterior(noise : Real) : Ref.posterior.Weights !{} =
    let p <- reference_perception(noise)
    let q <- Ref.prior_weights()
    return {copy = p.copy, delete = p.delete, insert = p.insert, substitute = p.substitute, stop = p.stop, per_count = q.per_count, per_token = q.per_token, end = q.end}

define candidate(t : String, v : Ref.posterior.Weights, lim : S.Limits) : String !{random} =
    let path <- Ref.posterior.sample(Ref.posterior.any0, Ref.posterior.tape1(t), v, lim)
    let m <- Ref.posterior.text0(path.tape0)
    return m

define drawn_noisy(m : String, noise : Real, w : M.channel.Weights, lim : S.Limits) : Noisy !{random} =
    let p <- reference_perception(noise)
    let v <- reference_posterior(noise)
    let written <- Ref.reference.sample(Ref.reference.tape0(m), Ref.reference.any1, p, lim)
    let t <- Ref.reference.text1(written.tape1)
    let heard <- M.channel.sample(M.channel.tape0(m), M.channel.any1, w, lim)
    let h <- M.channel.text1(heard.tape1)
    let cs <- traverse([0, 1, 2, 3], i -> candidate(t, v, lim))
    return {reference = t, recognized = h, candidates = cs}

export define simulate_noisy(messages : String[Fin 48], noise : Real) : Noisy[Fin 48] !{random} =
    let w <- M.example_channel()
    let lim <- Study.limits()
    let rs <- traverse(messages, m -> drawn_noisy(m, noise, w, lim))
    return rs
```

We estimate both objectives using the four messages $\mathbf{m}_i^{(1)}, \ldots,
\mathbf{m}_i^{(4)}$ drawn for each recording. As in the recognizer chapter, we use
the log of the mean likelihood for the marginal objective and the mean
log-likelihood for the expected objective.

$$\widehat{\mathcal{L}}_\text{marg}(\theta) = \sum_i \log \frac{1}{4} \sum_{s=1}^{4} \text{channel}_{\text{ASR},\theta}(\mathbf{h}_i \mid \mathbf{m}_i^{(s)}) \qquad \widehat{\mathcal{L}}_\text{exp}(\theta) = \sum_i \frac{1}{4} \sum_{s=1}^{4} \log \text{channel}_{\text{ASR},\theta}(\mathbf{h}_i \mid \mathbf{m}_i^{(s)})$$

```qvr
object Out : Real 1

define candidate_scores(r : Noisy, w : M.channel.Weights, lim : S.Limits) : Real[Fin 4] !{} =
    let scores <- traverse(r.candidates, m -> M.channel.log_prob(M.channel.tape0(m), M.channel.tape1(r.recognized), w, lim))
    return map(scores, s -> weight_value(s))

define marginal_term(r : Noisy, w : M.channel.Weights, lim : S.Limits) : Real !{} =
    let scores <- candidate_scores(r, w, lim)
    return log(sum(map(scores, s -> exp(s))) / 4.0)

define expected_term(r : Noisy, w : M.channel.Weights, lim : S.Limits) : Real !{} =
    let scores <- candidate_scores(r, w, lim)
    return sum(scores) / 4.0

export program fit_marginal[n : Nat](recordings : Noisy[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- R.recognizer_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let terms <- traverse(recordings, r -> marginal_term(r, w, lim))
    let total = fold(terms, 0.0, acc -> x -> acc + x)
    score likelihood = total
    return insertion

export program fit_expected[n : Nat](recordings : Noisy[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- R.recognizer_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let terms <- traverse(recordings, r -> expected_term(r, w, lim))
    let total = fold(terms, 0.0, acc -> x -> acc + x)
    score likelihood = total
    return insertion
```

```qvr
experiment draw_noisy
    program simulate_noisy
    data messages <- "../data/messages.json"
    sweep noise in [0.02, 0.06, 0.1]
    infer sample
    seed 41

experiment marginal_fits
    program fit_marginal
    data recordings <- experiment draw_noisy
    sweep noise in [0.02, 0.06, 0.1]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment expected_fits
    program fit_expected
    data recordings <- experiment draw_noisy
    sweep noise in [0.02, 0.06, 0.1]
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

## Results

The entries of each plate correspond to vowels, consonants, and the word
boundary, in that order. The first block gives the fit under the marginal
objective at each noise level.

```{experiment} marginal_fits
:hash: 93005f1a2e88d55f89091a1512cad7dbe34e06d19501bb999b55ad446642af3d
:program: 1e3ce61a1ea448a37186c99df12fe5927080c766a06c871f0fde5430d74f09f9
[noise=0.02] deletion: mean [0.1106, 0.1366, 0.1912] sd [0.02385, 0.02983, 0.06793]
[noise=0.02] insertion: mean 0.3309 sd 0.1467
[noise=0.02] kept: mean [0.217, 0.1469, 0.4858] sd [0.09551, 0.06186, 0.2996]
[noise=0.02] shares: mean [0.4051, 0.2707, 0.1282, 0.1959] sd [0.157, 0.1508, 0.1105, 0.1255]
[noise=0.06] deletion: mean [0.1199, 0.158, 0.2418] sd [0.02566, 0.03443, 0.08324]
[noise=0.06] insertion: mean 0.5106 sd 0.1654
[noise=0.06] kept: mean [0.2292, 0.2625, 0.4858] sd [0.1066, 0.07801, 0.2996]
[noise=0.06] shares: mean [0.5225, 0.1959, 0.08242, 0.1992] sd [0.1749, 0.1433, 0.08791, 0.1259]
[noise=0.1] deletion: mean [0.1308, 0.162, 0.2735] sd [0.0274, 0.03551, 0.09685]
[noise=0.1] insertion: mean 0.5675 sd 0.1752
[noise=0.1] kept: mean [0.3639, 0.2842, 0.4858] sd [0.1234, 0.08173, 0.2996]
[noise=0.1] shares: mean [0.4813, 0.2572, 0.06612, 0.1953] sd [0.1585, 0.1467, 0.07222, 0.1173]
```

We use the same recordings to fit the expected objective at each noise level.

```{experiment} expected_fits
:hash: bf32018b8f7a049c35b869c7c1a34af95b3d2dd72dd419b85cb4ba3d45f6f02b
:program: f4dc60f98ee6ebce86b55d4e412efdb80e425aaeb75f7947a8165c1b389cef65
[noise=0.02] deletion: mean [0.1127, 0.141, 0.2118] sd [0.02442, 0.03079, 0.07442]
[noise=0.02] insertion: mean 0.4348 sd 0.1579
[noise=0.02] kept: mean [0.2335, 0.1618, 0.4858] sd [0.09525, 0.06154, 0.2996]
[noise=0.02] shares: mean [0.4317, 0.2599, 0.1136, 0.1947] sd [0.156, 0.1477, 0.1024, 0.1224]
[noise=0.06] deletion: mean [0.1409, 0.1718, 0.2949] sd [0.02979, 0.03682, 0.0999]
[noise=0.06] insertion: mean 0.7263 sd 0.1619
[noise=0.06] kept: mean [0.2937, 0.2995, 0.4858] sd [0.1089, 0.07575, 0.2996]
[noise=0.06] shares: mean [0.4832, 0.2421, 0.07839, 0.1963] sd [0.1653, 0.148, 0.08275, 0.1212]
[noise=0.1] deletion: mean [0.1636, 0.1823, 0.398] sd [0.03483, 0.039, 0.1338]
[noise=0.1] insertion: mean 0.8297 sd 0.1377
[noise=0.1] kept: mean [0.4317, 0.339, 0.4858] sd [0.1158, 0.0784, 0.2996]
[noise=0.1] shares: mean [0.5012, 0.2329, 0.07545, 0.1905] sd [0.1556, 0.1387, 0.07813, 0.1143]
```

The generating insertion and deletion probabilities are 0.10, and the substitution
probability for vowels and consonants is 0.15. We find two patterns. First, the posterior mean
insertion probability under the expected objective rises from 0.435 to 0.726 to 0.830 across
the three noise levels. Its excess over the marginal estimate grows from 0.104 to 0.216 to
0.262. The expected objective also gives higher posterior mean deletion probabilities in each
class and higher substitution probabilities for vowels and consonants at each noise level.
We compute each substitution probability by multiplying `kept` by the probability of
surviving deletion within each posterior draw.

Second, the marginal estimate of insertion is 0.331 at the lowest noise level and rises to
0.568 at the highest. The intended message appears among the four candidates for 38, 20, and
13 of the 48 recordings as noise increases. This pattern suggests that sampling four messages per reference
contributes to the gap between the marginal insertion estimate and its generating value.

## More samples per recording

To assess this possibility, we compare fits of the marginal objective with four, sixteen, and
sixty-four messages sampled from each reference posterior. We hold the 48 pairs of
reference and recognizer transcriptions fixed at $\nu = 0.10$ and use separately seeded draws for the
three candidate counts.

```qvr
export record Noisy16 {reference : String, recognized : String, candidates : String[Fin 16]}

define widened(r : Noisy, v : Ref.posterior.Weights, lim : S.Limits) : Noisy16 !{random} =
    let cs <- traverse([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], i -> candidate(r.reference, v, lim))
    return {reference = r.reference, recognized = r.recognized, candidates = cs}

export define widen(recordings : Noisy[Fin 48], noise : Real) : Noisy16[Fin 48] !{random} =
    let v <- reference_posterior(noise)
    let lim <- Study.limits()
    let rs <- traverse(recordings, r -> widened(r, v, lim))
    return rs

define candidate_scores16(r : Noisy16, w : M.channel.Weights, lim : S.Limits) : Real[Fin 16] !{} =
    let scores <- traverse(r.candidates, m -> M.channel.log_prob(M.channel.tape0(m), M.channel.tape1(r.recognized), w, lim))
    return map(scores, s -> weight_value(s))

define marginal_term16(r : Noisy16, w : M.channel.Weights, lim : S.Limits) : Real !{} =
    let scores <- candidate_scores16(r, w, lim)
    return log(sum(map(scores, s -> exp(s))) / 16.0)

export program fit_marginal16[n : Nat](recordings : Noisy16[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- R.recognizer_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let terms <- traverse(recordings, r -> marginal_term16(r, w, lim))
    let total = fold(terms, 0.0, acc -> x -> acc + x)
    score likelihood = total
    return insertion
```

```qvr
experiment draw_noisy_high
    program simulate_noisy
    data messages <- "../data/messages.json"
    fix noise = 0.1
    infer sample
    seed 41

experiment widened_high
    program widen
    data recordings <- experiment draw_noisy_high
    fix noise = 0.1
    infer sample
    seed 43

experiment marginal_high_4
    program fit_marginal
    data recordings <- experiment draw_noisy_high
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5

experiment marginal_high_16
    program fit_marginal16
    data recordings <- experiment widened_high
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

To see whether increasing the candidate count beyond sixteen changes the fit,
we draw sixty-four messages from each reference posterior for the same
recordings.

```qvr
export record Noisy64 {reference : String, recognized : String, candidates : String[Fin 64]}

define widened64(r : Noisy, v : Ref.posterior.Weights, lim : S.Limits) : Noisy64 !{random} =
    let cs <- traverse([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63], i -> candidate(r.reference, v, lim))
    return {reference = r.reference, recognized = r.recognized, candidates = cs}

export define widen64(recordings : Noisy[Fin 48], noise : Real) : Noisy64[Fin 48] !{random} =
    let v <- reference_posterior(noise)
    let lim <- Study.limits()
    let rs <- traverse(recordings, r -> widened64(r, v, lim))
    return rs

define candidate_scores64(r : Noisy64, w : M.channel.Weights, lim : S.Limits) : Real[Fin 64] !{} =
    let scores <- traverse(r.candidates, m -> M.channel.log_prob(M.channel.tape0(m), M.channel.tape1(r.recognized), w, lim))
    return map(scores, s -> weight_value(s))

define marginal_term64(r : Noisy64, w : M.channel.Weights, lim : S.Limits) : Real !{} =
    let scores <- candidate_scores64(r, w, lim)
    return log(sum(map(scores, s -> exp(s))) / 64.0)

export program fit_marginal64[n : Nat](recordings : Noisy64[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- R.recognizer_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let terms <- traverse(recordings, r -> marginal_term64(r, w, lim))
    let total = fold(terms, 0.0, acc -> x -> acc + x)
    score likelihood = total
    return insertion

experiment widened_high_64
    program widen64
    data recordings <- experiment draw_noisy_high
    fix noise = 0.1
    infer sample
    seed 44

experiment marginal_high_64
    program fit_marginal64
    data recordings <- experiment widened_high_64
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

The first fit uses four messages per recording.

```{experiment} marginal_high_4
:hash: c0eab7b62ab5c7cfe3be99e29e898da9a4656ce7dc304757654f2fd3a51f2b22
:program: 1e3ce61a1ea448a37186c99df12fe5927080c766a06c871f0fde5430d74f09f9
deletion: mean [0.1308, 0.162, 0.2735] sd [0.0274, 0.03551, 0.09685]
insertion: mean 0.5675 sd 0.1752
kept: mean [0.3639, 0.2842, 0.4858] sd [0.1234, 0.08173, 0.2996]
shares: mean [0.4813, 0.2572, 0.06612, 0.1953] sd [0.1585, 0.1467, 0.07222, 0.1173]
```

The second fit uses sixteen messages per recording.

```{experiment} marginal_high_16
:hash: c8b777b1488b010d4dbf0daa90e9114286e960ac14009fd1b1d63151ae57929b
:program: 9d7d1e8854096e5ad3d7bd702872ed3c25b4cba5f96aa34974b106cb995b64ce
deletion: mean [0.1187, 0.1526, 0.2127] sd [0.02595, 0.03415, 0.08962]
insertion: mean 0.4351 sd 0.1673
kept: mean [0.2704, 0.1948, 0.4858] sd [0.1318, 0.09428, 0.2996]
shares: mean [0.5217, 0.1861, 0.09308, 0.1992] sd [0.18, 0.1436, 0.09674, 0.1293]
```

The third fit uses sixty-four messages per recording.

```{experiment} marginal_high_64
:hash: a9b434086aae3e79ab4ea135503f1390879104d9d3f7e64ab00569526d8d901e
:program: 4a797033b9e7c958a23e39395f5380ad9e0d338261221fc7718bb99e90e83671
deletion: mean [0.1178, 0.1479, 0.1775] sd [0.02563, 0.03423, 0.08755]
insertion: mean 0.4339 sd 0.1684
kept: mean [0.2438, 0.1988, 0.4858] sd [0.1374, 0.09841, 0.2996]
shares: mean [0.4999, 0.1996, 0.0969, 0.2036] sd [0.1881, 0.1544, 0.1026, 0.1362]
```

The marginal estimate of insertion drops from 0.568 with four samples to 0.435 with sixteen
and 0.434 with sixty-four. The number of recordings whose candidates include the intended
message rises from 13 to 20 to 28 out of 48. With more candidates, both insertion estimates move toward the generating
value of 0.10, though they still exceed it. Each candidate count uses one set
of draws, so the comparison leaves open how much the estimate would vary across
seeds.
