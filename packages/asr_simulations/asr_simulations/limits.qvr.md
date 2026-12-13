# Approximations

We ask how the results depend on the query limits and the posterior approximation.
Each path sum is subject to the resource limits of [the example
study](../../transcription_eval/transcription_eval/example_study.qvr.md). The
recognizer chapter's example fit approximates the posterior over the perception
parameters with a mean-field normal guide estimated by variational inference
for 300 steps.

## Resource limits

The limits bound the number of states a query can build, the number of arcs it
can examine, and the size of the insertion cycles it can close. A query that
exceeds a limit is refused. Every query that runs computes the full path sum,
which has the same value for any limits that permit the query to run.

To check this property, we compute the normalizer of [the finite-state
representation](../../transcription_eval/transcription_eval/machines.qvr.md) for two
messages. The normalizer uses a cyclic machine, and for each message we compare
the value at the study's limits with the value when all three limits are
sixteen times as large.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
link StudyData = transcription_eval.example_study
import transcription_eval.machines as M
import transcription_eval.recognizer as R

export define large_limits() : S.Limits !{} =
    return {states = 3200000, work = 64000000, closure = 4096}

export define normalizer_under(m : String, lim : S.Limits) : Real !{} =
    let w <- M.example_channel()
    M.channel.weight(M.channel.tape0(m), M.channel.any1, w, lim)

export define normalizer_ratio(m : String) : Real !{} =
    let small <- Study.limits()
    let large <- large_limits()
    let a <- normalizer_under(m, small)
    let b <- normalizer_under(m, large)
    return a / b
```

```qvr example
expect normalizer_ratio("bá#ki") == 1.0 within 1e-12
expect normalizer_ratio("ba#kiba") == 1.0 within 1e-12
```

The limits thus determine whether a query can run and how much time it can
take. A study with a larger vocabulary or longer messages raises `states` and
`work`. A model that writes a symbol in more than one way raises `closure`, as
in [the conventions simulation](conventions.qvr.md).

## The posterior approximation

The example fit of [the recognizer
chapter](../../transcription_eval/transcription_eval/recognizer.qvr.md) uses a
mean-field normal guide estimated in 300 steps. We fit the same recordings with
four times as many steps and then draw samples from the posterior with the
no-U-turn sampler, which bypasses the guide.

```qvr
experiment longer_fit
    program R.fit_trusted
    data recordings <- "../data/recordings.json"
    infer svi(steps = 1200, learning_rate = 0.05, draws = 200)
    seed 5

experiment sampled_fit_chains
    program R.fit_trusted
    data recordings <- "../data/recordings.json"
    infer nuts(warmup = 200, draws = 300, chains = 4)
    seed 6

experiment sampled_fit
    program R.fit_trusted
    data recordings <- "../data/recordings.json"
    infer nuts(warmup = 200, draws = 200, chains = 1)
    seed 5
```

We compare these runs using the draws obtained with Quivers `6ffebc425`
and ArcWeight `9b0a42b`. All the fits use the same 48 recordings. We
compute the probabilities of the three kinds of vowel substitution by
[normalizing the weights](../../../examples/asr/synthetic/asr_example/substitutions.qvr.md) at each
posterior draw.

### Increasing the number of optimization steps

```{experiment} longer_fit
:hash: f71938f9de40bbfe1e80c64f2802d04b77c0819996cf05cc2cf4eb59bdaf5634
:program: 15820ed924eda73502c57aa4e003971c121ce05404cabf0f298a97fde0751129
:data: recordings@blake3:7ea0f4421c4e6cc4188a5778ca78a125d8d4b8e4adee8eaae4f86cc57ba1628f
deletion: mean [0.07044, 0.06758, 0.1238] sd [0.01939, 0.01899, 0.05405]
insertion: mean 0.06826 sd 0.07979
kept: mean [0.1881, 0.1445, 0.4876] sd [0.0646, 0.03773, 0.2816]
shares: mean [0.3988, 0.1447, 0.2595, 0.197] sd [0.1475, 0.1244, 0.1539, 0.1397]
```

Increasing the number of steps from 300 to 1,200 leaves the estimate of
vowel deletion at 0.070. The estimate of consonant deletion falls from
0.080 to 0.068 and that of insertion from 0.086 to 0.068. Among vowel
substitutions, the posterior mean proportion that change tone alone rises
from 0.471 to 0.502 and its posterior standard deviation from 0.140 to 0.171.

Both fits use the same family of approximating distributions. To assess
how closely they approximate the posterior, we compare them with four
chains of 300 draws each after 200 warmup iterations.

### Sampling from the posterior

```{experiment} sampled_fit_chains
:hash: ee3700b83cf2088eabe354274b160591abd45bacfbf0d8f390936753e4fb1db1
:program: 15820ed924eda73502c57aa4e003971c121ce05404cabf0f298a97fde0751129
:data: recordings@blake3:7ea0f4421c4e6cc4188a5778ca78a125d8d4b8e4adee8eaae4f86cc57ba1628f
deletion: mean [0.07539, 0.07942, 0.1211] sd [0.0192, 0.02052, 0.04815]
insertion: mean 0.07707 sd 0.07519
kept: mean [0.1915, 0.1592, 0.4955] sd [0.06068, 0.05335, 0.277]
shares: mean [0.3519, 0.1256, 0.2786, 0.2439] sd [0.1348, 0.09219, 0.1245, 0.1803]
```

For the sampled parameters, the largest rank-normalized split $\hat R$ is
1.016 and the effective sample sizes for the means range from 454 to 699.
The chains accept between 0.91 and 0.93 of the proposals, with no divergent
transitions. For the three conditional probabilities, the Monte Carlo
standard errors of the means and standard deviations are all below 0.005.

Table 1 gives the posterior means and standard deviations of the
probabilities conditional on a vowel substitution.

| Change | 300 steps | 1,200 steps | Four chains |
| --- | --- | --- | --- |
| Tone alone | 0.471 (0.140) | 0.502 (0.171) | 0.465 (0.134) |
| Quality alone | 0.148 (0.110) | 0.182 (0.152) | 0.167 (0.115) |
| Tone and quality | 0.381 (0.146) | 0.316 (0.171) | 0.368 (0.134) |

The three posterior standard deviations from the shorter variational fit
are within 0.012 of those from the four chains. The longer fit gives a
larger standard deviation for each probability, by about 0.037. Thus,
on these recordings, the estimates of posterior spread after 1,200 steps
differ more from the four-chain estimates than do those after 300 steps.

For comparison, the single chain of 200 draws below gives a standard
deviation of 0.153 for the probability that both tone and quality change,
with a Monte Carlo standard error of 0.011. With four chains the estimate
is 0.134 and its standard error is 0.005.

```{experiment} sampled_fit
:hash: c2b0af3fb4f287f92f1f6946060d607cfa9e5a6fbf81eb75f32453e6013072c9
:program: 15820ed924eda73502c57aa4e003971c121ce05404cabf0f298a97fde0751129
:data: recordings@blake3:7ea0f4421c4e6cc4188a5778ca78a125d8d4b8e4adee8eaae4f86cc57ba1628f
deletion: mean [0.07837, 0.07687, 0.1241] sd [0.01577, 0.02053, 0.04528]
insertion: mean 0.08996 sd 0.07363
kept: mean [0.1867, 0.1578, 0.4747] sd [0.06203, 0.05985, 0.2806]
shares: mean [0.3559, 0.1349, 0.2879, 0.2213] sd [0.1341, 0.1142, 0.134, 0.1666]
```
