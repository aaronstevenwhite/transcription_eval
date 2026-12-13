# Fitting the perception component

The recognizer's perception component is fitted against the message posterior. When a trusted
reference fixes the message, the fit uses one conditional likelihood per recording. With
noisy references, we consider both the marginal likelihood and the expected log-likelihood.
We give the posterior over the fitted parameters and describe how the model changes when
the reading of the recognizer's transcriptions is unknown.

## The parameterized channel

We write $\theta$ for the parameters of the perception component and $\mathbf{h}_i$ for the
recognizer's transcription of recording $i$. With the preference held fixed, the recognizer's
channel is

$$\text{channel}_{\text{ASR},\theta}(\mathbf{h} \mid \mathbf{m}) = \frac{\text{perceive}_{\text{ASR},\theta}(\text{read}(\mathbf{h}) \mid \mathbf{m})\, \text{prefer}^*(\mathbf{h})}{Z_\theta(\mathbf{m})} \qquad Z_\theta(\mathbf{m}) = \sum_{\mathbf{u} \in \Gamma^{**}} \text{perceive}_{\text{ASR},\theta}(\text{read}(\mathbf{u}) \mid \mathbf{m})\, \text{prefer}^*(\mathbf{u})$$

Every objective that compares values of $\theta$ retains the denominator $Z_\theta(\mathbf{m})$,
since it depends on both $\theta$ and the message.

## A trusted reference

With a trusted reference, the message of recording $i$ is known to be
$\mathbf{m}_i = \text{read}(\mathbf{t}_i)$, and the log-likelihood of the recognizer's
transcriptions is

$$\mathcal{L}(\theta) = \sum_i \left[\log \text{perceive}_{\text{ASR},\theta}(\text{read}(\mathbf{h}_i) \mid \mathbf{m}_i) + \log \text{prefer}^*(\mathbf{h}_i) - \log Z_\theta(\mathbf{m}_i)\right]$$

The first term is the logarithm of the path sum in the edit transducer restricted to the
message and the reading of the recognizer's transcription. The second term is fixed as
$\theta$ varies. The third is the logarithm of a path sum with the message fixed and the
transcription left free.

We compute the contribution of each recording to $\mathcal{L}$ as one query by composing
the reading in front of the channel. The first tape of the resulting machine is the reference
transcription, and the second tape is the recognizer's transcription. Since $\text{read}$ is
a function, the weight for a pair gives the channel's numerator at
$\mathbf{m}_i = \text{read}(\mathbf{t}_i)$, and leaving the second tape free gives
$Z_\theta(\mathbf{m}_i)$. The conditional log probability is the bracketed expression above.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
import transcription_eval.preference as Pref
import transcription_eval.machines as M

export relation trusted = compose(M.read, M.channel)

export record Recording {reference : String, recognized : String}

export define scored(r : Recording, w : trusted.Weights, lim : S.Limits) : LogWeight !{} =
    trusted.log_prob(trusted.tape0(r.reference), trusted.tape1(r.recognized), w, lim)
```

A study reads its recordings from a JSON array with the fields `reference` and `recognized`.
The weights and limits of {qvr:ref}`scored` are fixed across recordings, so we evaluate the
queries as one batch.

The edit distance between $\text{read}(\mathbf{h}_i)$ and $\mathbf{m}_i$ is a function of the
two observed strings, so it is constant with respect to $\theta$. It can define a measure
reported after the fit.

## Noisy references

When the references leave the message uncertain, we fit against the reference-only
posterior $q_i$. The conditional marginal likelihood averages the recognizer's likelihood
over messages before taking the logarithm.

$$\mathcal{L}_\text{marg}(\theta) = \sum_i \log \sum_{\mathbf{m} \in \Sigma^{**}} q_i(\mathbf{m})\, \text{channel}_{\text{ASR},\theta}(\mathbf{h}_i \mid \mathbf{m})$$

The second objective takes the posterior expectation of the log-likelihood.

$$\mathcal{L}_\text{exp}(\theta) = \sum_i \sum_{\mathbf{m} \in \Sigma^{**}} q_i(\mathbf{m}) \log \text{channel}_{\text{ASR},\theta}(\mathbf{h}_i \mid \mathbf{m})$$

By Jensen's inequality, $\mathcal{L}_\text{exp}(\theta) \leq \mathcal{L}_\text{marg}(\theta)$
for every $\theta$, with equality when each $q_i$ puts all of its mass on one message. The two
objectives thus coincide for a trusted reference and yield different estimators otherwise.

The expected objective scores the recognizer's transcription under every message that the
references leave open. This can attribute uncertainty in the references to the recognizer,
potentially increasing the fitted error probabilities. The objectives simulation tests this
prediction.

We use the marginal objective by default because it is the conditional likelihood under
the model. It incorporates the references through $q_i$.

For noisy references, the denominator $Z_\theta(\mathbf{m})$ depends on the candidate message,
so both objectives require path sums for each candidate. We approximate the posterior by
either renormalizing the probabilities of the $K$ most probable messages or drawing $S$
samples $\mathbf{m}_i^{(1)}, \ldots, \mathbf{m}_i^{(S)}$ from $q_i$. With samples, we estimate
the marginal objective using the mean likelihood across draws.

$$\widehat{\mathcal{L}}_\text{marg}(\theta) = \sum_i \log \frac{1}{S} \sum_{s=1}^{S} \text{channel}_{\text{ASR},\theta}(\mathbf{h}_i \mid \mathbf{m}_i^{(s)})$$

## Estimation

The prior $p(\theta)$ on the parameters plays the role of a regularizer in a penalized fit.
We report the posterior
$p(\theta \mid \{\mathbf{h}_i\}, \{q_i\}) \propto p(\theta) \exp \mathcal{L}_\text{marg}(\theta)$,
which we approximate by variational inference [@blei2017variational] or by the no-U-turn sampler
[@hoffman2014nuts]. The [error rates](measures.qvr.md) are functions of $\theta$ and the
reference-only posteriors $q_i$. We report a posterior mean and an interval for each rate.

In the trusted-reference fit of the perception component of [the machines chapter](machines.qvr.md),
$\theta$ comprises the insertion probability $\iota$, the deletion and substitution
probabilities $\delta_c$ and $\sigma_c$ for each class of symbols, and the shares of the
substitution classes that define $\rho$. We hold $\nu$ uniform over inserted symbols.

We use a uniform prior for $\iota$ and a Dirichlet(1, 1, 1) prior over the probabilities of
copying, substituting, and deleting in each class. Two Beta draws per class give the same
distribution, with one entry per class in the plate.

$$\delta_c \sim \text{Beta}(1, 2) \qquad u_c \sim \text{Beta}(1, 1) \qquad \sigma_c = (1 - \delta_c)\, u_c$$

The shares of the substitution classes have a uniform Dirichlet prior. If the symbols in
a class each allow only one class of substitution (e.g. each consonant in the example can
only be replaced by the other), the class's share cancels in $\rho$. Its value is then
determined only through the constraint that the shares sum to one.

```qvr
object Out : Real 1

export define recognizer_weights[c : Nat, k : Nat](insertion : Real, deletion : Real[Fin c], kept : Real[Fin c], shares : Real[Fin k]) : trusted.Weights !{} =
    let table <- Study.symbols()
    let inserted <- M.uniform(table)
    let p <- M.perception(table, insertion, inserted, deletion, (1.0 - deletion) * kept, shares)
    let q <- Pref.study_preference()
    M.channel_weights(p.copy, p.delete, p.insert, p.substitute, p.stop, q)

export program fit_trusted[n : Nat](recordings : Recording[Fin n]) : n -> Out
    let insertion <- sample Beta(concentration1=1.0, concentration0=1.0)
    let deletion : Study.Group <- sample Beta(concentration1=1.0, concentration0=2.0)
    let kept : Study.Group <- sample Beta(concentration1=1.0, concentration0=1.0)
    let shares <- sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0])
    let w <- recognizer_weights(insertion, deletion, kept, shares)
    let lim <- Study.limits()
    let scores <- traverse(recordings, r -> scored(r, w, lim))
    let total = fold(scores, 0.0, acc -> s -> acc + weight_value(s))
    score likelihood = total
    return insertion
```

An experiment fixes the data, inference method, and seed. For the example study, we fit
the recordings by variational inference with a mean-field normal guide.

```qvr
experiment example_fit
    link StudyData = transcription_eval.example_study
    program fit_trusted
    data recordings <- "../data/recordings.json"
    infer svi(steps = 300, learning_rate = 0.05, draws = 200)
    seed 5
```

The example study fixes one set of 48 recordings simulated under the
skewed vocabulary of the [recovery study](../../asr_simulations/asr_simulations/recovery.qvr.md).
The generating probabilities are 0.10 for insertion, 0.10 for deletion in
every class, and 0.15 for substitution of a vowel or consonant. Thus the
probability of substitution given survival is $0.15/0.9 \approx 0.167$.
Of the vowel substitutions, 0.5 change tone alone, 0.3 change quality
alone, and 0.2 change both.

```{experiment} example_fit
:hash: 9bf28c5038842687b0b0e8dfeb633aaa57a5753b513a4fa4f739e1aae7b6e336
:program: 085047e99678d07b24dc8807629b32dca7b8e8ec8970008d018a154de309cbeb
:data: recordings@blake3:7ea0f4421c4e6cc4188a5778ca78a125d8d4b8e4adee8eaae4f86cc57ba1628f
deletion: mean [0.07043, 0.08022, 0.1368] sd [0.0166, 0.02088, 0.05095]
insertion: mean 0.08636 sd 0.08616
kept: mean [0.1891, 0.1463, 0.4858] sd [0.07669, 0.0475, 0.2996]
shares: mean [0.3775, 0.1181, 0.3142, 0.1901] sd [0.1183, 0.08787, 0.1387, 0.1236]
```

We note three properties of the fit. First, the estimates of vowel and consonant deletion
and substitution given survival (`kept`) are within two posterior standard deviations of
the generating values. To compare kinds of vowel substitution, we [normalize the first
three weights](../../../examples/asr/synthetic/asr_example/substitutions.qvr.md) within
each posterior draw. The posterior means for a change of tone alone, quality alone, and
both are 0.471, 0.148, and 0.381, with corresponding standard deviations of 0.140, 0.110,
and 0.146.

Second, the study permits no substitutions of the word boundary, which corresponds to the
third entry of `kept`. Its posterior mean (0.486) and standard deviation (0.300) are close
to those of the uniform prior (0.5 and 0.289).

Third, these 48 recordings weakly constrain the insertion probability. Its posterior
standard deviation (0.086) is as large as its mean. The
[recovery study](../../asr_simulations/asr_simulations/recovery.qvr.md) examines how these
estimates vary over repeated draws of the transcriptions.

## Unknown reading

If the reading of the recognizer's transcriptions is unknown, we give the recognizer an
explicit writing transducer. We replace the term
$\text{perceive}_{\text{ASR},\theta}(\text{read}(\mathbf{h}) \mid \mathbf{m})$ in the channel
with the sum over perceived messages below.

$$\sum_{\mathbf{r} \in \Sigma^{**}} \text{perceive}_{\text{ASR},\theta}(\mathbf{r} \mid \mathbf{m})\, \text{write}_{\text{ASR},\theta}(\mathbf{h} \mid \mathbf{r})$$

We multiply this sum by the fixed preference and normalize over transcriptions as before.
The writing transducer allocates probability among the spellings of a perceived message,
adding an assumption about how the recognizer writes that message. The same fit applies
when we restrict the writing transducer independently, as we do for the reference
transcribers, to prevent it from absorbing arbitrary errors of recognition.

The [writing-convention simulations](../../asr_simulations/asr_simulations/conventions.qvr.md) fit two restricted
transducers for the example study, one that permits tone dropping and one that also permits
tone raising.
