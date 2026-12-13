# The token preference

The token preference is a unigram language model over the recognizer's tokens. It determines
a prior over transcriptions by assigning weights to token strings, and we hold it fixed
while fitting the recognizer's perception component.

## Why the preference is fixed

We adjust for the effect of the vocabulary by estimating the preference independently of the
recognizer's outputs. Fitting the preference to those outputs would allow the model to
explain any error by disfavoring a transcription, improving the reported rates even for a
recognizer whose perception is poor.

We estimate the preference from the tokenizer and the training text and hold it fixed
in every fit. A richer model may play the same role if it is fixed in advance, as with
a language model the recognizer uses to rerank its hypotheses.

## Unigram and n-gram preferences

We give the unigram model an explicit end-of-string event.

$$\text{prefer}(\mathbf{v}) = \pi(\text{end}) \prod_{k=1}^{|\mathbf{v}|} \pi(v_k)$$

Here $\pi$ is a distribution over $V \cup \{\text{end}\}$. We estimate it from the count
$n(v)$ of each token in the tokenized training text using additive smoothing.

$$\pi(v) = \frac{n(v) + \alpha}{\sum_{v' \in V \cup \{\text{end}\}} \left(n(v') + \alpha\right)} = \frac{n(v) + \alpha}{N + n(\text{end}) + (|V| + 1)\,\alpha}$$

where $N = \sum_{v \in V} n(v)$, $n(\text{end})$ is the number of utterances in that text, and
$\alpha > 0$ ensures that every token, and the end of the string, has positive probability.

An n-gram preference conditions each token on the $n - 1$ preceding tokens. Its
acceptor has one state for each history, so the same constructions apply to a larger
machine.

## The acceptor

QVR builds the unigram preference from the study's vocabulary table. A token's weight is
affine in its count, $\pi(v) = c_1\, n(v) + c_2$ with $c_1 = 1 / D$ and $c_2 = \alpha / D$,
where $D$ is the denominator above. We read the table with count weights in `pieces`
and with unit weights in `tokens`, then scale the two acceptors and take their union.
Each scale is the final weight of an acceptor of the empty string. A third such acceptor
represents the end of the string.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study

export relation counted [algebra=markov]
    output Study.Gamma
    state q
    initial q [weight=1.0]
    final q [weight=per_count]

export relation listed [algebra=markov]
    output Study.Gamma
    state q
    initial q [weight=1.0]
    final q [weight=per_token]

export relation halt [algebra=markov]
    output Study.Gamma
    state q
    initial q [weight=1.0]
    final q [weight=end]

export relation token = union(concatenate(counted, Study.pieces), concatenate(listed, Study.tokens))
export relation prefer = concatenate(closure(token), halt)
```

A path through {qvr:ref}`prefer` takes one token per pass through the closure and then
stops. Its weight multiplies the token weights by the weight of the end-of-string event.
Because the acceptor writes out tokens character by character, its paths already represent
$\text{prefer} \circ \text{detok}$ projected onto the transcription. The weight assigned
to a transcription is thus $\text{prefer}^*(\mathbf{t})$, the sum over its tokenizations.

We compute $N$ and $|V|$ from the vocabulary with its tape unobserved. The count-weighted
version sums the counts, and the unit-weighted version counts the tokens. These values
determine the three constants.

```qvr
export record Preference {per_count : Real, per_token : Real, end : Real}

export define preference_weights(total : Real, size : Real, utterances : Real, alpha : Real) : Preference !{} =
    let denominator = total + utterances + (size + 1.0) * alpha
    return {per_count = 1.0 / denominator, per_token = alpha / denominator, end = (utterances + alpha) / denominator}

export define study_preference() : Preference !{} =
    let lim <- Study.limits()
    let total <- Study.pieces.weight(Study.pieces.any0, {}, lim)
    let size <- Study.tokens.weight(Study.tokens.any0, {}, lim)
    let utterances <- Study.utterances()
    let alpha <- Study.smoothing()
    preference_weights(total, size, utterances, alpha)
```

## The induced prior

The prior over transcriptions is
$\text{prefer}^*(\mathbf{t}) = \sum_{\mathbf{v}:\, \text{detok}(\mathbf{v}) = \mathbf{t}} \text{prefer}(\mathbf{v})$.
Because $\text{prefer}$ is a probability distribution over $V^*$ and $\text{detok}$ maps
every token string to a single transcription, this prior sums to one.

$$\sum_{\mathbf{t} \in \Gamma^{**}} \text{prefer}^*(\mathbf{t}) = \sum_{\mathbf{v} \in V^*} \text{prefer}(\mathbf{v}) = 1$$

We check this property numerically in the example study, since it guarantees a finite
denominator for the recognizer's channel. Leaving the acceptor's tape unobserved sums the
geometric series over token string lengths.

```qvr
export define total_preference() : Real !{} =
    let lim <- Study.limits()
    let w <- study_preference()
    prefer.weight(prefer.any0, w, lim)

export define prior(t : String) : Real !{} =
    let lim <- Study.limits()
    let w <- study_preference()
    prefer.weight(prefer.tape0(t), w, lim)
```

In the example study, $N = 300$, $|V| = 11$, $n(\text{end}) = 75$, and $\alpha = 1$, giving
$D = 387$. The transcription *ba* has two tokenizations, *b* followed by *a* and the
single token *ba*. We multiply the probability of each tokenization by the probability of
ending and [sum the two terms](../../../examples/asr/synthetic/asr_example/checks.qvr.md#transcription-preference).

The cost of a transcription is $-\log \text{prefer}^*(\mathbf{t})$. When every tokenization
uses rare tokens, the cost is high and the recognizer's channel requires more evidence from
perception to assign that transcription high probability. In the example study, the preference
assigns *bá* about one sixteenth of the probability of *ba*, though the two differ only in tone.
