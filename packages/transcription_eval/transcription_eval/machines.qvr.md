# Finite-state representation

We represent each component of the generative model as a finite-state machine. After fixing
the alphabets for messages and transcriptions, we define the perception component, the
reading map, and the composed channel. The channel probability is a ratio of two path sums.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
import transcription_eval.preference as Pref
```

## Strings of strings

A message in $\Sigma^{**}$ is a sequence of words, which we encode as a single string over
$\Sigma_\# = \Sigma \cup \{\#\}$ using $\#$ as the word boundary. We likewise encode a
transcription in $\Gamma^{**}$ as a string over $\Gamma_\# = \Gamma \cup \{\#\}$. Inserting
$\#$ splits a word, and deleting it merges two words. The study's objects `Sigma` and `Gamma`
list the symbols of $\Sigma_\#$ and $\Gamma_\#$, respectively.

## The perception component

We model each perception component as a stochastic edit transducer [@ristad1998learning]
normalized conditionally on its input, following the probabilistic finite-state transducers
of Cotterell et al. [@cotterell2014stochastic]. Before each symbol of the intended message
and again at its end, the one-state transducer either inserts a symbol or moves on.

$$\begin{aligned}
P(\text{insert } b) &= \iota\, \nu(b) & b \in \Sigma_\# \\
P(\text{move on}) &= 1 - \iota
\end{aligned}$$

The probability of an insertion is $\iota \in (0, 1)$, and $\nu$ is a distribution over
inserted symbols. When the transducer moves on at the end of the message, it stops. When it
moves on before a symbol $a$, it copies, substitutes, or deletes that symbol.

$$\begin{aligned}
P(\text{copy } a \mid a) &= 1 - \delta_{c(a)} - \sigma_{c(a)} \\
P(\text{substitute } b \mid a) &= \sigma_{c(a)}\, \rho(b \mid a) & b \neq a \\
P(\text{delete } a \mid a) &= \delta_{c(a)}
\end{aligned}$$

where $c(a)$ is the class of the symbol $a$ (e.g. the tone-bearing units form a class),
$\delta_c$ and $\sigma_c$ are the deletion and substitution probabilities shared by the symbols
of class $c$, with $\delta_c + \sigma_c < 1$, and $\rho(\cdot \mid a)$ is a distribution over
the symbols that may replace $a$. The parameters of the component are thus
$\theta = (\iota, \nu, \delta, \sigma, \rho)$.

We use arc schemata to give a single declaration for any alphabet, with one weight per arc.

```qvr
export relation perceive [algebra=markov]
    input Study.Sigma
    output Study.Sigma
    state q
    initial q [weight=1.0]
    for x in Study.Sigma
        arc q -> q [labels=(x, x), weight=copy[x]]
        arc q -> q [labels=(x, eps), weight=delete[x]]
        arc q -> q [labels=(eps, x), weight=insert[x]]
    for x in Study.Sigma, y in Study.Sigma when x != y
        arc q -> q [labels=(x, y), weight=substitute[x, y]]
    final q [weight=stop]
```

Each arc that reads $a$ carries the factor $1 - \iota$ for moving on, multiplied by the
probability of the edit. Classes determine the values of these weights. The study's table gives
the class of each symbol and the class of each substitution for it. We use the shares for
these substitution classes, normalized over the substitutions available to $a$, to compute
$\rho(\cdot \mid a)$. If there is no available substitution for $a$, the copy probability is
$1 - \delta_{c(a)}$.

```qvr
export define perception[c : Nat, k : Nat](symbols : (Int * Int[Study.Sigma])[Study.Sigma], insertion : Real, inserted : Real[Study.Sigma], deletion : Real[Fin c], substitution : Real[Fin c], shares : Real[Fin k]) : perceive.Weights !{} =
    let keep = 1.0 - insertion
    let share = p -> select(p >= 0, shares[max(p, 0)], 0.0)
    let available = r -> sum(map(r[1], share))
    let substitute = map(symbols, r -> map(r[1], p -> keep * substitution[r[0]] * share(p) / (available(r) + select(available(r) > 0.0, 0.0, 1.0))))
    let delete = map(symbols, r -> keep * deletion[r[0]])
    let copy = map(symbols, r -> keep * (1.0 - deletion[r[0]] - select(available(r) > 0.0, substitution[r[0]], 0.0)))
    return {copy = copy, delete = delete, insert = insertion * inserted, substitute = substitute, stop = keep}

export define uniform(symbols : (Int * Int[Study.Sigma])[Study.Sigma]) : Real[Study.Sigma] !{} =
    return map(symbols, r -> 1.0 / length(symbols))
```

An alignment of an intended message $\mathbf{m}$ with a perceived message $\mathbf{r}$
is a sequence of choices that reads $\mathbf{m}$ and writes $\mathbf{r}$. The probability of
an alignment is the product of the probabilities of its choices. We sum these products to
obtain the probability of the perceived message.

$$\text{perceive}_\theta(\mathbf{r} \mid \mathbf{m}) = \sum_{\boldsymbol{\alpha} \in \mathcal{A}(\mathbf{m}, \mathbf{r})} \prod_{k} P(\alpha_k)$$

Here $\mathcal{A}(\mathbf{m}, \mathbf{r})$ is the set of alignments of the two strings. The
sum is the weight that {qvr:ref}`perceive` assigns to the pair.

The choices at each point have probabilities that sum to one, and the number of insertions
at each point is geometrically distributed. Thus
$\sum_{\mathbf{r}} \text{perceive}_\theta(\mathbf{r} \mid \mathbf{m}) = 1$ for every
$\mathbf{m}$.

The number of insertions is unbounded, so leaving the perceived message free gives a machine
with cycles. If $\nu$ gives every symbol positive probability and every $\delta_c$ is
positive, every perceived message has positive probability given every intended message.

We [check normalization](../../../examples/asr/synthetic/asr_example/checks.qvr.md#perception-and-recognition)
at the parameter values used in the simulations. The probability of an insertion is 0.10,
spread evenly over $\Sigma_\#$, and that of a deletion is 0.10 in every class. The probability
of a substitution is 0.15 for vowels and consonants. Changes of tone, of quality, and of both
account for 0.5, 0.3, and 0.2 of the vowel substitutions, respectively.

```qvr
export define example_perception() : perceive.Weights !{} =
    let table <- Study.symbols()
    let inserted <- uniform(table)
    perception(table, 0.1, inserted, [0.1, 0.1, 0.1], [0.15, 0.15, 0.0], [0.5, 0.3, 0.2, 1.0])

export define perceived_total(m : String) : Real !{} =
    let lim <- Study.limits()
    let w <- example_perception()
    perceive.weight(perceive.tape0(m), perceive.any1, w, lim)
```

## Reading and tokenization

The reading transducer $\text{read}$ maps $\Gamma_\#^*$ to $\Sigma_\#^*$. It is functional
and unambiguous, relating a transcription to at most one message and assigning each related
pair exactly one accepting path. To build the transducer, we use a lexicon of readings,
grapheme-to-phoneme rules, or both. In the example study, the closure of a table of
graphemes reads one grapheme at a time. The inverse $\text{read}^{-1}$ can relate a message
to several transcriptions read as that message.

```qvr
export relation read = closure(Study.spelling)
```

We represent $\text{detok}$ as a transducer from $V^*$ to $\Gamma_\#^*$ that writes the
characters of each token, and $\text{prefer}$ as a weighted acceptor over $V^*$. Composing
them and projecting onto the transcription tape gives the prior over transcriptions,
$\text{prefer}^* = \pi_{\mathbf{t}}(\text{prefer} \circ \text{detok})$. Its path sum over
$\Gamma_\#^*$ sums the weights across tokenizations of a given transcription.
[The preference chapter](preference.qvr.md) builds {qvr:ref}`Pref.prefer` directly as
this projection, so the computation needs only the acceptor.

## The recognizer's channel

Because $\text{read}$ is a function, the numerator of the recognizer's channel factors into
the path sums for perception and for preference.

$$\text{perceive}_\theta(\text{read}(\mathbf{h}) \mid \mathbf{m})\, \text{prefer}^*(\mathbf{h}) = w\!\left(\mathbf{m} \circ \text{perceive}_\theta \circ \text{read}^{-1} \circ \mathbf{h}\right) \cdot w\!\left(\mathbf{h} \circ \text{prefer}^*\right)$$

Here $w$ sums the weights of all accepting paths in a machine, and a string denotes its
acceptor. To compute the denominator, we leave the transcription tape free.

$$Z_\theta(\mathbf{m}) = w\!\left(\mathbf{m} \circ \text{perceive}_\theta \circ \text{read}^{-1} \circ \text{prefer}^*\right)$$

We compute both quantities in a machine that composes the perception component with the
inverse reading and joins its transcription tape with the preference. The simulations also
fit the machine without the preference to assess the effect of ignoring the vocabulary.

```qvr
export relation heard = compose(perceive, invert(read))
export relation channel = join(heard, Pref.prefer, 1, 0, keep_shared=true)
```

We assemble the weights of the perception component and the preference in the record for
{qvr:ref}`channel`.

```qvr
export define channel_weights(copy : Real[Study.Sigma], delete : Real[Study.Sigma], insert : Real[Study.Sigma], substitute : Real[Study.Sigma, Study.Sigma], stop : Real, q : Pref.Preference) : {copy : Real[Study.Sigma], delete : Real[Study.Sigma], insert : Real[Study.Sigma], substitute : Real[Study.Sigma, Study.Sigma], stop : Real, per_count : Real, per_token : Real, end : Real} !{} =
    return {copy = copy, delete = delete, insert = insert, substitute = substitute, stop = stop, per_count = q.per_count, per_token = q.per_token, end = q.end}

export define example_channel() : {copy : Real[Study.Sigma], delete : Real[Study.Sigma], insert : Real[Study.Sigma], substitute : Real[Study.Sigma, Study.Sigma], stop : Real, per_count : Real, per_token : Real, end : Real} !{} =
    let p <- example_perception()
    let q <- Pref.study_preference()
    channel_weights(p.copy, p.delete, p.insert, p.substitute, p.stop, q)

export define numerator(m : String, h : String) : Real !{} =
    let lim <- Study.limits()
    let w <- example_channel()
    channel.weight(channel.tape0(m), channel.tape1(h), w, lim)

export define unpreferred(m : String, h : String) : Real !{} =
    let lim <- Study.limits()
    let w <- example_channel()
    heard.weight(heard.tape0(m), heard.tape1(h), w, lim)

export define normalizer(m : String) : Real !{} =
    let lim <- Study.limits()
    let w <- example_channel()
    channel.weight(channel.tape0(m), channel.any1, w, lim)
```

Unbounded insertions make the denominator machine cyclic, so its path sum is an infinite
series. The series converges and $Z_\theta(\mathbf{m}) \leq 1$, since $\text{prefer}^*$ is a
probability distribution over transcriptions and $\text{perceive}_\theta$ is at most one.
For a positive denominator, the study's lexicon and vocabulary must give at least one
transcription with positive preference a reading.

The [example study](../../../examples/asr/synthetic/asr_example/checks.qvr.md#perception-and-recognition)
checks the factorization of the numerator and the bound on the denominator for a message
whose recognizer transcription has lost its high tone.

Both path sums are differentiable functions of $\theta$. The derivative of the logarithm of a
path sum with respect to the logarithm of an arc's weight is the expected number of traversals
of that arc, which the expectation semiring computes [@eisner2002parameter]. The fit uses the
path sums and their derivatives. To obtain error rates, we use the expected counts QVR reports
for each weight of a relation in `perceive.expected_counts`. Every path stops exactly once,
so the expected count of `stop` is one for every pair.

```qvr
export define stops(m : String, r : String) : Real !{} =
    let lim <- Study.limits()
    let w <- example_perception()
    let counts <- perceive.expected_counts(perceive.tape0(m), perceive.tape1(r), w, lim)
    return counts.stop
```

## What a study provides

A study specifies the alphabets $\Sigma$ and $\Gamma$, the classes of symbols that share
parameters and for which we report rates, and the classes of substitutions. It also specifies
the reading lexicon or rules, the token vocabulary and its counts, the transcribers, and
the resource limits for the path sums. The machines use these definitions through the names
exported by [the example study](example_study.qvr.md). To use another study, change the
module that fills `StudyData` in the [link](../../asr_simulations/asr_simulations/configuration.qvr.md#alphabets-and-reported-classes).
