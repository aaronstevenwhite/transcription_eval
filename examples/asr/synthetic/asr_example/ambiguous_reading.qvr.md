# Ranking messages from two noisy transcriptions

Suppose that a transcriber writes *ba* and a second transcriber writes *bá*.
How much probability should we assign to each message? We consider two
possible messages and three paths through the prior. Two paths spell *ba*, each
with probability 0.3, and one spells *bá* with probability 0.4.

```qvr
import std.data as D
import std.strings as S

object Sigma : {b, a, "á"}

relation prior [algebra=markov]
    input Sigma
    state start, left, right, high, end
    initial start [weight=1.0]
    arc start -> left [labels=(b), weight=0.3]
    arc start -> right [labels=(b), weight=0.3]
    arc start -> high [labels=(b), weight=0.4]
    arc left -> end [labels=(a), weight=1.0]
    arc right -> end [labels=(a), weight=1.0]
    arc high -> end [labels=("á"), weight=1.0]
    final end [weight=1.0]
```

Both transcribers copy the consonant. The first copies the tone of the vowel
with probability 0.8 and the second with probability 0.85. We assume their
errors are independent given the message.

```qvr
relation transcribe [algebra=markov]
    input Sigma
    output Sigma
    state q
    initial q [weight=1.0]
    arc q -> q [labels=(b, b), weight=1.0]
    arc q -> q [labels=(a, a), weight=keep]
    arc q -> q [labels=("á", "á"), weight=keep]
    arc q -> q [labels=(a, "á"), weight=change]
    arc q -> q [labels=("á", a), weight=change]
    final q [weight=1.0]

relation first_channel = instantiate(transcribe, "first")
relation second_channel = instantiate(transcribe, "second")

string_graph recording
    variable message : Sigma
    variable first : Sigma
    variable second : Sigma
    factor prior(message)
    factor first_channel(message, first)
    factor second_channel(message, second)

export record Reading {best_path : String, best_message : String, probability : Real}

define weights() : recording.Weights !{} =
    return {first_keep = 0.8, first_change = 0.2, second_keep = 0.85, second_change = 0.15}

export define infer_message(first : String, second : D.Option[String]) : D.Option[Reading] !{} =
    let w <- weights()
    let lim <- S.limits()
    let other <- recording.second.option(second)
    let obs : recording.Observations = {message = recording.message.any, first = recording.first.word(first), second = other}
    let ranked <- recording.message.best(2, obs, w, lim)
    case ranked
        D.Nil =>
            return D.None
        D.Cons(top, _) =>
            let path <- recording.best(obs, w, lim)
            let path_word <- recording.message.text(path.words.message)
            let message <- recording.message.text(top.word)
            return D.Some({best_path = path_word, best_message = message, probability = exp(weight_value(top.log_prob))})

export record Cases {disagreement : D.Option[Reading], missing : D.Option[Reading]}

export define compare() : Cases !{} =
    let disagreement <- infer_message("ba", D.Some("bá"))
    let missing <- infer_message("ba", D.None)
    return {disagreement = disagreement, missing = missing}

experiment readings
    program compare
    infer sample
    seed 1
```

The highest-weight path spells *bá* and has weight
$0.4 \times 0.2 \times 0.85 = 0.068$. Each path spelling *ba* has weight
$0.3 \times 0.8 \times 0.15 = 0.036$. Summing the two paths gives *ba*
posterior probability $0.072 / (0.072 + 0.068) = 18/35$, so it ranks first
among messages.

If the second transcription is missing, we sum over it by passing `D.None` to
`recording.second.option`. The posterior probability of *ba* then increases to
$0.48 / (0.48 + 0.08) = 6/7$. Both calculations use only the reference channels.

We check these probabilities by conditioning on the transcriptions and scoring
each message directly.

```qvr
export define probability(message : String, first : String, second : D.Option[String]) : Real !{} =
    let w <- weights()
    let lim <- S.limits()
    let other <- recording.second.option(second)
    let obs : recording.Observations = {message = recording.message.word(message), first = recording.first.word(first), second = other}
    let score <- recording.message.log_prob(obs, w, lim)
    return exp(weight_value(score))
```

```qvr example
expect probability("ba", "ba", D.Some("bá")) == 18.0 / 35.0 within 1e-12
expect probability("bá", "ba", D.Some("bá")) == 17.0 / 35.0 within 1e-12
expect probability("ba", "ba", D.None) == 6.0 / 7.0 within 1e-12
```
