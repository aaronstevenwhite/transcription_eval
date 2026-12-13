# A paired reference diagnostic

We count positions where both reference transcribers deviate from an estimated message
and compare that count with the count for a pair drawn from the fitted reference
channels. In the example study, we use two calibrated channels with distinct error
probabilities.

To mark deviations, we align the reading of each transcription to the estimated message.
We minimize the number of insertions, deletions, and substitutions, resolving ties by
the relation's path order. Each message symbol and each gap has one flag, so several
symbols inserted in the same gap count as one deviation. Two deletions count as a shared
deviation only if they occur at the same message position.

For the observed pair, we rank messages under the reference-only posterior and align
to the highest-probability message. For a replicate, we draw a message from that
posterior and draw the two transcriptions independently given the message. We rank
messages again for the generated pair and apply the same alignment and counting rule.

```qvr
import std.data as D
import std.strings as S
import transcription_eval.study_contract
import transcription_eval.example_study as Study
import transcription_eval.machines as M
import transcription_eval.references as Ref

link StudyData = transcription_eval.example_study

object Flag : {unchanged, changed}

relation deviations [algebra=markov]
    input Study.Sigma
    output Study.Sigma
    output Flag
    state gap, inserted, ready
    initial gap [weight=1.0]
    final ready [weight=1.0]
    arc gap -> ready [labels=(eps, eps, unchanged), weight=1.0]
    arc inserted -> ready [labels=(eps, eps, changed), weight=1.0]
    for x in Study.Sigma
        arc gap -> inserted [labels=(eps, x, eps), weight=0.01]
        arc inserted -> inserted [labels=(eps, x, eps), weight=0.01]
        arc ready -> gap [labels=(x, x, unchanged), weight=1.0]
        arc ready -> gap [labels=(x, eps, changed), weight=0.01]
    for x in Study.Sigma, y in Study.Sigma when x != y
        arc ready -> gap [labels=(x, y, changed), weight=0.01]

export define deviation_flags(message : String, perceived : String, lim : S.Limits) : D.List[String] !{} =
    let aligned <- deviations.best(deviations.tape0(message), deviations.tape1(perceived), deviations.any2, {}, lim)
    deviations.symbols2(aligned.tape2)

export define example_flags(message : String, perceived : String) : D.List[String] !{} =
    let lim <- Study.limits()
    deviation_flags(message, perceived, lim)

define counted(acc : Int, flags : String * String) : Int !{} =
    if flags[0] == "changed" then
        return acc + select(flags[1] == "changed", 1, 0)
    else
        return acc

export record Shared {joint : Int, opportunities : Int}

export define shared_deviations(message : String, first : String, second : String, lim : S.Limits) : Shared !{} =
    let first_flags <- deviation_flags(message, first, lim)
    let second_flags <- deviation_flags(message, second, lim)
    let zipped <- D.zip[String, String](first_flags, second_flags)
    let joint <- D.fold_left[String * String, Int](counted, 0, zipped)
    let opportunities <- D.length[String * String](zipped)
    return {joint = joint, opportunities = opportunities}

relation first_channel = instantiate(Ref.reference, "first")
relation second_channel = instantiate(Ref.reference, "second")

string_graph recording
    variable message : Study.Sigma
    variable first : Study.Gamma
    variable second : Study.Gamma
    factor Ref.message_prior(message)
    factor first_channel(message, first)
    factor second_channel(message, second)

define read_transcription(t : String, lim : S.Limits) : String !{} =
    let path <- M.read.best(M.read.tape0(t), M.read.any1, {}, lim)
    M.read.text1(path.tape1)

export define score_pair(first : String, second : String, w : recording.Weights, lim : S.Limits) : D.Option[Shared] !{} =
    let ranked <- recording.message.best(1, {first = recording.first.word(first), second = recording.second.word(second)}, w, lim)
    case ranked
        D.Nil =>
            return D.None
        D.Cons(top, _) =>
            let message <- recording.message.text(top.word)
            let first_read <- read_transcription(first, lim)
            let second_read <- read_transcription(second, lim)
            let score <- shared_deviations(message, first_read, second_read, lim)
            return D.Some(score)

export record Check {observed : D.Option[Shared], replicated : D.Option[Shared]}

export define check_pair(first : String, second : String, first_w : Ref.reference.Weights, second_w : Ref.reference.Weights, lim : S.Limits) : Check !{random} =
    let prior <- Ref.prior_weights()
    let w <- Ref.paired_weights(first_w, second_w, prior)
    let observed <- score_pair(first, second, w, lim)
    let message <- Ref.paired_candidate(first, second, w, lim)
    let t1 <- Ref.reference.sample(Ref.reference.tape0(message), Ref.reference.any1, first_w, lim)
    let t2 <- Ref.reference.sample(Ref.reference.tape0(message), Ref.reference.any1, second_w, lim)
    let replicated_first <- Ref.reference.text1(t1.tape1)
    let replicated_second <- Ref.reference.text1(t2.tape1)
    let replicated <- score_pair(replicated_first, replicated_second, w, lim)
    return {observed = observed, replicated = replicated}

define calibrated(noise : Real) : Ref.reference.Weights !{} =
    let table <- Study.symbols()
    let inserted <- M.uniform(table)
    M.perception(table, noise, inserted, [noise, noise, noise], [1.5 * noise, 1.5 * noise, 0.0], [0.5, 0.3, 0.2, 1.0])

export define example_check(first : String, second : String) : Check !{random} =
    let first_w <- calibrated(0.02)
    let second_w <- calibrated(0.06)
    let lim <- Study.limits()
    check_pair(first, second, first_w, second_w, lim)

export define shared(message : String, first : String, second : String) : Int * Int !{} =
    let lim <- Study.limits()
    let result <- shared_deviations(message, first, second, lim)
    return (result.joint, result.opportunities)

experiment paired_check
    program example_check
    fix first = "a"
    fix second = "á"
    infer sample
    seed 41
```

```qvr example [numbers=float64]
expect example_flags("", "ba") == D.Cons("changed", D.Nil)
expect example_flags("ba", "biia") == D.Cons("unchanged", D.Cons("unchanged", D.Cons("changed", D.Cons("unchanged", D.Cons("unchanged", D.Nil)))))
expect example_flags("ba", "b") == D.Cons("unchanged", D.Cons("unchanged", D.Cons("unchanged", D.Cons("changed", D.Cons("unchanged", D.Nil)))))
expect shared("ba", "b", "a") == (0, 5)
expect shared("ba", "biia", "bía") == (1, 5)
```

The example uses one pair and one replicate. To assess conditional independence in a
study, compare the counts from held-out pairs with their distribution across predictive
replicates. If the number of opportunities varies across pairs, sum the joint deviations
and opportunities separately.
