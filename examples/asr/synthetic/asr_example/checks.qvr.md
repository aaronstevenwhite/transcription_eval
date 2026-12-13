# Checks on the example study

The [evaluation chapters](../../../../packages/transcription_eval/transcription_eval/index.qvr.md)
take the study as a parameter. We link them to the
[example study](../../../../packages/transcription_eval/transcription_eval/example_study.qvr.md)
so that the checks use the same alphabets, reading, and token counts.

```qvr
import transcription_eval.study_contract
import transcription_eval.machines as M
import transcription_eval.measures as E
import transcription_eval.preference as Pref
import transcription_eval.references as Ref
link StudyData = transcription_eval.example_study
```

## Perception and recognition

For both *bá#ki* and the empty message, the probabilities of the possible
percepts sum to one. Every path from *bá#ki* to the percept *ba#ki* stops once.
For *bá#ki* transcribed as *ba#ci*, we check the contribution of the
transcription preference to the [recognizer's channel](../../../../packages/transcription_eval/transcription_eval/machines.qvr.md)
and the bounds on the channel's normalizing constant.

```qvr
export define perceived_total(t : String) : Real !{} =
    M.perceived_total(t)

export define numerator(m : String, h : String) : Real !{} =
    M.numerator(m, h)

export define unpreferred(m : String, h : String) : Real !{} =
    M.unpreferred(m, h)

export define prior(t : String) : Real !{} =
    Pref.prior(t)

export define normalizer(t : String) : Real !{} =
    M.normalizer(t)

export define stops(m : String, r : String) : Real !{} =
    M.stops(m, r)
```

```qvr example
expect perceived_total("bá#ki") == 1.0 within 1e-9
expect perceived_total("") == 1.0 within 1e-9
```

```qvr example
expect numerator("bá#ki", "ba#ci") == unpreferred("bá#ki", "ba#ci") * prior("ba#ci") within 1e-12
expect normalizer("bá#ki") > 0.0
expect normalizer("bá#ki") <= 1.0
```

```qvr example
expect stops("bá#ki", "ba#ki") == 1.0 within 1e-9
```

## Error rates

The [rates per vowel](../../../../packages/transcription_eval/transcription_eval/measures.qvr.md) agree for *ba* and
*bá#ci*. The insertion rate per symbol differs because each message has
one more insertion position than it has symbols.

```qvr
export define example_rate(t : String, k : Int) : Real !{} =
    E.example_rate(t, k)
```

```qvr example
expect example_rate("ba", 0) == 0.1 within 1e-9
expect example_rate("ba", 1) == 0.1 within 1e-9
expect example_rate("ba", 2) == 0.105 within 1e-9
expect example_rate("ba", 3) == 0.075 within 1e-9
expect example_rate("ba", 4) == 0.15 within 1e-9
expect example_rate("ba", 5) == 4.0 / 21.0 within 1e-9
expect example_rate("ba", 6) == 1.0 / 6.0 within 1e-9
```

```qvr example
expect example_rate("bá#ci", 2) == 0.105 within 1e-9
expect example_rate("bá#ci", 3) == 0.075 within 1e-9
expect example_rate("bá#ci", 5) == 4.0 / 21.0 within 1e-9
expect example_rate("bá#ci", 6) == 2.0 / 15.0 within 1e-9
```

## Transcription preference

The transcriptions *ba* and *bá* each have two tokenizations. Under the
[recognizer's preference](../../../../packages/transcription_eval/transcription_eval/preference.qvr.md),
each tokenization's probability includes the probability of ending after the
final token. We sum these probabilities for each transcription.

```qvr
export define total_preference() : Real !{} =
    Pref.total_preference()
```

```qvr example
expect total_preference() == 1.0 within 1e-9
expect prior("ba") == (41.0 / 387.0 * 41.0 / 387.0 + 51.0 / 387.0) * 76.0 / 387.0 within 1e-12
expect prior("bá") == (41.0 / 387.0 * 5.0 / 387.0 + 3.0 / 387.0) * 76.0 / 387.0 within 1e-12
```

## Message prior

The [message prior](../../../../packages/transcription_eval/transcription_eval/references.qvr.md) uses counts of
message units. The message *ba* consists of either one unit or two.

```qvr
export define message_probability(t : String) : Real !{} =
    Ref.message_probability(t)
```

```qvr example
expect message_probability("ba") == (10.0 / 184.0 + 1.0 / 184.0 * 3.0 / 184.0) * 49.0 / 184.0 within 1e-12
```
