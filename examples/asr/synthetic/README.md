# Worked ASR study

The [synthetic study](../../../packages/transcription_eval/transcription_eval/example_study.qvr.md)
uses 48 recordings and a transcription alphabet with two tones on each
vowel. The [literate examples](asr_example/checks.qvr.md) check the reading,
message prior, token preference, and raw and implied error rates. The
[two-reference example](asr_example/ambiguous_reading.qvr.md) compares the
message spelled by the highest-weight path with the most probable message
after summing over paths.

## Build the local packages

Install the [workspace runtime](../../../docs/installation.md), then
run these commands from the repository root.

```sh
qvr lock --package packages/transcription_eval
qvr build --package packages/transcription_eval --offline
(cd examples/asr/synthetic && qvr lock && qvr build --offline)
```

## Score a transcription

A recognizer transcribes the reference *bá#ci* as *ba#ci*. Run the worked
checks, then compute the raw rates for this pair.

```sh
qvr test examples/asr/synthetic
qvr experiment run packages/transcription_eval/transcription_eval/measures.qvr.md:raw_example
```

The tone error rate is 0.5, since the recognizer changes the tone of one
of the two vowels. The other rates are zero. The
[error rates chapter](../../../packages/transcription_eval/transcription_eval/measures.qvr.md)
derives these quantities and defines their counterparts under the fitted model.

## Fit a channel and summarize its draws

```sh
qvr experiment run packages/transcription_eval/transcription_eval/recognizer.qvr.md:example_fit
qvr experiment run examples/asr/synthetic/asr_example/substitutions.qvr.md:vowel_substitutions
```

We fit the perception component on 48 synthetic recordings. The
[second experiment](asr_example/substitutions.qvr.md) normalizes the
vowel substitution weights within each of 200 posterior draws. It
reports means and standard deviations for changes of tone alone,
quality alone, and both.
