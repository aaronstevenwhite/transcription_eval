# Noisy-channel transcription evaluation

Suppose a reference gives *bá#ci* and a recognizer gives *ba#ci*. The
transcriptions differ in tone, and the preference we estimate from the
recognizer's tokenizer and training text may give *ba* greater probability.
We model these contributions separately and report the error rates of the
fitted perception component alongside the rates from aligning the
transcriptions.

The evaluation treats the intended message as latent. A study specifies
how the transcriptions encode that message and fixes a preference over the
system's outputs. The examples instantiate these choices for automatic
speech recognition (ASR).

The two packages use the same evaluation model to fit transcriptions and to
compare those fits with known generating values.

| Package | Input and result |
| --- | --- |
| [`transcription_eval`](packages/transcription_eval/README.md) | A study provides its reading, counted token vocabulary, and transcriptions. The package fits the perception component and computes error rates and diagnostics. |
| [`asr_simulations`](packages/asr_simulations/README.md) | A known channel generates speech transcriptions. The simulations vary the references, vocabulary, or writing conventions and compare fitted rates with the values that generated the data. |

## Run an analysis

The [ASR examples](examples/asr/README.md) include a synthetic study with
48 recordings and a fold of the sesscv evaluation with 3,472 nonempty
references. We summarize posterior draws from the synthetic fit and report
pooled word and character error rates for sesscv.

## Install and test

Install the pinned Quivers runtime and ArcWeight 0.4.0 in a Python 3.14
environment, then run the workspace check from the repository root.

```sh
python .github/qvr-ci.py source
```

The [installation guide](docs/installation.md) lists the runtime
dependencies. The [release instructions](RELEASING.md) describe how a
version tag publishes the workspace and verifies its package records.
