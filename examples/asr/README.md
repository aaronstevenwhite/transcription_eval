# Automatic speech recognition examples

In the synthetic automatic speech recognition (ASR) study, we know the
generating channel and can compare it with the fitted perception component.
For sesscv, we report raw error rates over the available references.

| Study | Analysis |
| --- | --- |
| [Synthetic study](synthetic/README.md) | Score a pair of transcriptions and summarize posterior draws from a fit on 48 recordings. |
| [sesscv, fold 0](sesscv/README.md) | Recompute word and character error rates over the 3,472 recordings with nonempty references. |

The [ASR simulations](../../packages/asr_simulations/README.md) vary
the reference channels, token vocabulary, and writing conventions. The
[simulation design](../../packages/asr_simulations/asr_simulations/index.qvr.md)
identifies the builds used to obtain the saved results.
