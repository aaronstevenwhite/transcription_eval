# Transcription evaluation

We evaluate a transcription system by fitting the perception component of a
noisy channel with a fixed preference over its outputs. In the ASR study,
we estimate this preference from the recognizer's tokenizer and training text.
When a reference may contain errors, the fit uses the posterior distribution
over intended messages given that reference. The reported rates summarize the fitted perception
component and the edits observed in the transcriptions.

The [model and evaluation chapters](transcription_eval/index.qvr.md) define the
components and compare the two kinds of rate. To apply the model to another
corpus, implement the [study signature](transcription_eval/study_contract.qvr.md) and
link it to `StudyData` in the consuming project. The package links the [synthetic study](transcription_eval/example_study.qvr.md)
by default so its chapter experiments run from the checkout.

The [study configuration](../asr_simulations/asr_simulations/configuration.qvr.md)
gives the input formats and shows how the choice of fit depends on the
available reference transcriptions.
