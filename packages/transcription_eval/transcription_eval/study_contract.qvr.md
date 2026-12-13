# The study signature

The evaluation modules import `StudyData`, a hole filled by a study's implementation of
the signature. The signature names the message and transcription alphabets, the table of
symbol classes, and the relations over the two alphabets. The evaluation reads
transcriptions and messages as strings, so it requires unique decodings over each
alphabet.

```qvr
import std.strings as S

export signature EvaluationStudy
    alphabet Sigma [decoding=unique]
    alphabet Gamma [decoding=unique]
    object Group : FinSet 3
    define symbols() : (Int * Int[Sigma])[Sigma] !{}
    define limits() : S.Limits !{}
    define messages_counted() : Real !{}
    define utterances() : Real !{}
    define smoothing() : Real !{}
    relation spelling [algebra=markov]
        input Gamma
        output Sigma
    relation pieces [algebra=markov]
        output Gamma
    relation tokens [algebra=markov]
        output Gamma
    relation units [algebra=markov]
        output Sigma
    relation unit_list [algebra=markov]
        output Sigma

hole StudyData : EvaluationStudy
```

The [configuration chapter](../../asr_simulations/asr_simulations/configuration.qvr.md)
shows how to link the example study and run the checks and fits on its recordings.
