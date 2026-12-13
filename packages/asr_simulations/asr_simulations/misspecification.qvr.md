# Misspecification

We ask whether two [diagnostics](../../transcription_eval/transcription_eval/diagnostics.qvr.md)
detect a difference between the preference we use in the evaluation and the
one that generates the recognizer's transcriptions. The first relates the
number of edits left unexplained by the model to the cost of the transcription
under its token preference. The second compares the observed and predicted
rates of particular kinds of errors on the same recordings.

## Design

To vary the generating preference, we draw 48 recordings under each of
three values of the smoothing constant $\alpha$, holding the rest of the
channel fixed. In the smoothed unigram of [the preference
chapter](../../transcription_eval/transcription_eval/preference.qvr.md), a
token with count $c$ has probability proportional to $c + \alpha$. A smaller
constant favors frequent tokens more strongly. A larger one gives a flatter
preference and lowers the probability of ending a transcription.

We draw at $\alpha = 0.1$, the study's $\alpha = 1$, and $\alpha = 20$.
For both diagnostics we use the generating perception rates and the study's
preference. When the generating constant is $\alpha = 0.1$, the study's
preference is too weak, yielding a predicted positive slope of the residual
on cost. When the constant is $\alpha = 20$, the study's preference is too
strong and the predicted slope is negative. The predicted slope is zero when
the study uses the generating constant.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
link StudyData = transcription_eval.example_study
import transcription_eval.preference as Pref
import transcription_eval.machines as M
import transcription_eval.recognizer as R
import transcription_eval.diagnostics as D

export define smoothed_preference(alpha : Real) : Pref.Preference !{} =
    let lim <- Study.limits()
    let total <- Study.pieces.weight(Study.pieces.any0, {}, lim)
    let size <- Study.tokens.weight(Study.tokens.any0, {}, lim)
    let utterances <- Study.utterances()
    Pref.preference_weights(total, size, utterances, alpha)

define drawn(m : String, w : M.channel.Weights, lim : S.Limits) : R.Recording !{random} =
    let spelled <- M.read.best(M.read.any0, M.read.tape1(m), {}, lim)
    let path <- M.channel.sample(M.channel.tape0(m), M.channel.any1, w, lim)
    let reference <- M.read.text0(spelled.tape0)
    let recognized <- M.channel.text1(path.tape1)
    return {reference = reference, recognized = recognized}

export define simulate_smoothed(messages : String[Fin 48], alpha : Real) : R.Recording[Fin 48] !{random} =
    let p <- M.example_perception()
    let q <- smoothed_preference(alpha)
    let w <- M.channel_weights(p.copy, p.delete, p.insert, p.substitute, p.stop, q)
    let lim <- Study.limits()
    let rs <- traverse(messages, m -> drawn(m, w, lim))
    return rs
```

```qvr
experiment draw_smoothed
    program simulate_smoothed
    data messages <- "../data/messages.json"
    sweep alpha in [0.1, 1.0, 20.0]
    infer sample
    seed 51

experiment preference_checks
    program D.preference_check
    data recordings <- experiment draw_smoothed
    sweep alpha in [0.1, 1.0, 20.0]
    infer sample
    seed 1

experiment confusion_checks
    program D.confusion_check
    data recordings <- experiment draw_smoothed
    sweep alpha in [0.1, 1.0, 20.0]
    infer sample
    seed 1
```

## Results

The fixed-preference check gives one point per smoothing constant of the
generating preference.

```{experiment} preference_checks
:hash: ce13fbbb927bb502b206460383fb62ed4f36b502d9dfee0e74d060e5f17c00b4
:program: f8e21a1900f4c778fc25df9e73bf5ec2a97d34b18de3f5f9306a8bf1ca5c6b77
[alpha=0.1] value = {"residuals": 0.2352862461604922, "slope": 0.044243578616737854, "standard_error": 0.044660922972338785}
[alpha=1.0] value = {"residuals": 0.14847698429864667, "slope": 0.06083160053550117, "standard_error": 0.04818437167580032}
[alpha=20.0] value = {"residuals": 0.11187884942580695, "slope": -0.011151267242891304, "standard_error": 0.059610949801525086}
```

We compute the confusion check on the same draws.

```{experiment} confusion_checks
:hash: b1773506fe64a018fff1311a413ce4a04a3e31c621aafc72b952b5c737742d40
:program: f342ac86975b91db555ad255b50d4755196837c5cef298650456a2a1da287801
[alpha=0.1] value = {"observed": {"consonant_deletion": 0.3312052460750179, "consonant_substitution": 0.11214641997870636, "insertion": 0.01599040164163774, "quality": 0.019377103557833102, "tone": 0.07270691312591046, "vowel_deletion": 0.470649815279952, "vowel_insertion": 0.018018236332583676}, "predicted": {"consonant_deletion": 0.3002962783530297, "consonant_substitution": 0.09174774788401774, "insertion": 0.013527018770345064, "quality": 0.04051746950664548, "tone": 0.07564115513545538, "vowel_deletion": 0.3992209602857102, "vowel_insertion": 0.013555060975553182}}
[alpha=1.0] value = {"observed": {"consonant_deletion": 0.3195473956149397, "consonant_substitution": 0.11015132899653438, "insertion": 0.01601850351762249, "quality": 0.019306828752026783, "tone": 0.07263664374577822, "vowel_deletion": 0.4496509018115667, "vowel_insertion": 0.01807195444314571}, "predicted": {"consonant_deletion": 0.3002962783530297, "consonant_substitution": 0.09174774788401774, "insertion": 0.013527018770345064, "quality": 0.04051746950664548, "tone": 0.07564115513545538, "vowel_deletion": 0.3992209602857102, "vowel_insertion": 0.013555060975553182}}
[alpha=20.0] value = {"observed": {"consonant_deletion": 0.3533840814262213, "consonant_substitution": 0.06178648991824824, "insertion": 0.017783157700079058, "quality": 0.05788087715801043, "tone": 0.09304232453338197, "vowel_deletion": 0.3594108694871376, "vowel_insertion": 0.022568764223979788}, "predicted": {"consonant_deletion": 0.3002962783530297, "consonant_substitution": 0.09174774788401774, "insertion": 0.013527018770345064, "quality": 0.04051746950664548, "tone": 0.07564115513545538, "vowel_deletion": 0.3992209602857102, "vowel_insertion": 0.013555060975553182}}
```

We find two patterns in the first draw at each smoothing constant.
First, the estimated slope of the residual on cost has the predicted
sign at both extremes, with estimates of 0.044 (standard error 0.045)
at $\alpha=0.1$ and $-0.011$ (0.060) at $\alpha=20$. The largest estimate,
0.061 (0.048), occurs when the model uses the generating preference
($\alpha=1$).

Second, the observed rate of vowel deletion falls from 0.471 to 0.450
to 0.359 as the smoothing constant increases. The predicted rate is
0.399 in all three conditions. The discrepancy when the preference is
correct is thus larger in absolute value than the discrepancy at
$\alpha=20$. To assess whether either check detects misspecification,
we need to know how much its value varies across draws.

## Replicated draws

We draw four more sets of 48 recordings at each smoothing constant and
compute the slope for each set. We use the same seed across the three
conditions.

```qvr
define replicates_smoothed(messages : String[Fin 48], alpha : Real) : R.Recording[Fin 4, Fin 48] !{random} =
    traverse([0, 1, 2, 3], i -> simulate_smoothed(messages, alpha))

define checked(draws : R.Recording[Fin 4, Fin 48], i : Int) : D.Trend !{} =
    D.preference_check(draws[i])

export define replicated_checks(messages : String[Fin 48], alpha : Real) : D.Trend[Fin 4] !{random} =
    let draws <- replicates_smoothed(messages, alpha)
    let checks <- traverse([0, 1, 2, 3], i -> checked(draws, i))
    return checks
```

```qvr
experiment replicated_preference_checks
    program replicated_checks
    data messages <- "../data/messages.json"
    sweep alpha in [0.1, 1.0, 20.0]
    infer sample
    seed 52
```

```{experiment} replicated_preference_checks
:hash: bb2281d6705625155c51fba4a96a9118dfa8a3b25881437ef9296ec3f4383d82
:program: 517801690f357b8954cdcae4a2a2e352569b862e99a1759294e38cb5eaff4ad3
:data: messages@blake3:fac64be9608375d377a5c0f52c4f5855880c3a57cce1b4b5f79dee6581703c0e
[alpha=0.1] value = [{"residuals": 0.15813927625084814, "slope": 0.0010386778287705424, "standard_error": 0.04885835878447634}, {"residuals": 0.08314751712426122, "slope": -0.04505756058632747, "standard_error": 0.044061905123679634}, {"residuals": 0.07760348271584251, "slope": 0.0036187727756805403, "standard_error": 0.037454775875766406}, {"residuals": -0.004348053747040739, "slope": 0.07826633882261361, "standard_error": 0.040170767062375046}]
[alpha=1.0] value = [{"residuals": 0.09436584126335372, "slope": 0.006880927288225812, "standard_error": 0.046640752888645755}, {"residuals": 0.10205734630641278, "slope": -0.033532065824967094, "standard_error": 0.045782500918665}, {"residuals": -0.0054186465388121885, "slope": 0.0012372276997700568, "standard_error": 0.03689629664431613}, {"residuals": -0.04569786705560189, "slope": 0.09093214128353273, "standard_error": 0.04035744102772539}]
[alpha=20.0] value = [{"residuals": 0.008166338248214286, "slope": -0.012552319738220425, "standard_error": 0.05405184180954647}, {"residuals": -0.036032592689431514, "slope": -0.022433076638161863, "standard_error": 0.04635273792324451}, {"residuals": -0.0910335832808949, "slope": 0.0156077243924611, "standard_error": 0.051398826585363995}, {"residuals": 0.0024251476147869274, "slope": 0.0373397618176425, "standard_error": 0.04542447805566859}]
```

Table 1 gives the slope in each replicate, the mean across replicates,
and its standard error, computed as the sample standard deviation of the
four slopes divided by two.

| $\alpha$ | Replicate 1 | Replicate 2 | Replicate 3 | Replicate 4 | Mean | Standard error |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 0.0010 | $-0.0451$ | 0.0036 | 0.0783 | 0.0095 | 0.0255 |
| 1 | 0.0069 | $-0.0335$ | 0.0012 | 0.0909 | 0.0164 | 0.0264 |
| 20 | $-0.0126$ | $-0.0224$ | 0.0156 | 0.0373 | 0.0045 | 0.0136 |

When the preference used in the evaluation is too strong ($\alpha=20$),
two slopes are negative and two are positive, with a mean close to zero.
When the preference is too weak ($\alpha=0.1$), three slopes are positive,
as they are when the preference is correct. Each mean is within one
standard error of zero, suggesting that with 48 recordings per replicate
the sign of the slope gives us little basis for distinguishing the three
conditions.

## Correlated reference errors

A second question is whether the [paired reference
diagnostic](../../transcription_eval/transcription_eval/paired_diagnostic.qvr.md) detects errors that
two transcribers make together. For instance, the transcribers might
both omit tone marks on the same words. We could vary the proportion
of words on which they share this convention while holding fixed each
transcriber's marginal probability of omitting a mark. The comparison
would then be between the observed count of shared deviations and the
distribution of that count under conditionally independent transcriptions.
