# Which vowel substitutions change tone?

In the [example study](../../../../packages/transcription_eval/transcription_eval/example_study.qvr.md),
a vowel substitution changes the tone alone, the quality alone, or both.
Let $s_j$ be entry $j$ of `shares` in a posterior draw from the
[recognizer fit](../../../../packages/transcription_eval/transcription_eval/recognizer.qvr.md).
The first three entries apply to vowels, and the fourth applies to
consonants. Conditional on substituting for a vowel, the probability of
changing tone alone is thus $s_0/(s_0+s_1+s_2)$.

We compute the three probabilities at each draw before taking their
posterior means and standard deviations.

```qvr
import transcription_eval.study_contract
import transcription_eval.recognizer as R
link StudyData = transcription_eval.example_study

record Summary {mean : Real, sd : Real}
record Changes {tone_only : Summary, quality_only : Summary, both : Summary}

define summarize(xs : Real[Fin 200]) : Summary !{} =
    let m = sum(xs) / 200.0
    let ss = sum(map(xs, x -> (x - m) * (x - m)))
    return {mean = m, sd = sqrt(ss / 199.0)}

export define probabilities(shares : Real[Fin 200, Fin 4]) : Changes !{} =
    let normalized = map(shares, s -> s / (s[0] + s[1] + s[2]))
    let tone <- summarize(map(normalized, s -> s[0]))
    let quality <- summarize(map(normalized, s -> s[1]))
    let both <- summarize(map(normalized, s -> s[2]))
    return {tone_only = tone, quality_only = quality, both = both}

experiment vowel_substitutions
    program probabilities
    data shares <- experiment R.example_fit [select=draws(200, shares)]
    infer sample
    seed 1
```

```{experiment} vowel_substitutions
:hash: 35ac66e2b521a3f00b699bd5231801bfd009be1d4a9f18795084e039c0ac00ac
:program: 3af6a00b6bd2f0c1bbde7684b21f41dd02b84cb22591571c1908e207f02b4a5c
value = {"both": {"mean": 0.3805784234017567, "sd": 0.14626266775265684}, "quality_only": {"mean": 0.14847368312607126, "sd": 0.10993255343047241}, "tone_only": {"mean": 0.4709478934721721, "sd": 0.14048698915632024}}
```

Given a vowel substitution, the posterior mean probability of a change
in tone is $0.471 + 0.381 = 0.852$, since changes in both tone and quality
also count. The [tone error rate](../../../../packages/transcription_eval/transcription_eval/measures.qvr.md)
counts these changes per intended vowel, including vowels the recognizer
copies or deletes.
