# Simulations

We simulate transcriptions at known parameter values to ask three questions.
First, how well does the evaluation recover the rates of the perception component?
Second, how do the adjusted and unadjusted rates change with the token vocabulary?
Third, which departures from the model can its diagnostics detect? We describe
the common design below and link to the chapters that test these questions.

## Design

A seeded QVR experiment draws the transcriptions from the model at fixed
parameter values. The evaluation experiments read those draws and compute the
estimates reported beside the generating values. The `qvr weave --check`
command compares the recorded experiment identifiers with the ones obtained
from the current declarations, inputs, and seeds.

The results for recovery, the two objectives, writing conventions, and
posterior approximation come from runs with Quivers `6ffebc425` and
ArcWeight `9b0a42b`. We retain their original experiment and run identifiers.
An experiment identifier computed from the workspace sources
describes the new plan. A refreshed result requires a run under the current
runtime.

Table 1 lists the questions the simulations address, what each varies, and what it shows.

| Chapter | Question | Comparison | Result |
| --- | --- | --- | --- |
| [recovery](recovery.qvr.md) | Are the perception rates recovered? | the vocabulary's skew; adjusted and unadjusted fits | estimates and intervals compared with generating values |
| recovery | Are the adjusted rates stable when the vocabulary changes? | the vocabulary's skew, with perception fixed | adjusted and unadjusted rates across vocabularies |
| [objectives](objectives.qvr.md) | Does the expected objective inflate rates? | reference noise | differences between marginal and expected fits by noise level |
| [identification](identification.qvr.md) | What do the references identify? | one reference per recording with a fixed message prior | precision of the fitted reference channel |
| [conventions](conventions.qvr.md) | Are conventions separable from error? | restrictions on writing, anchors, and unknown readings | recovery with and without restrictions |
| [misspecification](misspecification.qvr.md) | Which departures do the diagnostics detect? | weak or strong preference and correlated reference errors | fitted and observed residuals |
| [limits](limits.qvr.md) | Do results depend on approximations? | closure and state limits, number of posterior samples | estimates as limits relax |

## The simulated study

All simulations use [the example study](../../transcription_eval/transcription_eval/example_study.qvr.md), whose alphabet has
two vowel qualities with two tones each, so that the measures of tone and quality are exercised.
The intended messages are a fixed design of 48 messages of one to three words, listed in the
simulation package's `data/messages.json`. Each simulation holds these messages fixed
and draws transcriptions for them. The [finite-state perception component](../../transcription_eval/transcription_eval/machines.qvr.md)
inserts with probability 0.10 and distributes those insertions evenly over
the alphabet. The deletion probability is 0.10 in every symbol class, and
the substitution probability is 0.15 for vowels and consonants. Of the vowel
substitutions, 0.5 change tone alone, 0.3 change quality alone, and 0.2 change
both.

The recognizer's channel normalizes the product of perception and preference
over transcriptions. The unigram preference in this study gives greater
probability to short transcriptions of frequent tokens than to long
transcriptions of rare tokens. The transcriptions the model generates should thus contain more deletions and
substitutions toward frequent tokens than the perception rates alone would produce. This preference effect may be smaller with a larger vocabulary.

The recovery experiments use `sample` on the same channel relation that
the evaluation fits, with each intended message observed. The
[misspecification experiments](misspecification.qvr.md) change the relation
between the generator and the fitted model.
