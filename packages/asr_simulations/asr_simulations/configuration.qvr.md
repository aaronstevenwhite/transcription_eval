# Configuring a study

A study fixes the relation between transcriptions and messages, the preference over
the recognizer's outputs, and the evidence from which we infer what was said. We
describe the inputs of the [example study](../../transcription_eval/transcription_eval/example_study.qvr.md),
the fit appropriate to each reference design, and the records that make those
fits reproducible.

## Study inputs

The table lists the files read by the example study. Paths in a relation declaration or an
experiment's `data` clause are relative to the file containing that clause.

| File | Contents | Used to construct |
| --- | --- | --- |
| `packages/transcription_eval/data/spelling.tsv` | `grapheme` in `Gamma` and its corresponding `phone` in `Sigma` | The single-symbol reading, whose closure reads a transcription |
| `packages/transcription_eval/data/vocabulary.tsv` | `piece`, the transcription string of a subword token, and `count`, a nonnegative token count from the training text | The weighted vocabulary and its unit-weight copy |
| `packages/transcription_eval/data/message_units.tsv` | `unit` written over `Sigma`, and its nonnegative `count` in the message sample | The prior over messages used with noisy references |
| `packages/transcription_eval/data/recordings.json` | Array of records with string fields `reference` and `recognized`, both written over `Gamma` | The observed inputs of the trusted-reference fit and the raw rates |
| `packages/asr_simulations/data/messages.json` | Array of intended message strings over `Sigma` | The inputs of the simulations |

For the single-symbol reading in the example, write one row per grapheme, including a
row for the word boundary `#`. For a lexicon over longer strings, replace the reading
relation with one that has exactly one accepting path from each relevant transcription to its
reading. The same convention for representing word boundaries must be used in the reading, in
the vocabulary, and in the observations.

Set `utterances()` to the number of utterances from which the token counts were obtained and
`messages_counted()` to the number of messages from which the message-unit counts were obtained.
These counts determine the probabilities of ending an utterance or a message. The example
uses `smoothing() = 1.0` for both distributions. The [preference chapter](../../transcription_eval/transcription_eval/preference.qvr.md)
gives the unigram implemented here and the conditions under which an n-gram preference
can be substituted.

Each object in the recording file pairs the reference and recognizer
transcriptions of one recording.

```json
[
  {"reference": "bá#ci", "recognized": "ba#ci"}
]
```

Bind the recording file in each experiment that reads it. The fits `fit_trusted` and
`fit_rates` take the number of recordings as a static parameter, which the experiment infers
from the input. For the whole-study summaries `raw_rates`, `implied_rates`,
`confusion_check`, and `preference_check`, replace `Fin 48` with the study's
recording count. To compare two recognizers, keep the references and recording
order fixed and use each recognizer's own outputs and training-text token counts.

## Alphabets and reported classes

Declare `Sigma` for messages and `Gamma` for transcriptions. The function `symbols()` returns
one row per symbol of `Sigma` in declaration order. Each row gives the symbol's class and a vector
of substitution classes, again in alphabet order. A value of `-1` excludes the corresponding
substitution from the perception component. The `Group` object has one element per symbol class.

For a new language, write a study module that matches the [study signature](../../transcription_eval/transcription_eval/study_contract.qvr.md).
Link it from the module that runs the evaluation, as in the following example.

```text
import transcription_eval.study_contract
import transcription_eval.recognizer as R
link StudyData = transcription_eval.example_study
```

Replace the right-hand side of the link with your study module. The evaluation modules use
its alphabets to determine the extents of the perception weights and the symbol table. The
example uses three symbol classes. Changing that inventory also requires changing `Group` in
the study signature and the priors and masks that use those classes. For instance, the tone
mask in [the measures chapter](../../transcription_eval/transcription_eval/measures.qvr.md) counts both a change of tone alone and a
change of tone with a change of quality. The two masks can count one substitution in both
rates, each with its own denominator.

A rate for a class is defined when its denominator is positive. If a corpus
contains no symbols of the relevant class, retain the underlying tally or omit
the rate from the comparison.

## Checks before fitting

We check the reading and the preference separately. For a valid transcription with an
unambiguous, unit-weight reading, the reading relation's weight with its message tape
unobserved is one. Positive preference mass means that the recognizer's transcription can
be written as a concatenation of tokens with positive weight. A long string may have a positive mass that underflows to zero.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
link StudyData = transcription_eval.example_study
import transcription_eval.machines as M
import transcription_eval.preference as Pref
import transcription_eval.references as Ref
import transcription_eval.recognizer as R
import asr_simulations.objectives as O

export record RecordingMass {reference_reading : Real, recognized_reading : Real, preference : Real}

export define reading_mass(transcription : String, lim : S.Limits) : Real !{} =
    M.read.weight(M.read.tape0(transcription), M.read.any1, {}, lim)

export define inspect_recording(reference : String, recognized : String) : RecordingMass !{} =
    let lim <- Study.limits()
    let reference_reading <- reading_mass(reference, lim)
    let recognized_reading <- reading_mass(recognized, lim)
    let preference <- Pref.prior(recognized)
    return {reference_reading = reference_reading, recognized_reading = recognized_reading, preference = preference}

experiment check_pair
    program inspect_recording
    fix reference = "bá#ci"
    fix recognized = "ba#ci"
    infer sample
    seed 1
```

Run `qvr check` from the repository root to check the study declarations, then
run `check_pair` to compute the three masses for the example.

```sh
qvr check packages/transcription_eval/transcription_eval/example_study.qvr.md
qvr experiment run packages/asr_simulations/asr_simulations/configuration.qvr.md:check_pair
```

## Choosing the fit

The table gives the fit appropriate to each reference design and the parts of the example that
implement it. When the reference channel is estimated, the parameters used for inferring
messages are held fixed while the recognizer is fit.

| Evidence about the message | Fit or example |
| --- | --- |
| One trusted reference with a known reading | Run `example_fit` in [Fitting the perception component](../../transcription_eval/transcription_eval/recognizer.qvr.md), or `rates_example` in [Error rates](../../transcription_eval/transcription_eval/measures.qvr.md) to summarize rates across posterior draws. |
| One noisy reference with calibrated channel weights and a message prior | Draw candidates under the reference posterior, then fit `O.fit_marginal` from [The two objectives](objectives.qvr.md). The same candidate draws can be used for `O.fit_expected` to compare objectives. |
| One noisy reference whose channel must be estimated | The [identification study](identification.qvr.md) implements `fit_reference` with the message prior fixed. Use calibration evidence when fixing the channel for the recognizer's fit. The one-reference fit illustrates the uncertainty about how to allocate disagreement between the message and the channel. |
| Two noisy references with calibrated channels and a message prior | Run [the paired candidate experiment](#two-calibrated-transcribers) with independent weights. Pass the resulting candidates to the same marginal or expected recognizer objectives. |
| Unknown writing convention of the recognizer | [Conventions and errors](conventions.qvr.md) adds a restricted writing relation. `fit_lowering` permits tone dropping, and `fit_both` also permits tone raising. The declarations specify which symbol pairs can be related and which writing parameters those pairs share. |

For a noisy reference, the candidate sampler below reads only the reference field when it
draws a message. Pass the weights of the calibrated reference channel together with those of
the message prior as `w`. The recognizer's transcription is carried into the fitted data
unchanged. Repeated candidates are retained since each draw represents one term of the
Monte Carlo average.

```qvr
define draw_candidate(reference : String, w : Ref.posterior.Weights, lim : S.Limits) : String !{random} =
    let path <- Ref.posterior.sample(Ref.posterior.any0, Ref.posterior.tape1(reference), w, lim)
    Ref.posterior.text0(path.tape0)

export define attach_candidates(recording : R.Recording, w : Ref.posterior.Weights, lim : S.Limits) : O.Noisy !{random} =
    let candidates <- traverse([0, 1, 2, 3], i -> draw_candidate(recording.reference, w, lim))
    return {reference = recording.reference, recognized = recording.recognized, candidates = candidates}

export define sample_candidates[n : Nat](recordings : R.Recording[Fin n], noise : Real) : O.Noisy[Fin n] !{random} =
    let w <- O.reference_posterior(noise)
    let lim <- Study.limits()
    traverse(recordings, r -> attach_candidates(r, w, lim))

export define example_candidates(reference : String, recognized : String, noise : Real) : O.Noisy[Fin 1] !{random} =
    sample_candidates([{reference = reference, recognized = recognized}], noise)

experiment candidate_example
    program example_candidates
    fix reference = "bá#ci"
    fix recognized = "ba#ci"
    fix noise = 0.02
    infer sample
    seed 41
```

Run the candidate experiment on the same pair used in `check_pair`.

```sh
qvr experiment run packages/asr_simulations/asr_simulations/configuration.qvr.md:candidate_example
```

In `candidate_example`, `noise` sets the example channel's insertion and deletion
probabilities. `O.reference_perception`, called by `O.reference_posterior`, sets its
substitution probabilities as a function of `noise`. With a calibrated channel, bind `w`
to the calibrated weights instead.

To apply the fit to a recording file, set the candidate experiment's program to
`sample_candidates` and replace the fixed strings with a `data recordings <- "..."` clause.
Then bind the candidate experiment's result in the recognizer fit, for instance with
`data recordings <- experiment candidate_example` when the two experiments are declared in
the same module. The objectives simulation compares four, sixteen, and sixty-four candidates
using distinct record types, each with the corresponding candidate extent.

When a human transcriber is the system being evaluated, omit that transcriber's output
from the evidence used to infer the message for their recording. For several references,
a missing transcription contributes no factor to the reference posterior. The empty string
is a transcription and would contribute a likelihood under its transcriber's channel.

### Two calibrated transcribers

For a recording with two reference transcriptions, pass both strings and the calibrated weights
of both channels to the sampler. The example calibrates the two channels separately with
`first_noise` and `second_noise`. For a study with calibrated channel weights, pass those
weights as `first` and `second` to `Ref.paired_weights` in the candidate experiment.

```qvr
export record PairedRecording {first_reference : String, second_reference : String, recognized : String}

export define attach_paired_candidates(recording : PairedRecording, w : Ref.paired_posterior.Weights, lim : S.Limits) : O.Noisy !{random} =
    let candidates <- traverse([0, 1, 2, 3], i -> Ref.paired_candidate(recording.first_reference, recording.second_reference, w, lim))
    return {reference = recording.first_reference, recognized = recording.recognized, candidates = candidates}

export define sample_paired_candidates[n : Nat](recordings : PairedRecording[Fin n], first_noise : Real, second_noise : Real) : O.Noisy[Fin n] !{random} =
    let first <- O.reference_perception(first_noise)
    let second <- O.reference_perception(second_noise)
    let prior <- Ref.prior_weights()
    let w <- Ref.paired_weights(first, second, prior)
    let lim <- Study.limits()
    traverse(recordings, r -> attach_paired_candidates(r, w, lim))

export define example_paired_candidates(first_reference : String, second_reference : String, recognized : String, first_noise : Real, second_noise : Real) : O.Noisy[Fin 1] !{random} =
    sample_paired_candidates([{first_reference = first_reference, second_reference = second_reference, recognized = recognized}], first_noise, second_noise)

experiment paired_candidate_example
    program example_paired_candidates
    fix first_reference = "a"
    fix second_reference = "á"
    fix recognized = "a"
    fix first_noise = 0.02
    fix second_noise = 0.08
    infer sample
    seed 41
```

Run `paired_candidate_example` to draw the candidates. For an experiment in this chapter
that runs `O.fit_marginal`, bind `data recordings <- experiment paired_candidate_example`.

```sh
qvr experiment run packages/asr_simulations/asr_simulations/configuration.qvr.md:paired_candidate_example
```

The result retains the first transcription in the `reference` field to match the recognizer
fit's input record. The fit reads the candidates and the recognizer's transcription. Retain
both transcriptions in the input data, since both determine the candidates. If a recording
has only one reference, use the single-reference sampler with the weights calibrated for the
transcriber present.

## Inference and saved results

The example fit uses a uniform prior for insertion and a Dirichlet(1, 1, 1)
prior over deletion, substitution, and copying for each symbol class before
imposing the table of permitted substitutions. A separate uniform Dirichlet
prior governs the four substitution shares. If calibration evidence informs
the Beta or Dirichlet concentrations, report the concentrations with the data
and the seed.

The example uses `svi(steps = 300, learning_rate = 0.05, draws = 200)` for a mean-field
approximation. [Approximations](limits.qvr.md) also gives a longer run of the
same variational procedure and a four-chain `nuts` fit. When using the sampler, read the
chain diagnostics and Monte Carlo errors along with the estimates.

The study sets `states = 200000`, `work = 4000000`, and `closure = 256`. The first two bound
constructed states and arc work. The third bounds the size of a cycle resolved by direct
closure. A query may use an iterative solve for a cycle beyond that limit. Its relative
tolerance and iteration cap default to `1e-13` and `100000`, respectively. For a larger study
that exceeds a resource limit, raise the named limit and check the resulting normalizers
or other path sums at two settings that complete.

Use `qvr experiment run` with the chapter path followed by the experiment name, as in
`check_pair` above. It prints the point and run identities and stores each run in the
project cache. An `infer sample` computation such as `check_pair` returns a value. A fit
such as `rates_example` instead stores draws and summaries for its parameters and reported
quantities. In `rates_example`, these include one `report` per error rate, separate from
the sample sites that parameterize the perception component.

Retain the input tables, experiment declarations, software versions, and run
identifiers for each comparison. To insert summaries at a chapter's experiment
directives, run `qvr weave PATH --root packages/transcription_eval --root packages/asr_simulations`.
Add `--check` to compare the stored summaries with the inputs and runs.
