# A noisy-channel evaluation of speech recognizers

## Abstract

We present a framework for evaluating automatic speech recognizers that treats the recognizer
and the reference transcribers as noisy channels from a latent intended message to a
transcription. We factor the recognizer's channel into a perception component and a fixed
preference over the token strings its subword vocabulary allows. We fit the perception
component against the posterior over the message given only the references and report the error
rates it implies alongside the raw rates. In simulations with a trusted reference, adjusting
for token preference largely removes the overestimation of deletion, though the adjusted fits
overestimate insertion.

## Introduction

The word error rate is a standard measure of the performance of an automatic speech
recognizer. We count the substitutions, deletions, and insertions in a minimum-cost alignment
of the recognizer's transcription with the reference and divide their sum by the number of
words in the reference [@morris2004wer]. The analogous calculation over characters gives the
character error rate. Both measures treat the reference as the message the speaker intended and
attribute every mismatch to the recognizer.

Consider [the example study](example_study.qvr.md), whose alphabet distinguishes a low and a
high tone on each vowel, so that *ba* and *bá* differ only in tone. Suppose that the references
for a set of recordings mark tone and that a recognizer writes *ba* for a recording whose
reference has *bá*. This mismatch counts as one character error and may reflect a misperception
of tone by the recognizer. We consider three other ways the mismatch may arise.

First, for a recognizer that emits subword tokens, several token strings may yield
the same transcription [@kudo2018subword]. For instance, in the example study, the
recognizer can produce *bá* either as a single token or as *b* followed by *á*. The
tokens *á* and *bá* occur 4 and 2 times in the training text, against 40 and 50 times
for *a* and *ba*. Under the unigram preference we define below, both tokenizations of
*bá* thus have lower probability than their counterparts for *ba*.

Second, the reference is itself a transcription, produced by a listener who may mishear.
Third, transcribers differ in their conventions (e.g. in whether they mark tone at all or in
whether they write disfluencies), and such differences in style may account for a substantial
portion of the measured error [@wagner2026transcription].

Aligning normalized transcriptions is a standard way to account for differences in convention.
Normalization resolves differences anticipated by its rules and leaves the effects of the
vocabulary and the reliability of the reference unmodeled. It also discards any contrast
(e.g. tone) that some transcriber's convention leaves unwritten.

We propose to evaluate the recognizer by treating it and each reference transcriber as a noisy
channel from a latent intended message to a transcription. We factor the recognizer's channel
into (i) a perception component that relates the intended message to the message the recognizer
perceives and (ii) a preference over token strings. We estimate the preference from the
tokenizer and the training text alone and hold it fixed while fitting perception against the
reference-only posterior over messages. The fitted component determines the reported rates.

We represent each component as a weighted finite-state transducer. We use stochastic edit
transducers for perception [@ristad1998learning] and treat the reference transcribers as
annotators [@dawid1979maximum; @passonneau2014benefits]. We compute the posterior over the
intended message by inference in a graphical model over strings [@dreyer2009graphical]. With
a single trusted reference, the evaluation reduces to fitting an edit transducer with the
preference factored out. The same model also accommodates several noisy references whose
channels are known or estimated and transcribers whose writing conventions are unknown.

The rates characterize the fitted perception component with the explicit preference factor
removed. The component itself may depend on the preference, so attributing the resulting
rates to a recognizer operating independently of its tokenizer would require further assumptions
about the audio. [The generative model](model.qvr.md) explains why the tokenizer's
influence can persist after we remove the explicit preference factor.

We find two patterns in the [simulations](../../asr_simulations/asr_simulations/index.qvr.md).
First, with a trusted reference, adjusting for token preference lowers the
mean estimate of vowel deletion from 0.358 to 0.091 when the vocabulary
favors low tones and from 0.318 to 0.112 when the two tones are equally
frequent. Both adjusted estimates are close to the generating probability
of 0.10, though the adjusted estimates of insertion average more than twice
their generating value of 0.10 under both vocabularies. Second, with a
noisy reference, averaging the log likelihood over candidate messages
gives a higher estimate of insertion than taking the log of the average
likelihood at each of the three noise levels we consider. With four
candidates per recording, both objectives overestimate insertion.

After defining the generative model and deriving the recognizer's channel
([model](model.qvr.md)), we give the finite-state representation of each component
([machines](machines.qvr.md)) and of the token preference in particular
([preference](preference.qvr.md)). We then turn to the reference channels and the posterior
over the message ([references](references.qvr.md)), to the fit of the perception component
([recognizer](recognizer.qvr.md)), and to the error rates and their uncertainty
([measures](measures.qvr.md)). Finally, we describe checks on the model's assumptions
([diagnostics](diagnostics.qvr.md)) and how a study is configured under each condition the
framework supports ([configuration](../../asr_simulations/asr_simulations/configuration.qvr.md)).

## Reading this document

The QVR code blocks implement the formalization in each chapter. Table 1 of
[model](model.qvr.md) lists the symbols and the chapters that declare them. The simulation
study imports the modules unchanged and applies them to data drawn from the model.

See [installation](../../../docs/installation.md) for the required versions of Quivers and
ArcWeight.

## Related work

**Stochastic edit models.** Ristad and Yianilos [@ristad1998learning] define a distribution
over pairs of strings by assigning probabilities to edit operations, and they estimate those
probabilities from data. Eisner [@eisner2002parameter] extends this estimation to arbitrary
probabilistic finite-state transducers using the expectation semiring, and Cotterell et al.
[@cotterell2014stochastic] condition each edit on its context. We use this machinery to
estimate the edit probabilities that the evaluation reports.

**Models of annotation.** Dawid and Skene [@dawid1979maximum] estimate the error rates of
observers who each classify the same items when the true class of an item is not observed,
and Passonneau and Carpenter [@passonneau2014benefits] argue for evaluating annotations with
such a model in place of agreement measures. Our reference channels are models of this kind
in which the latent class is a string and an observer's error rates are the weights of a
transducer. As in graphical models over strings [@dreyer2009graphical], the posterior over
the latent string can then be represented as a weighted finite-state acceptor.

**Transcription conventions.** Wagner et al. [@wagner2026transcription] argue that
recognizers treat transcription style (verbatim v. intended wording) as an uncontrolled latent
variable, and they make the style controllable by conditioning the decoder on tokens that name
it. They also show that the choice between a verbatim and an intended reference alone changes
the measured word error rate. In our evaluation, the writing step of each reference
channel represents that transcriber's conventions. The likelihood can thus account
for differences in writing when we score transcriptions of a shared message.
