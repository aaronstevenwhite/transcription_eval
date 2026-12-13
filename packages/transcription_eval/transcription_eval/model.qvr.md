<!-- draft: prose and mathematics only; the declarations live in the chapters that implement each component -->

# The generative model

A speaker produces audio from an intended message, and one or more transcribers, human or
automatic, each produce a transcription from that audio. We derive the noisy channel each
transcriber induces between messages and transcriptions, then factor the recognizer's channel
into perception and token preference. The standard evaluation arises as a special case when
one reference records the message without error.

## Messages, audio, and transcriptions

Each recording has a latent intended message $\mathbf{m} \in \Sigma^{**}$, i.e. a sequence of
words over an alphabet $\Sigma$ that may be unknown. The speaker produces audio $\mathbf{a}$
from the message according to
$\mathbf{a} \mid \mathbf{m} \sim \text{speak}(\mathbf{a} \mid \mathbf{m})$.

Each transcriber $j$ in a set $\mathcal{J}$ then produces a transcription
$\mathbf{t}_j \in \Gamma^{**}$ from the audio according to
$\mathbf{t}_j \mid \mathbf{a} \sim \text{transcribe}_j(\mathbf{t}_j \mid \mathbf{a})$, where
$\Gamma$ is the known alphabet in which transcriptions are written. The recognizer and
the reference transcribers differ in the structure of $\text{transcribe}_j$.

## The recognizer and its token preference

The recognizer emits a token string $\mathbf{v} \in V^*$, where $V \subseteq \Gamma^*$ is its
subword vocabulary. Its transcription is $\mathbf{t}_\text{ASR} = \text{detok}(\mathbf{v})$,
where $\text{detok}: V^* \rightarrow \Gamma^{**}$ concatenates the tokens and splits the result
at word boundaries. This map is many-to-one, since several token strings can usually yield the
same transcription.

Some transcriptions may be harder for the recognizer to produce solely because of the
structure of its vocabulary. To represent this effect, we factor the distribution over token
strings into an audio-dependent evidence term and a fixed token preference.

$$\text{transcribe}_\text{ASR}(\mathbf{v} \mid \mathbf{a}) \propto \text{evidence}(\mathbf{a}, \text{detok}(\mathbf{v})) \cdot \text{prefer}(\mathbf{v})$$

The evidence term $\text{evidence}(\mathbf{a}, \mathbf{t})$ depends on the audio and the
transcription, so all tokenizations of the same transcription receive the same evidence
score. The preference $\text{prefer}(\mathbf{v})$ is fixed for each token string.

To obtain the recognizer's distribution over transcriptions, we sum over all token strings
that $\text{detok}$ maps to each transcription.

$$\text{transcribe}_\text{ASR}(\mathbf{t} \mid \mathbf{a}) \propto \text{evidence}(\mathbf{a}, \mathbf{t}) \cdot \text{prefer}^*(\mathbf{t}) \qquad \text{prefer}^*(\mathbf{t}) = \sum_{\mathbf{v}:\, \text{detok}(\mathbf{v}) = \mathbf{t}} \text{prefer}(\mathbf{v})$$

The vocabulary thus induces a prior $\text{prefer}^*$ over transcriptions. A transcription
whose every tokenization uses rare tokens receives a low prior, so the recognizer needs
correspondingly stronger evidence to output it.

## Channels from messages to transcriptions

We integrate out the audio to obtain each transcriber's channel from intended messages to
transcriptions.

$$\text{channel}_j(\mathbf{t}_j \mid \mathbf{m}) = \int \text{transcribe}_j(\mathbf{t}_j \mid \mathbf{a})\, \text{speak}(\mathbf{a} \mid \mathbf{m})\, \mathrm{d}\mathbf{a}$$

The transcriptions are conditionally independent given the audio. Integrating over the
audio can induce dependence among transcriptions of the same intended message.

$$\begin{aligned}
p(\{\mathbf{t}_j\}_{j \in \mathcal{J}} \mid \mathbf{m}) &= \int \prod_{j \in \mathcal{J}} \text{transcribe}_j(\mathbf{t}_j \mid \mathbf{a})\, \text{speak}(\mathbf{a} \mid \mathbf{m})\, \mathrm{d}\mathbf{a} \\
&\neq \prod_{j \in \mathcal{J}} \int \text{transcribe}_j(\mathbf{t}_j \mid \mathbf{a})\, \text{speak}(\mathbf{a} \mid \mathbf{m})\, \mathrm{d}\mathbf{a} = \prod_{j \in \mathcal{J}} \text{channel}_j(\mathbf{t}_j \mid \mathbf{m})
\end{aligned}$$

For instance, two transcribers who hear the same noisy recording may make the same error.
In the evaluation we assume conditional independence given the message, so that
$p(\{\mathbf{t}_j\}_{j \in \mathcal{J}} \mid \mathbf{m}) = \prod_{j \in \mathcal{J}} \text{channel}_j(\mathbf{t}_j \mid \mathbf{m})$.
We describe a diagnostic for this assumption and consider how a shared covariate for
properties of the recording may relax it.

## The recognizer's perception component

To relate the recognizer's channel to an error model over messages, we assume (i) that
the evidence depends on a transcription only through its reading and (ii) that the resulting
weights over perceived messages have finite total mass.

We take $\text{read}: \Gamma^{**} \rightarrow \Sigma^{**}$ to be a known function from
transcriptions to messages (e.g. a grapheme-to-phoneme map). We also assume a function $e$
such that $\text{evidence}(\mathbf{a}, \mathbf{t}) = e(\mathbf{a}, \text{read}(\mathbf{t}))$.
Two transcriptions with the same reading thus receive the same evidence score for a given
recording, though their preferences may differ. We obtain the distribution over
transcriptions by normalizing the product of the evidence and preference.

$$\text{transcribe}_\text{ASR}(\mathbf{t} \mid \mathbf{a}) = \frac{e(\mathbf{a}, \text{read}(\mathbf{t}))\, \text{prefer}^*(\mathbf{t})}{Z(\mathbf{a})} \qquad Z(\mathbf{a}) = \sum_{\mathbf{u}} e(\mathbf{a}, \text{read}(\mathbf{u}))\, \text{prefer}^*(\mathbf{u})$$

Substituting this distribution into the definition of the channel places the fixed
preference outside the integral over the audio, since its value depends only on the
transcription.

$$\text{channel}_\text{ASR}(\mathbf{t} \mid \mathbf{m}) = \text{prefer}^*(\mathbf{t}) \int \frac{e(\mathbf{a}, \text{read}(\mathbf{t}))}{Z(\mathbf{a})}\, \text{speak}(\mathbf{a} \mid \mathbf{m})\, \mathrm{d}\mathbf{a} = B(\text{read}(\mathbf{t}) \mid \mathbf{m})\, \text{prefer}^*(\mathbf{t})$$

where $B(\mathbf{r} \mid \mathbf{m}) = \int \frac{e(\mathbf{a}, \mathbf{r})}{Z(\mathbf{a})}\, \text{speak}(\mathbf{a} \mid \mathbf{m})\, \mathrm{d}\mathbf{a}$
is the integral evaluated at a possible perceived message $\mathbf{r} \in \Sigma^{**}$.

To obtain a probability distribution over perceived messages from the weights
$B(\cdot \mid \mathbf{m})$, we assume that their total mass
$K(\mathbf{m}) = \sum_{\mathbf{r} \in \Sigma^{**}} B(\mathbf{r} \mid \mathbf{m})$ is finite
and positive. We then define
$\text{perceive}_\text{ASR}(\mathbf{r} \mid \mathbf{m}) = B(\mathbf{r} \mid \mathbf{m}) / K(\mathbf{m})$,
which we refer to as the recognizer's perception component.

The channel sums to one over transcriptions, which gives
$1 = K(\mathbf{m}) \sum_{\mathbf{u}} \text{perceive}_\text{ASR}(\text{read}(\mathbf{u}) \mid \mathbf{m})\, \text{prefer}^*(\mathbf{u})$.
We solve for $K(\mathbf{m})$ and substitute it back into the channel.

$$\text{channel}_\text{ASR}(\mathbf{t} \mid \mathbf{m}) = \frac{\text{perceive}_\text{ASR}(\text{read}(\mathbf{t}) \mid \mathbf{m})\, \text{prefer}^*(\mathbf{t})}{\sum_{\mathbf{u}} \text{perceive}_\text{ASR}(\text{read}(\mathbf{u}) \mid \mathbf{m})\, \text{prefer}^*(\mathbf{u})}$$

Under the two assumptions, this expression describes the same channel that we defined by
integrating out the audio. Any particular form that we give $\text{perceive}_\text{ASR}$,
such as the stochastic edit transducer we use below, is a further modeling restriction.

## What the perception component measures

We fit $\text{perceive}_\text{ASR}$ with the preference held fixed and report the rates
implied by the perception component alone. The dependence of $B$ on $Z(\mathbf{a})$ means
that $\text{perceive}_\text{ASR}$ may itself depend on $\text{prefer}^*$.

The reported rates describe the fitted component with the explicit preference factor
removed. Interpreting them as the rates a recognizer would exhibit independently of its
tokenizer would require further assumptions about how the audio model represents that
influence.

## Reference transcribers

The reference transcriber first perceives a message in the latent string space given the
intended message,
$\mathbf{m}'_j \mid \mathbf{m} \sim \text{perceive}_j(\mathbf{m}'_j \mid \mathbf{m})$.
The transcriber then writes what they perceived according to their conventions,
$\mathbf{t}_j \mid \mathbf{m}'_j \sim \text{write}_j(\mathbf{t}_j \mid \mathbf{m}'_j)$.
We sum over perceived messages to obtain the channel.

$$\text{channel}_j(\mathbf{t} \mid \mathbf{m}) = \sum_{\mathbf{r} \in \Sigma^{**}} \text{perceive}_j(\mathbf{r} \mid \mathbf{m})\, \text{write}_j(\mathbf{t} \mid \mathbf{r})$$

The writing step maps $\Sigma^{**}$ to $\Gamma^{**}$ and represents the transcriber's
conventions (e.g. how they spell a particular contrast).

## The message is latent

The references give partial information about the latent intended message. We represent
that information as the posterior over the message given the references.

$$p(\mathbf{m} \mid \{\mathbf{t}_j\}_{j \in \mathcal{J}}) \propto p(\mathbf{m}) \prod_{j \in \mathcal{J}} \text{channel}_j(\mathbf{t}_j \mid \mathbf{m})$$

Here $p(\mathbf{m})$ is a prior over messages, and the product ranges over the reference
transcribers only.

The standard evaluation is the special case with one reference and a deterministic channel.
The transcriber hears the message accurately and writes it in the message alphabet, yielding
$\mathbf{t}_\text{ref} = \mathbf{m}$. The posterior then puts all its mass on the reference.

## Notation

Table 1 lists the components of the model and the name each has in the code.

| Symbol | Meaning | Declaration |
| --- | --- | --- |
| $\Sigma$ | message alphabet | study |
| $\Gamma$ | transcription alphabet | study |
| $V$ | subword vocabulary, $V \subseteq \Gamma^*$ | study |
| $\mathbf{m}$ | intended message | latent |
| $\mathbf{t}_j$ | transcription by transcriber $j$ | data |
| $\mathbf{v}$ | recognizer's token string | summed over |
| $\text{detok}$ | tokens to transcription | machines |
| $\text{read}$ | transcription to message | machines |
| $\text{prefer}$, $\text{prefer}^*$ | token preference and the prior it induces | preference |
| $\text{perceive}_j$, $\text{write}_j$ | a transcriber's perception and writing | references |
| $\text{perceive}_\text{ASR}$ | recognizer's perception component | recognizer |
| $\text{channel}_j$ | message to transcription, audio integrated out | machines |
