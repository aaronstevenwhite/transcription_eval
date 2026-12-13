<!-- draft. open items:
     1. joint estimation of several channels and unknown reference conventions remain open.
 -->

# Reference channels and the message posterior

The posterior over the intended message depends on the available reference transcriptions and
on what is known about the transcribers. After defining how to compute it, we consider a
trusted reference, calibrated noisy references, reference channels that must be estimated,
and transcribers with unknown writing conventions.

## The reference-only posterior

For recording $i$, let $\mathcal{J}_i \subseteq \mathcal{J}$ be the transcribers who provided a
reference and let $\mathbf{t}_{ij}$ be the transcription by $j \in \mathcal{J}_i$. We obtain
the posterior by weighting the message prior by the likelihood of the available references
and normalizing over messages.

$$q_i(\mathbf{m}) = \frac{p(\mathbf{m}) \prod_{j \in \mathcal{J}_i} \text{channel}_j(\mathbf{t}_{ij} \mid \mathbf{m})}{\sum_{\mathbf{m}' \in \Sigma^{**}} p(\mathbf{m}') \prod_{j \in \mathcal{J}_i} \text{channel}_j(\mathbf{t}_{ij} \mid \mathbf{m}')}$$

where $p(\mathbf{m})$ is a prior over messages.

Each recording contributes the references available for that recording, so transcribers
may cover different subsets of the data. We call $q_i$ the reference-only posterior because
the likelihood factors correspond only to the reference transcriptions.

## Inference

We represent a recording's references as a graphical model over strings [@dreyer2009graphical]
with one latent variable for the message and one observed variable per reference. In sum-product
inference, each message is a weighted finite-state acceptor and the updates use composition,
projection, and intersection.

To compute $q_i$, we restrict each reference channel to the observed transcription and
project onto the message tape. We intersect the resulting acceptors with one another and
with the prior.

$$q_i \propto p \cap \bigcap_{j \in \mathcal{J}_i} \pi_{\mathbf{m}}\!\left(\text{channel}_j \circ \mathbf{t}_{ij}\right)$$

where $\circ$ is composition, $\mathbf{t}_{ij}$ stands for the acceptor of that single
string, and $\pi_{\mathbf{m}}$ is projection onto the message tape.

Conditional independence of the transcriptions given the message makes this graphical model
a tree, so inference is exact when the acceptors can be computed without approximation.
A study specifies the resource limits under which the acceptors are computed, since pruning
may be needed to control their size.

## A trusted reference

The standard evaluation assumes that one reference per recording gives the intended message
without error. Its posterior is degenerate, with $q_i(\mathbf{m}) = 1$ for
$\mathbf{m} = \text{read}(\mathbf{t}_i)$ and $q_i(\mathbf{m}) = 0$ otherwise. The reference alone
determines this posterior.

## Known noisy channels

With known reference channels and a known message prior, for instance from an earlier study
of the same transcribers, we compute the posterior directly from its definition. If the
references disagree, the posterior represents the uncertainty that remains about the message
after conditioning on all of them.

For one reference per recording, we represent the posterior using a two-tape relation.
The reference channel composes perception with the inverse reading to produce a spelling
of what the transcriber perceived. As with the recognizer's [preference](preference.qvr.md),
we construct a smoothed unigram distribution, here over $\Sigma_\#$ with counts from the
study's table of message units. Estimating this prior from the study's messages
(see [the example study](example_study.qvr.md)) keeps the reference model independent of the
recognizer's token preference. We join the prior and the reference channel on the message
tape. The resulting machine has a message tape and a reference tape, and its weight with
the reference observed is proportional to $q_i$.

```qvr
import std.strings as S
import transcription_eval.study_contract
import StudyData as Study
import transcription_eval.preference as Pref
import transcription_eval.machines as M

relation unit_counted [algebra=markov]
    output Study.Sigma
    state q
    initial q [weight=1.0]
    final q [weight=per_count]

relation unit_listed [algebra=markov]
    output Study.Sigma
    state q
    initial q [weight=1.0]
    final q [weight=per_token]

relation unit_halt [algebra=markov]
    output Study.Sigma
    state q
    initial q [weight=1.0]
    final q [weight=end]

export relation message_unit = union(concatenate(unit_counted, Study.units), concatenate(unit_listed, Study.unit_list))
export relation message_prior = concatenate(closure(message_unit), unit_halt)
export relation reference = compose(M.perceive, invert(M.read))
export relation posterior = join(message_prior, reference, 0, 0, keep_shared=true)

export define prior_weights() : Pref.Preference !{} =
    let lim <- Study.limits()
    let total <- Study.units.weight(Study.units.any0, {}, lim)
    let size <- Study.unit_list.weight(Study.unit_list.any0, {}, lim)
    let messages <- Study.messages_counted()
    let alpha <- Study.smoothing()
    Pref.preference_weights(total, size, messages, alpha)

export define message_probability(m : String) : Real !{} =
    let q <- prior_weights()
    let lim <- Study.limits()
    message_prior.weight(message_prior.tape0(m), q, lim)

export define most_probable_message(t : String, w : posterior.Weights, lim : S.Limits) : String !{} =
    let path <- posterior.best(posterior.any0, posterior.tape1(t), w, lim)
    posterior.text0(path.tape0)

export define example_message(t : String) : String !{} =
    let p <- M.example_perception()
    let q <- prior_weights()
    let lim <- Study.limits()
    let w = {copy = p.copy, delete = p.delete, insert = p.insert, substitute = p.substitute, stop = p.stop, per_count = q.per_count, per_token = q.per_token, end = q.end}
    most_probable_message(t, w, lim)
```

The table has 43 units whose counts sum to 92 over 48 messages. With a smoothing constant of
one, each unit's probability has denominator $92 + 48 + (43 + 1) = 184$, where the last term
includes the end of the message among the smoothed outcomes. We compute the
[prior probability of *ba*](../../../examples/asr/synthetic/asr_example/checks.qvr.md#message-prior)
by summing over two segmentations, the unit *ba* (count 9) or the sequence *b* (count 0) and
*a* (count 2). Each segmentation includes the end-of-message event (weight $48 + 1$).

The weights of {qvr:ref}`posterior` come from the message prior and the reference
transcriber's perception component, which we fix at the values used in
[the simulations](../../asr_simulations/asr_simulations/index.qvr.md). We compute the most
probable message given the reference *bá#ci*, whose first word is high-toned.

```qvr
experiment reference_example
    link StudyData = transcription_eval.example_study
    program example_message
    fix t = "bá#ci"
    infer sample
    seed 1
```

```{experiment} reference_example
:hash: 9adc28a239d4efcec7f86550860b6da14c797d8e6fd4f828f70e724fca2315f2
:program: 77b8dc32e847fdd2721275c71cfb39fe70c83b7b0e0ea07ac7bd0843f8a840ae
value = "b\u00e1#ki"
```

The most probable message keeps the reference's high tone. Under the message prior, *bá*
has three fifths of the probability of *ba* (smoothed counts of 6 and 10), and the
transcriber's likelihood of hearing and writing the tone correctly outweighs this prior
advantage for *ba*. Under the recognizer's token preference, *bá* is only about one sixteenth
as probable as *ba*. A prior this skewed toward low-toned tokens may favor *ba* for the
same reference, so the recognizer's vocabulary could determine which message the reference
supports.

### Two noisy references

For two calibrated transcribers, we use two instances of the reference channel and join both to
the message prior on the message tape. The instances have the same perception and writing
topologies. The fields prefixed with `first_` and `second_` hold independently calibrated
weights, and the prior contributes its weight once. The three retained tapes hold the message
and the two reference transcriptions, in that order.

```qvr
export relation paired_references = join(instantiate(reference, "first"), instantiate(reference, "second"), 0, 0, keep_shared=true)
export relation paired_posterior = join(message_prior, paired_references, 0, 0, keep_shared=true)

export define paired_weights(first : reference.Weights, second : reference.Weights, prior : Pref.Preference) : paired_posterior.Weights !{} =
    return {first_copy = first.copy, first_delete = first.delete, first_insert = first.insert, first_substitute = first.substitute, first_stop = first.stop, second_copy = second.copy, second_delete = second.delete, second_insert = second.insert, second_substitute = second.substitute, second_stop = second.stop, per_count = prior.per_count, per_token = prior.per_token, end = prior.end}

export define paired_candidate(first : String, second : String, w : paired_posterior.Weights, lim : S.Limits) : String !{random} =
    let path <- paired_posterior.sample(paired_posterior.any0, paired_posterior.tape1(first), paired_posterior.tape2(second), w, lim)
    paired_posterior.text0(path.tape0)
```

Fixing both reference tapes and leaving the message tape free gives the unnormalized posterior
over messages. The sampler draws in proportion to this weight. The
[paired candidate experiment](../../asr_simulations/asr_simulations/configuration.qvr.md#two-calibrated-transcribers) uses distinct
weights for the two transcribers and produces draws for the recognizer fit.

## Estimated channels

We estimate unknown reference channels from the references alone. Each channel composes a
perception transducer and a writing transducer with parameters $\phi$.

$$\text{channel}_{j,\phi}(\mathbf{t} \mid \mathbf{m}) = \sum_{\mathbf{r} \in \Sigma^{**}} \text{perceive}_{j,\phi}(\mathbf{r} \mid \mathbf{m})\, \text{write}_{j,\phi}(\mathbf{t} \mid \mathbf{r})$$

The reference model includes the message prior $p_\phi(\mathbf{m})$, which we either fix in
advance or estimate along with the channels. The reference likelihood marginalizes over
each recording's intended message.

$$\mathcal{L}_\text{ref}(\phi) = \sum_i \log \sum_{\mathbf{m} \in \Sigma^{**}} p_\phi(\mathbf{m}) \prod_{j \in \mathcal{J}_i} \text{channel}_{j,\phi}(\mathbf{t}_{ij} \mid \mathbf{m})$$

We place a prior on $\phi$ and approximate its posterior under this likelihood. Components
that are known stay fixed, and parameters that are shared (e.g. a single substitution
probability for all tone-bearing units) pool evidence across their occurrences. Maximizing
$\mathcal{L}_\text{ref}$ by expectation maximization, with expected counts over messages and
transducer paths computed in the expectation semiring [@eisner2002parameter], is the special
case with a flat prior and a point estimate.

After fitting the reference model, we hold it fixed and use the resulting posteriors $q_i$
to fit the recognizer. The fit of the reference model thus depends on the references alone.

We can estimate reference reliability on separate calibration recordings or by cross-fitting,
which estimates reliability away from the recordings we score. When evaluating one of the
human transcribers, we construct the posterior for each recording from the other
transcribers' references.

With one reference and an unknown channel, the fit generally leaves the distribution of
messages and the transcriber's errors confounded. With two unrestricted channels, the
allocation of their disagreement likewise remains undetermined in general. The diagnostics
chapter discusses what the references identify.

## Unknown writing conventions

We can estimate unknown writing conventions within the reference model if we restrict the
writing transducers. One restriction limits possible spelling correspondences to those
supported by linguistic analysis or adjudicated examples for a candidate inventory of
messages. Another shares writing parameters across occurrences.

A transcriber may consistently mishear a contrast, and a writing convention may vary with
context. Without restrictions or anchors (e.g. recordings whose messages have been adjudicated),
the model may explain a disagreement through perception, through writing, or by collapsing
a distinction in the message inventory.
