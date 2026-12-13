# Raw error rates for sesscv, fold 0

We compare the recognizer's transcription of each recording with the
reference in `sesscv-f0.jsonl`. Seven of the 3,479 recordings have an empty
reference, leaving 3,472 for computing word and character error rates.

## Preparing the data

Prepare the data and run the scoring experiment from the repository root.

```sh
python examples/asr/sesscv/prepare.py /path/to/sesscv-f0.jsonl
qvr experiment run examples/asr/sesscv/asr_sesscv.qvr.md:raw_rates
```

The preparation script writes the transcriptions to `data/recordings_nonempty.json`
and their edit counts to `data/edits_nonempty.json` in the same order. It checks
the reference lengths and recomputes the minimum edit distance for each recording
twice, once over whitespace-delimited words and once over Unicode code points,
including spaces. We retain the export's division of word edits into substitutions,
deletions, and insertions, since several minimum-cost alignments may give the same
distance.

## Scoring

We sum the edit counts across recordings and divide by the total number of units
in the references. Thus a recording with ten reference words contributes as much
weight to the word error rate as two recordings with five reference words each.

```qvr
record Edits {ref_words : Int, substitutions : Int, deletions : Int, insertions : Int, ref_chars : Int, char_edits : Int}
record Rates {recordings : Int, reference_words : Int, substitutions : Int, deletions : Int, insertions : Int, word_edits : Int, word_error_rate : Real, reference_characters : Int, character_edits : Int, character_error_rate : Real}

define pooled[n : Nat](rows : Edits[Fin n]) : Rates !{} =
    let words = sum(map(rows, r -> r.ref_words))
    let substitutions = sum(map(rows, r -> r.substitutions))
    let deletions = sum(map(rows, r -> r.deletions))
    let insertions = sum(map(rows, r -> r.insertions))
    let word_edits = substitutions + deletions + insertions
    let characters = sum(map(rows, r -> r.ref_chars))
    let character_edits = sum(map(rows, r -> r.char_edits))
    return {recordings = length(rows), reference_words = words, substitutions = substitutions, deletions = deletions, insertions = insertions, word_edits = word_edits, word_error_rate = 1.0 * word_edits / words, reference_characters = characters, character_edits = character_edits, character_error_rate = 1.0 * character_edits / characters}

export define fold_zero(rows : Edits[Fin 3472]) : Rates !{} =
    pooled(rows)

export define two_recordings() : Real[Fin 2] !{} =
    let one : Edits = {ref_words = 1, substitutions = 1, deletions = 0, insertions = 0, ref_chars = 1, char_edits = 1}
    let three : Edits = {ref_words = 3, substitutions = 0, deletions = 0, insertions = 0, ref_chars = 5, char_edits = 0}
    let rows : Edits[Fin 2] = [one, three]
    let rates <- pooled(rows)
    return [rates.word_error_rate, rates.character_error_rate]

experiment raw_rates
    program fold_zero
    data rows <- "data/edits_nonempty.json"
    infer sample
    seed 1
```

For instance, suppose the recognizer transcribes *a* as *b* and *a b c* as
*a b c*. The single substitution counts against four words and six characters.

```qvr example
expect two_recordings() == [1.0 / 4.0, 1.0 / 6.0] within 1e-12
```

We report the pooled rates for the fold.

```{experiment} raw_rates
:hash: 0386d71ddc1d55e9efe8c408e79985a6ad4f968cca7f8c43ad73de72eb68dbcf
:program: 87cd6cb52c1922d1f027a5a8003f93d3c4aee03429971f74e155c94f9538ae60
:data: rows@blake3:f584ec28dc35d1864095fccd816c93823cd8fc9e694bf99fe642d351dbb956ca
value = {"character_edits": 85821, "character_error_rate": 0.20827761612033463, "deletions": 3764, "insertions": 5288, "recordings": 3472, "reference_characters": 412051, "reference_words": 56951, "substitutions": 20139, "word_edits": 29191, "word_error_rate": 0.5125634317220067}
```

The word error rate is 51.26% (29,191 edits in 56,951 reference words), and the
character error rate is 20.83% (85,821 edits in 412,051 reference characters).
Of the word edits, 20,139 are substitutions, 3,764 are deletions, and 5,288 are
insertions.

To estimate the perception component of the recognizer, we also need its
tokenizer, the number of occurrences of each token in the training text, and the
number of training utterances from which the counts were obtained.
