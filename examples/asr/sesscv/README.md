# Raw error rates for sesscv, fold 0

We compare the recognizer's transcriptions with the 3,472 nonempty
references among the 3,479 recordings. The word error rate is 51.26%
(29,191 edits in 56,951 reference words), and the character error rate
is 20.83% (85,821 edits in 412,051 reference characters).

## Recompute the rates

Install the [workspace runtime](../../../docs/installation.md), then
run these commands from the repository root with the local
`sesscv-f0.jsonl` file.

```sh
python examples/asr/sesscv/prepare.py /path/to/sesscv-f0.jsonl
qvr experiment run examples/asr/sesscv/asr_sesscv.qvr.md:raw_rates
```

The [preparation script](prepare.py) checks the edit counts. The
[analysis](asr_sesscv.qvr.md) gives the scoring method and saved totals.
To fit the perception component, we need the recognizer's tokenizer,
the training-text count of each token, and the number of utterances
from which those counts were obtained.
