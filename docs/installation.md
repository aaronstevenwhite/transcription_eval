# Installation

The workspace uses Python 3.14, a pinned Quivers 0.88.0 revision, and
ArcWeight 0.4.0. Quivers reads the literate QVR and runs the experiments.
ArcWeight evaluates the weighted relations used to score and sample
transcriptions. The two packages exchange arrays using schema 2.

Run these commands from the workspace root.

```sh
uv venv --python 3.14
. .venv/bin/activate
QVR_REVISION=$(cat .github/quivers-runtime)
uv pip install "quivers[arcweight,data,diagnostics,layers] @ git+https://github.com/quivers-dev/quivers.git@$QVR_REVISION" 'arcweight==0.4.0'
python .github/qvr-ci.py source
```

The source check builds both workspace members in a temporary copy
with local dependencies and runs the literate tests. Once the registry
versions exist, `qvr lock --workspace` resolves both members and
`qvr build --workspace` builds them against their locks.

See the [ASR examples](../examples/asr/README.md) for a worked fit and
the raw rates on sesscv.
