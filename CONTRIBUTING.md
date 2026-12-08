# Contributing

Use Python 3.10 and run commands from the repository root. Contributions that change evaluation behavior should identify the affected metric, the comparison unit, and the expected impact on reproducibility. Place new runs in their own output directory and cite the configuration, input revision, and software versions that produced them.

For documentation or source changes, run the verification and CPU reproduction described in the guide before submitting a change. If the changed files are intended for a new release, regenerate its SHA-256 files from the exact distribution tree and record the relationship to the previous release. Archive new measurements under a new identifier. [Reproduction guide](docs/reproduction.md) · [Artifact provenance](docs/provenance.md)

## Reproducibility reports

Use the [reproducibility issue form](https://github.com/chenyl-cloud/edge-inference-5s/issues/new?template=reproduction.yml) and identify the version, environment, commands, and first discrepant result. Preserve the inputs and outputs of the published study when proposing a new analysis.
