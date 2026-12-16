# RealCast-bench

A benchmark of time-series forecasting models on private Carbon Arc panels. You
submit a model; we run it against the panels inside an isolated sandbox and publish
only the scores. The panels never leave Carbon Arc.

- **Protocol:** [`docs/protocol.md`](docs/protocol.md)
- **Submit a model:** [`docs/submitting.md`](docs/submitting.md)
- **Try an adapter locally:** [`sample/`](sample/)

This repository is a read-only snapshot published by Carbon Arc at each release.
Pull requests are welcome for new entries under `entries/`; they are reviewed and
applied by the maintainers, then credited to you in the release, and the PR here
is closed with a pointer to it.

## License and disclaimer

**Code.** The source code in this repository is licensed under the Apache License,
Version 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

**Results.** The leaderboard and per-task scores are licensed under CC BY 4.0. See
[`LICENSE-RESULTS`](LICENSE-RESULTS).

**Article.** The RealCast-bench research article is licensed under CC BY 4.0. See
[`LICENSE-RESULTS`](LICENSE-RESULTS).

**Data.** The panels used in RealCast-bench are proprietary, derived from the Carbon Arc
platform, and are not included in this repository. Nothing in this repository grants any
right to access or use them. Access to data on the Carbon Arc platform is governed by
separate agreements with Carbon Arc Corporation.

**Third-party models.** This repository does not distribute model weights. Each model is
publicly available and may be subject to public licenses or its developer's license and
terms, some of which restrict commercial use (for example, TimesFM-3.0). You are
responsible for complying with the license of any model you use.

**No warranty; not advice.** This repository, its results, and the leaderboard are
provided "as is," without warranties of any kind. Results reflect the specific panels,
test period and methodologies described in the RealCast-bench paper and are not a
guarantee of future performance. Results may change as methodology is updated, models are
added or removed, or errors are found. Rankings are snapshots. Nothing in this repository
is investment, financial or legal advice, or a recommendation to buy or sell any security.

**Trademarks.** CARBONARC is a registered trademark, and Carbon Arc is a trademark, of
Carbon Arc Corporation. Model names and other marks are the property of their respective
owners, and their use here does not imply endorsement.

**Submission Terms.** Submissions are governed by the RealCast-bench Submission Terms,
available at [`SUBMISSION_TERMS.md`](SUBMISSION_TERMS.md). By submitting a model, you
confirm that you have read and agree to the version of the Submission Terms posted at the
time of your submission.
