# Contributing a model

1. Fork, copy `entries/_template/` to `entries/<your-org>/<your-model>/`.
2. Fill in `entry.yaml` and implement the adapter. **Do not commit weights**:
   give a source URL and a SHA-256 in `entry.yaml`.
3. Open a PR touching only `entries/<your-org>/<your-model>/`. PRs touching anything
   else, binary or pickled files, symlinks, or files over 1 MiB cannot be taken in.

Maintainers review the code and the weights, build the sandbox image, and apply
your entry to the source repository. This PR is closed once a release includes it.
Your adapter runs with no network access, so it must not download anything at
runtime. Full guide: [`docs/submitting.md`](docs/submitting.md).

Submissions are governed by the RealCast-bench
[Submission Terms](SUBMISSION_TERMS.md). By submitting a model, you confirm that you have
read and agree to the version posted at the time of your submission.
