# Before making the repository public

## Materials present in the inspected archive

- [x] Six original dataset preparation and audit scripts.
- [x] Filtered 701-candidate pre-screen record and 326-image exclusion manifest.
- [x] Final candidate/error files and original exact-overlap report.
- [x] Original requirements and exported environment lock.
- [x] Twelve screened and twelve preliminary experimental records, separated by purpose.
- [x] Five manuscript figures, supporting LaTeX tables and checkpoint verification reports.

## Remaining checks

- [ ] Recover the remaining train–test selection manifest and completed decisions for all reviewed pairs if available. The included 12-pair train–validation selection manifest has blank decisions. Do not fabricate missing decisions.
- [ ] Confirm the lock file encoding and check installation instructions for the CUDA-specific PyTorch build.
- [x] Figure 3–5 generators tested in a temporary recovered copy; publication figures and saved results preserved.
- [ ] Confirm the final manuscript and repository figures/tables agree; generated tables are supporting material, not a verbatim manuscript export.
- [ ] Review dataset script path portability, distinguish original and screened audit inputs, and document any unavailable source-to-processed manifests.
- [ ] Decide how exact screened partitions and trusted checkpoints can be accessed, subject to data rights and privacy.
- [ ] Review historical absolute paths and private metadata before release; preserve an unmodified private evidence copy.
- [ ] Confirm coauthor approval, software licensing and third-party dependency obligations. Dataset CC BY 4.0 is separate from the code licence.
- [ ] Confirm copyright-holder approval of the supplied AGPL-3.0 `LICENSE` and verify public access before claiming the repository is public in the manuscript.
- [ ] Add an archived DOI only if a release is actually archived.

The historical package verification report documents the earlier packaging stage; it is not a fresh verification of subsequent local changes. No independent GPU training, original-weight evaluation or new image audit has been performed as part of this documentation update.
