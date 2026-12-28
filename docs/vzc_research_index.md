# Offline traffic-light research: December 2026

These experiments study detection, color recognition, and signal relevance on recorded images and cached research data. They do not establish lane-specific driving readiness. No candidate was promoted.

| Experiment | Summary |
|---|---|
| [Annotation reassessment](annotation_reassessment.md) | Insufficient independent turn locations; log-balanced association did not remove historical wrong-green cases. |
| [Oracle relevance study](VZC-relevance-report.md) | 78.9% to 92.1% correct state answers when given annotated boxes and colors; historical-domain recall regressed. |
| [Initial actual-image evaluation](image-benchmark.md) | Detection recall improved, while correct query answers decreased. |
| [Targeted detector/color GPU pilot](vzc_training_report.md) | Relevant detection recall 56.1% to 77.6%; combined detection/color recall 29.5% to 65.9%; red/yellow-to-green errors increased from 0 to 15. |

Read the denominators and limitations before comparing results: the oracle and actual-image studies are different tasks, and the two image evaluations use different 100-image test subsets. The VZC corpus does not supply verified ego-lane turn direction. Geographic independence is unverified.

## Reproduce

Use authorized VZC-TLD inputs under their research license, with the exact dataset revision mentioned in the reports. The benchmark scripts and aggregate metrics live in `benchmarks/`. The GPU pilot runner is `training/vzc_offline_pilot.py`. Start with the previously released trusted model weights. Obtain the images and manifests separately following the dataset terms. The first 100 hash-ranked official-test files were reserved for the earlier image study, and the next 100 were reserved for the GPU pilot. No raw images, raw dataset annotations, per-image review queue, credentials, or derived weights are published here.

The original application, configurations and branch are untouched. For any new evaluation, freeze a fresh development and test protocol and keep all work offline.
