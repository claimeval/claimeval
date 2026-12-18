# OSWorld v2.1 / OpenGCUA

This audit uses the public task indexes for eight OpenGCUA configurations.
The source contains all recorded attempts for 108 tasks per configuration,
including attempts with no evaluator score. The paper's main comparison uses
the 82-task offline subset, which is the scope of this audit.

## Sources

- [OpenGCUA paper, section 3.3 and Appendix A](https://arxiv.org/abs/2610.22200)
- [Task indexes and published table values](https://github.com/Tongyi-MAI/OpenGCUA/tree/55c33aea792b48b9c1330a514bfcc8f6d3ecc704/site/src/trajectory-data)
- [Source index selection code](https://github.com/Tongyi-MAI/OpenGCUA/blob/55c33aea792b48b9c1330a514bfcc8f6d3ecc704/site/prepare_trajectories.py)
- [Official offline task list](https://github.com/xlang-ai/OSWorld-V2/blob/325ab352e2ff7410854bf8e3324c391bc60e7526/evaluation_examples/test_v2_offline_no_internet.json)

The index snapshots include task instructions and every indexed run. The
source selects the latest evaluated attempt per task, never the best score.
The script checks that selection and uses one selected score per task and
configuration. It retains fractional evaluator scores and excludes unscored
attempts from score calculations. Unscored attempts remain in the inputs.

## Claims and interpretation

The script audits the leader and all 28 pairwise orderings implied by the
paper's OpenGCUA score table. It resamples the same task IDs across all
configurations 10,000 times with seed 6201 and uses a 0.90 bootstrap-support
threshold. These are descriptive, unadjusted claim checks. Support is not a
posterior probability. The data do not establish performance on unseen tasks
or account for variation across repeated agent runs.

Some reconstructed scores differ from the paper's table. Both values and
their differences are reported in `results/claim-audit.json`. The source
indexes do not contain paired GUI baseline results or per-task dollar costs,
so this audit cannot verify the paper's baseline improvements or cost claims.

## Reproduce

From the repository root after installing the package:

```sh
python benchmarks/osworld-v2.1/prepare.py --output /tmp/osworld-audit.json
python benchmarks/reproduce.py --check
```
