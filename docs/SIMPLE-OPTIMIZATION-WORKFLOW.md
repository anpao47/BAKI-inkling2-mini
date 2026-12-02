# Simple optimization workflow

BAKI: keep frozen V3 and ISTA daily configuration. Retire the queued Campaign 10 wrapper work from the default path; its results remain available. Do not run or reset any held test. Use an already qualified local path only if it is authorized and unaffected by the hold.

- Keep the known-good model, runtime and hardware limits. Change one thing per comparison. Run locally on the inference machine with an existing supported benchmark path. Don't add a runner, worker process, route, transfer bundle, or approval system just to try a setting.
- Compare baseline and candidate with the same inputs. Keep the first screen short. Repeat a promising result in reverse order before treating the gain as real; only then run a small matched quality check. Prefill and decode throughput are not proof of task quality.
- Record the setting, elapsed time or throughput, pass/fail where relevant, peak memory and temperatures, and cleanup. Keep only a gain that exceeds run-to-run noise without a quality or reliability loss. If a run fails or cleanup is uncertain, stop, keep the evidence, and resolve the actual cause. Do not keep adding checks to rescue a single experiment.
- Keep all existing device, safety, authorization, and recovery checks. No forced restart, active-work disruption, deployment or automatic retry. Kernel/runtime changes and any held hardware workflows remain separately reviewed. Preserve original artifacts.
