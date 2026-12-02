# Campaign 10 one-use admission: process and filesystem controls

An isolated GYLF test used real local processes, a synthetic immutable marker, a one-use dummy permit, a nonblocking file lock, and dummy worker liveness pipes. It did not access BAKI, GPU devices, real runner settings or real authorization. **All 16 test groups passed**.

- A normal simulated three-stage run spent the dummy permit before the first worker started, proved dummy cleanup at each stage and rejected replay.
- A competing controller was refused at every tested pause. The original controller was then killed at eight boundaries: before and after permit spend, and during and after each of the three stages.
- Before durable spend, the valid dummy permit could still start because no work had begun. After spend, a new controller could not retry. A changed simulated boot identity refused the old permit. Dummy worker liveness pipes closed after controller death.
- A corrupt spend record, partial or stale recovery receipt, replaced/missing/nonregular marker, and invalid permit were all refused. A newer synthetic marker stayed unchanged.

The filesystem tests use real process death and fsync, not a power-failure or real reboot test. Dummy workers do not prove hardware, actual authorization, cross-host cleanup, or the live evidence mount. No campaign marker moved. Next freeze and independently review an exact calibration-only integration with the existing supervisor, or keep the physical smoke gated if the full fail-closed behavior cannot be demonstrated. Frozen V3 and Cycle 408 dispositions are unchanged.
