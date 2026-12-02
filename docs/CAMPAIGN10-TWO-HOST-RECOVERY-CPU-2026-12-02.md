# Campaign 10: two-host recovery CPU test

On GYLF, the exact hash-pinned production supervisor code managed an inert local child with synthetic telemetry and a remote-receipt stand-in. No GPU device, SSH, production profile or live gate participated.

The real supervisor retained its local lock while the child ran and independently recovered after an intentional controller kill. Once local cleanup was confirmed and the lock could be reacquired, the synthetic campaign still refused advancement with no remote receipt. It also refused eight stale, mismatched, incomplete or otherwise invalid remote receipt variants and refused a locally interrupted stage even when handed a valid synthetic remote receipt. The graceful control advanced its dummy stage once only after both receipts; a competing holder and a repeat advancement were rejected. An unrelated control process survived.

This establishes the local supervisor behavior and the mock coordinator's decision rules, not real remote proof. Before physical calibration, qualify the process and receipt identities across the actual supervisor boundaries under the existing review, including independent remote cleanup after controller exit. Frozen V3 remains unchanged.
