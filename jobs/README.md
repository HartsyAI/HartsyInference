# Job texts for the GPU test session (manager, 2026-12-04)

These are the manager's job texts. HEADS: the PR branches named inside were merged; use origin/main at or after the SHA named in each job (for duo-dit-quant: 0c0e1bb21 includes PR #1626; duo-asr and duo-intent-fit: use origin/main at or after 81d9f2010; duo-conversation: PRs #1625/#1628/#1632 are still open, use the head the manager names). Not for merging; this branch is a courier.

NOTE (manager 2026-12-04): all Duo PRs are merged; build origin/main at or after 47edc3dfc for the conversation and live jobs (this replaces any PR head named in those files).

NOTE (manager 2026-12-09): duo-closeout-gpu-jobs.md (G0 to G6; G4b, G5 and G6 below the cut line). G0 ran and G2 runs at adfb3a57d588671270b1a31270fbf02e71472b2b (#1666, the Duo history eviction-order fix), and their results stand under that SHA. G0b rebuilds at origin/main e05092b3baf812a6cfc2cc1833b90679c4371b77 (#1667, the video-decoder clamp fix, which contains adfb3a57d, e5be475 and so #1640, #1645 and #1647), and G3, G1, G4, G4b, G5 and G6 run that build. The job replaces the PR head pinned in origin/page-cache-jobs:jobs/page-cache-gpu-jobs.md. Results go to the branch box/duo-closeout-results.
