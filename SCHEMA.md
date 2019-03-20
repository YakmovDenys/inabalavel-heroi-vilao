# Schema Invariants

## Core invariants

1. `tge_campaigns.row_version` is the optimistic CAS fence for turn commits.
2. `tge_inflight_turns(campaign_id, actor_id)` is unique (one in-flight turn per actor per campaign).
