# Shared run identity and energy-window endpoints

Each controller manifest now has a UUID run identity, record schema version,
clock, timestamp unit and field inventory. Identical cell names in different
output roots receive different identities. A capture can reuse that identity
without inferring it from a filename or timestamp.

The device sampler now takes one final sample after its thread stops. This
read occurs after measurement and provides the right endpoint needed for
whole-workload energy integration. It does not change request timestamps.
Missing or invalid sensor coverage still produces an unavailable energy value.

The [full regression](harness-tests.txt) passed **379 tests in 51.54 seconds**.
The new checks verify distinct identities, explicit schema/clock metadata and
a final power sample that brackets measurement end without waiting for another
sampling interval. These are software checks, not a GPU performance result.

```bash
.venv/bin/python -m pytest harness/tests -q
```
