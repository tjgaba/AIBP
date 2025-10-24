# aibp canonical JSON Schemas

This directory holds canonical JSON Schema files for `aibp-core` resource
types. The files are **auto-generated** from the Rust type definitions in
`crates/aibp-core/src/models/` — do not edit them by hand.

## Layout

```text
schemas/
├── resources/            # strict — the write contract
│   ├── api_key.schema.json
│   ├── cache_policy.schema.json
│   ├── guardrail.schema.json
│   ├── model.schema.json
│   ├── provider_key.schema.json
│   └── …                 # one per resource, plus the nested struct types
└── resources-lenient/    # lenient — the etcd read contract, same file names
```

Both directories hold the same file names. The listing above is a sample;
the set is whatever `dump-schema` emits, which is every entry of
`schema::RESOURCES` plus `ensemble`, `rate_limit`, `routing`, `semantic`
and `embedding`.

Each file is a self-contained JSON Schema draft-07 document. Nested
types (e.g. `Adapter`, `RoutingTarget`, `TelemetryTags`) live in the
`definitions/` section of the parent resource — no cross-file `$ref` is
emitted.

File names use the snake_case singular form of the Rust type
(`api_key.schema.json`, `provider_key.schema.json`). The corresponding
etcd key prefix uses the plural `Resource::kind()` value
(`api_keys`, `provider_keys`); the two naming conventions are
deliberately distinct because the schema file is a per-type artifact
while the etcd prefix groups a collection of instances.

## Strictness: these files describe the write contract

The published schemas carry the **write contract** for self-managed
declarative writes: `aibp validate --resources` checks a file offline,
and the `resources_file` source enforces the same shape at boot and
SIGHUP. A payload that fails them — including unknown fields, where a
resource closes them — is rejected on those paths. They are generated
from the same producers the in-repo strict validators compile, so the
published files and the gateway's own validators cannot drift.

Four top-level resources intentionally **omit**
`additionalProperties: false` even on the write contract (the list is
`closes_on_write` in `crates/aibp-core/src/models/schema.rs`):

- `guardrail.schema.json` — the discriminated-union `kind` field uses
  serde's `flatten + tag` pattern, which is incompatible with a strict
  outer deny; strict typo-rejection happens earlier via
  `aibp-core::models::schema::validate_guardrail`.
- `cache_policy.schema.json` — historically open on write as well.
- `guardrail_attachment.schema.json` — likewise.
- `observability_exporter.schema.json` — the top level is open, but the
  per-`kind` branches stay closed on the write path, so a misspelled
  field is rejected rather than dropped. On the read path they open like
  every other closure (see `resources-lenient/` below); the tolerance is
  not silent there because serde cannot report ignored fields inside a
  tagged union, so the loader takes this resource's unknown-field report
  from the strict schema instead (`unknown_field_paths`).

