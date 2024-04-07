//! Render an [`ExportDocument`] as a resources-file YAML string.
//!
//! Emission uses `yaml-rust2`'s own `YamlEmitter` — the same crate whose
//! `YamlLoader` the file source parses with — so the output is guaranteed
//! to re-parse to an equivalent tree. In particular the emitter quotes
//! scalars that would otherwise change type (the mandatory
//! `_format_version: "1"` re-parses as the string `"1"`, not the integer
//! `1`), and quotes the `${VAR}` secret placeholders as needed.
//!
//! The top-level mapping is built directly so the header sits first and
//! collections follow in the file's fixed kind order; per-entry field
//! order is whatever `serde_json` produced (deterministic).

use serde_json::Value;
use yaml_rust2::yaml::Hash;
use yaml_rust2::{Yaml, YamlEmitter};

use super::document::ExportDocument;

/// The mandatory format-version header value, emitted as a quoted string.
const FORMAT_VERSION: &str = "1";

/// Serialize the document to a resources-file YAML string.
pub fn emit_yaml(document: &ExportDocument) -> Result<String, String> {
    let mut root = Hash::new();
    root.insert(
        Yaml::String("_format_version".into()),
        Yaml::String(FORMAT_VERSION.into()),
    );
    for (kind, entries) in &document.collections {
        let array = Yaml::Array(entries.iter().map(json_to_yaml).collect());
        root.insert(Yaml::String((*kind).into()), array);
    }

    let mut out = String::new();
    YamlEmitter::new(&mut out)
        .dump(&Yaml::Hash(root))
        .map_err(|e| format!("YAML emit failed: {e}"))?;
    // The emitter writes a leading `---` document marker but no trailing
    // newline; add one so the file is POSIX-clean.
    out.push('\n');
    Ok(out)
}

/// Convert a JSON value to the `yaml-rust2` tree, preserving object key
/// order. Numbers that exceed `i64` fall back to their textual form as a
/// YAML real, which re-parses to the same number.
fn json_to_yaml(value: &Value) -> Yaml {
    match value {
        Value::Null => Yaml::Null,
        Value::Bool(b) => Yaml::Boolean(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Yaml::Integer(i)
            } else {
                Yaml::Real(n.to_string())
            }
        }
        Value::String(s) => Yaml::String(s.clone()),
        Value::Array(items) => Yaml::Array(items.iter().map(json_to_yaml).collect()),
        Value::Object(map) => {
            let mut hash = Hash::new();
            for (key, child) in map {
                hash.insert(Yaml::String(key.clone()), json_to_yaml(child));
            }
            Yaml::Hash(hash)
        }
    }
}
