//! `aibp validate` against guardrail rows that load but cannot run.
//!
//! A guardrail row is checked twice on the way to serving traffic: the
//! loader parses it, and the chain builder turns it into a runtime
//! guardrail. Only the first of those used to be reachable before deploy.
//! A row that parses but does not build — an invalid regex, an unknown
//! detector, a `kind: custom` script with a syntax error — is dropped from
//! the chain with a warn line and nothing else: the gateway serves,
//! `/status/config` stays `synced` with an empty `rejected` list, and the
//! screening the row describes never happens. A content policy that
//! silently does not exist is the worst shape this can fail in, so the
//! pre-deploy check has to reach the second step too.
//!
//! These drive the real binary because the exit code and the report on
//! stderr are the contract an operator and a CI pipeline consume.

use std::process::Command;

use tempfile::NamedTempFile;

/// Write `body` to a temp file and run `aibp validate --resources` on it.
fn validate(body: &str) -> (bool, String, String) {
    use std::io::Write;
    let mut file = NamedTempFile::new().expect("temp file");
    file.write_all(body.as_bytes()).expect("write");
    file.flush().expect("flush");

    let out = Command::new(env!("CARGO_BIN_EXE_aibp"))
        .args(["validate", "--resources"])
        .arg(file.path())
        .output()
        .expect("run aibp validate");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// A `kind: custom` row whose script is not a well-formed ES module. The
/// loader has no opinion on script contents, so this file parses.
const BROKEN_SCRIPT: &str = r#"
_format_version: "1"

guardrails:
  - name: screen-with-my-service
    kind: custom
    hook_point: input
    script: |
      export async function checkInput(ctx) { {{
        return { action: "none" };
