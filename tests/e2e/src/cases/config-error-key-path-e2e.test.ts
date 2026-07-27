import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { describe, expect, test } from "vitest";
import { stringify as yamlStringify } from "yaml";

const execFileP = promisify(execFile);

const BIN_PATH =
  process.env.AIBP_BIN ?? join(process.cwd(), "..", "..", "target", "debug", "aibp");

// A startup config the gateway cannot deserialize stops the boot, and the
// error has to say where the bad value is: its full dotted path, and for the
// env form the variable that set it. A key the gateway does not know does
// not stop it: it is named in a warning, and in the error of a load that
// fails for another reason. Black-box: the contract is what an operator
// reads from the process.

/** Boot with `extra` merged into a minimal config; return exit code and output. */
async function boot(
  extra: Record<string, unknown>,
  extraEnv: Record<string, string> = {},
): Promise<{ code: number | null; logs: string }> {
  const dir = await mkdtemp(join(tmpdir(), "aibp-cfg-keypath-"));
  try {
    const cfgPath = join(dir, "config.yaml");
    await writeFile(
      cfgPath,
      yamlStringify({
        etcd: { endpoints: ["http://127.0.0.1:1"], prefix: "/aibp" },
