import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, test, vi } from "vitest";

const dirs: string[] = [];

afterEach(async () => {
  vi.unstubAllEnvs();
  vi.resetModules();
  await Promise.all(dirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
});

async function failingProcess(source: string) {
  const dir = await mkdtemp(join(tmpdir(), "aibp-harness-output-"));
  dirs.push(dir);
  const executable = join(dir, "process.cjs");
  await writeFile(executable, `#!/usr/bin/env node\n${source}`);
  await chmod(executable, 0o755);
  vi.stubEnv("AIBP_BIN", executable);
  vi.resetModules();
  return (await import("./app.js")).spawnApp;
}

test("startup assertions retain an error between long logs and a backtrace", async () => {
  const spawnApp = await failingProcess(`
