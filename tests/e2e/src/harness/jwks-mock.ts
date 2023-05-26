import { createServer, type Server } from "node:http";
import {
  createHmac,
  createPrivateKey,
  createPublicKey,
  createSign,
  generateKeyPairSync,
  type KeyObject,
} from "node:crypto";

import { pickFreePort } from "./ports.js";

/**
 * Mock OIDC identity provider for JWT-auth e2e: serves a JWKS document
 * and an OIDC discovery document from a local HTTP server, and signs
 * RS256 tokens with the matching private keys.
 *
 * `rotate()` replaces the published key set with a freshly generated
 * key under a new `kid` — the mock-side half of the "key rotation
 * without a gateway restart" scenario. Old keys are dropped from the
 * JWKS (the strictest rotation), but their signer handles stay usable
 * so a test can still mint a token with a retired key.
 */
export interface MockIdp {
  /** Base URL, also the issuer unless a test overrides `iss`. */
  url: string;
  /** JWKS endpoint URL (`<url>/jwks`). */
  jwksUrl: string;
  /** `kid` of the currently published signing key. */
  currentKid: string;
  /** Number of JWKS fetches served, for cache-behavior assertions. */
  jwksFetches: number;
  /** Sign an RS256 JWT with the current key. */
  sign(claims: Record<string, unknown>, opts?: SignOpts): string;
  /** Publish a brand-new signing key under a new kid, dropping the old. */
  rotate(): void;
  close(): Promise<void>;
}

export interface SignOpts {
  /** Override the `kid` placed in the JOSE header (default: current key). */
  kid?: string;
  /** Sign with a specific retired key instead of the current one. */
  signWithKid?: string;
  /** Omit the `kid` header entirely. */
  omitKid?: boolean;
  /** Extra JOSE header fields (e.g. a different `alg` label). */
  header?: Record<string, unknown>;
}

interface KeyEntry {
  kid: string;
  privateKey: KeyObject;
