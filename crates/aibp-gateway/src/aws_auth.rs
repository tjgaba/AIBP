//! How a request to AWS Bedrock authenticates: a Bedrock API key sent as a
//! bearer token, or SigV4 with credentials that are either configured
//! explicitly, taken from the gateway's own AWS environment (the default
//! credential chain), and optionally exchanged for a role through
//! `sts:AssumeRole`.
//!
//! Temporary credentials refresh on their own: [`resolve`] hands every
//! caller with the same configuration one shared provider, which caches
//! what it fetched until shortly before it expires.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use aws_config::default_provider::credentials::DefaultCredentialsChain;
use aws_config::default_provider::{use_dual_stack, use_fips};
use aws_config::provider_config::ProviderConfig;
use aws_config::{BehaviorVersion, Region, SdkConfig};
use aws_credential_types::provider::{
    error::CredentialsError, future, ProvideCredentials, SharedCredentialsProvider,
};
use aws_credential_types::Credentials;

/// Credentials are refreshed this long before they expire, so a request
/// never signs with credentials that die while it is in flight.
const EXPIRY_MARGIN: Duration = Duration::from_secs(60);

/// Credentials that carry no expiry (long-lived keys from the environment or
/// a credentials file) are fetched again after this long, so a rotated
/// credentials file is picked up.
const UNEXPIRING_REFRESH: Duration = Duration::from_secs(300);

/// The longest one credential fetch (default chain, STS) may take. Requests
/// on the same configuration wait for a fetch in progress, so it is bounded
/// on its own rather than by any one request's deadline.
const FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// Distinct fetched-credential configurations kept at once. Rotating a
/// configuration's secret leaves the old entry behind; past this many the
/// cache starts over, which costs each configuration one fresh fetch.
const MAX_PROVIDERS: usize = 256;

const PROVIDER_NAME: &str = "aibp-aws-auth";

/// Where the base credentials come from.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum AwsAuthMode {
    /// Explicitly configured access keys.
    AccessKey {
        access_key_id: String,
        secret_access_key: String,
        session_token: Option<String>,
    },
    /// A Bedrock API key, sent as `Authorization: Bearer`.
    ApiKey(String),
    /// The gateway's own AWS environment: environment variables, web
    /// identity (IRSA), the ECS container endpoint, the instance profile.
    DefaultChain,
}

/// A role the base credentials are exchanged for.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct AssumeRole {
    pub role_arn: String,
    pub external_id: Option<String>,
    pub role_session_name: Option<String>,
}

/// One configured way of authenticating to AWS in one region.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct AwsAuthSpec {
    pub mode: AwsAuthMode,
    /// Never set together with [`AwsAuthMode::ApiKey`]; the parsers of
    /// each configuration surface reject that combination.
    pub assume_role: Option<AssumeRole>,
    pub region: String,
}

impl std::fmt::Debug for AwsAuthSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AwsAuthSpec")
            .field("mode", &self.mode_name())
            .field("role_arn", &self.assume_role.as_ref().map(|r| &r.role_arn))
            .field("region", &self.region)
            .finish()
    }
}

impl AwsAuthSpec {
    /// The `auth_type` this specification was configured with.
    pub fn mode_name(&self) -> &'static str {
        match self.mode {
            AwsAuthMode::AccessKey { .. } => "access_key",
            AwsAuthMode::ApiKey(_) => "api_key",
            AwsAuthMode::DefaultChain => "default_chain",
        }
    }
}

/// What a request carries to authenticate.
#[derive(Clone)]
pub enum AwsAuth {
    /// `Authorization: Bearer <token>`, no SigV4.
    Bearer(String),
    /// SigV4 with credentials from this provider.
    SigV4(SharedCredentialsProvider),
}

/// Whether a credential provider's error says the configured credentials
/// are missing or refused — the configuration's to fix — rather than that
/// a credential service failed and may answer the next attempt. Every
/// Bedrock consumer classifies a credential failure through this, so they
/// cannot drift.
pub fn credentials_refused(err: &CredentialsError) -> bool {
    matches!(
        err,
        CredentialsError::CredentialsNotLoaded(_) | CredentialsError::InvalidConfiguration(_)
    )
}

/// The authentication for `spec`. Credentials that are fetched rather than
/// configured come from one provider per distinct `spec`, shared by every
/// caller, so a refresh is paid once per configuration rather than once per
/// request.
pub fn resolve(spec: &AwsAuthSpec) -> AwsAuth {
    match (&spec.mode, &spec.assume_role) {
        (AwsAuthMode::ApiKey(key), _) => AwsAuth::Bearer(key.clone()),
        (
            AwsAuthMode::AccessKey {
                access_key_id,
                secret_access_key,
                session_token,
            },
            None,
        ) => AwsAuth::SigV4(SharedCredentialsProvider::new(Credentials::new(
            access_key_id,
            secret_access_key,
            session_token.clone(),
            None,
            PROVIDER_NAME,
        ))),
        _ => {
            static PROVIDERS: OnceLock<Mutex<HashMap<AwsAuthSpec, SharedCredentialsProvider>>> =
                OnceLock::new();
            let mut providers = PROVIDERS
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(provider) = providers.get(spec) {
                return AwsAuth::SigV4(provider.clone());
            }
