//! The AWS default credential chain reaches its credential endpoints
//! directly while the proxy environment is in force, and its STS calls
//! still go through the proxy.
//!
//! Driven here rather than through the gateway e2e suite because the fixed
//! endpoints (169.254.169.254, 169.254.170.2, …) cannot be bound by a test.
//! What a test can bind is the two configurable cases, driven through the
//! production credential path (`aws_auth::resolve`): a local credential
//! agent on loopback named by `AWS_CONTAINER_CREDENTIALS_FULL_URI`, and a
//! custom instance-metadata endpoint on this machine's own non-loopback
//! address named by `AWS_EC2_METADATA_SERVICE_ENDPOINT` (also reached
//! through a profile's `credential_source = Ec2InstanceMetadata`). The
//! chain's own STS calls — web identity, a profile role — and the gateway's
//! AssumeRole are shown to go through the proxy. Matching of the fixed
//! addresses is pinned by a unit test in `upstream_tls`.

use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use aibp_gateway::aws_auth::{self, AssumeRole, AwsAuth, AwsAuthMode, AwsAuthSpec};
use aws_credential_types::provider::ProvideCredentials as _;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

type Responder = fn(&str) -> (&'static str, Vec<(&'static str, &'static str)>, String);

/// Answers each request with `respond(request line)` and counts requests.
async fn serve(bind: IpAddr, respond: Responder) -> (SocketAddr, Arc<AtomicUsize>) {
    let listener = TcpListener::bind((bind, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            counter.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]);
                let line = head.lines().next().unwrap_or_default().to_string();
                let (status, headers, body) = respond(&line);
                let mut reply = format!(
                    "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n",
                    body.len()
                );
                for (k, v) in headers {
                    reply.push_str(&format!("{k}: {v}\r\n"));
                }
                reply.push_str("\r\n");
                reply.push_str(&body);
                let _ = sock.write_all(reply.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    (addr, hits)
}

const CREDS: &str = r#"{"Code":"Success","AccessKeyId":"AKIDDIRECTCREDS00001","SecretAccessKey":"secret","Token":"token","Expiration":"2099-01-01T00:00:00Z"}"#;

fn credential_agent(_: &str) -> (&'static str, Vec<(&'static str, &'static str)>, String) {
    (
        "200 OK",
        vec![("content-type", "application/json")],
        CREDS.into(),
    )
}

fn imds(line: &str) -> (&'static str, Vec<(&'static str, &'static str)>, String) {
    if line.starts_with("PUT /latest/api/token") {
        return (
            "200 OK",
            vec![("x-aws-ec2-metadata-token-ttl-seconds", "21600")],
            "imds-token".into(),
        );
