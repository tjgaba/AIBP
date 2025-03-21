//! `RateLimitPolicy` entity — standalone rate-limit rules stored in etcd
//! under `rate_limit_policies/<uuid>`.
//!
//! A policy is exactly one of two forms, fixed at creation
//! (AIBP-Cloud#892):
//!
//! **Classic form** — targets a single subject via `(scope, scope_ref)`:
//! - `api_key`     — matches by API key entry ID
//! - `model`       — matches by model entry ID
//! - `team`        — matches by team ID on the API key (one shared bucket)
//! - `member`      — matches by user ID on the API key
//! - `team_member` — matches by team ID, but buckets per member: every
//!   key in the team inherits this default with its own independent
//!   counter keyed on the API key's user ID
//!
//! The proxy converts `window`+`max_requests`/`max_tokens` into a
//! `RateLimit` and reserves under `policy:<scope>:<scope_ref>:<policy_id>`
//! — with the member's `user_id` appended for the `team_member` scope.
//!
//! **Conditional form** — matches by a [`ConditionNode`] tree
//! (`conditions`, lua-resty-expr semantics), buckets by `group_by`, and
//! caps with the full 7-field [`RateLimit`] (`limits`). The classic
//! scopes are exact special cases of this form (`team_member` ≡
//! `conditions=[team in {T}]` + `group_by=[member]`), but stored rows
//! are never rewritten between forms. Buckets reserve under
//! `policy:v2:<policy_id>` plus one `:<dim>=<value>` segment per
//! `group_by` dimension in canonical order.
//!
//! The two forms are mutually exclusive on the wire: the schema's
//! injected `oneOf` ([`rate_limit_policy_form_one_of`]) rejects rows
//! mixing them, and [`RateLimitPolicy::validate_semantics`] enforces
//! the caps the schema cannot express (tree depth/leaf counts,
//! operator×dimension admission, regex compilability).

use chrono::{DateTime, Datelike, NaiveDate, Timelike, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::policy_conditions::{
    validate_condition_nodes, ConditionNode, GroupByDimension, PolicyAction,
};
use super::rate_limit::RateLimit;
use crate::resource::Resource;

/// Subject a [`RateLimitPolicy`] targets, paired with `scope_ref`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PolicyScope {
    ApiKey,
    Model,
    Team,
    Member,
    TeamMember,
}

impl PolicyScope {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ApiKey => "api_key",
            Self::Model => "model",
            Self::Team => "team",
            Self::Member => "member",
            Self::TeamMember => "team_member",
        }
    }
}

impl std::fmt::Display for PolicyScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Fixed-window length a [`RateLimitPolicy`] applies its limits over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PolicyWindow {
    Second,
    Minute,
    Hour,
    Day,
}

impl PolicyWindow {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Second => "second",
            Self::Minute => "minute",
            Self::Hour => "hour",
            Self::Day => "day",
        }
    }
}

impl std::fmt::Display for PolicyWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Day-of-week selector for a [`PolicySchedule`], in the schedule's
/// timezone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ScheduleWeekday {
    Mon,
    Tue,
    Wed,
    Thu,
    Fri,
    Sat,
    Sun,
}

impl ScheduleWeekday {
    fn as_chrono(self) -> chrono::Weekday {
        match self {
            Self::Mon => chrono::Weekday::Mon,
            Self::Tue => chrono::Weekday::Tue,
            Self::Wed => chrono::Weekday::Wed,
            Self::Thu => chrono::Weekday::Thu,
            Self::Fri => chrono::Weekday::Fri,
            Self::Sat => chrono::Weekday::Sat,
            Self::Sun => chrono::Weekday::Sun,
        }
    }
}

/// One recurring wall-clock window during which the owning policy is
/// suspended (not enforced). Days are selected by `days_of_week` OR by
/// an explicit `dates` list (exactly one selector; the JSON Schema's
/// injected `oneOf` enforces this — see
/// [`crate::models::schema::rate_limit_policy_root_schema`]), evaluated
/// in `timezone`. Time bounds compare as wall-clock minutes:
/// `start_time < end_time` is a same-day window; `start_time >
/// end_time` crosses midnight and belongs to its **start** day
/// (`days_of_week: [fri], 22:00 → 09:00` covers Friday 22:00 through
/// Saturday 09:00); equal times are an empty window that never
/// matches.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PolicySchedule {
    /// IANA timezone the window's wall-clock fields are interpreted in
    /// (e.g. `Asia/Shanghai`).
    #[schemars(length(min = 1))]
    pub timezone: String,
    /// Recurring weekly selector: the window opens on each listed day.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(min = 1))]
    pub days_of_week: Vec<ScheduleWeekday>,
    /// Explicit calendar dates (`YYYY-MM-DD`, in `timezone`) the window
    /// opens on — for holidays and other irregular days.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(min = 1), inner(regex(pattern = r"^\d{4}-\d{2}-\d{2}$")))]
    pub dates: Vec<String>,
    /// Window start, `HH:MM` wall clock (inclusive).
    #[schemars(regex(pattern = r"^([01]\d|2[0-3]):[0-5]\d$"))]
    pub start_time: String,
    /// Window end, `HH:MM` wall clock (exclusive); `24:00` = end of
    /// day. An end before the start crosses into the following day; an
    /// end equal to the start is an empty window that never matches.
    #[schemars(regex(pattern = r"^([01]\d|2[0-3]):[0-5]\d$|^24:00$"))]
    pub end_time: String,
}

/// Parse `HH:MM` to minutes since midnight. `24:00` (end-of-day, only
/// meaningful as an exclusive end bound) is admitted when `allow_2400`.
fn parse_hhmm(s: &str, allow_2400: bool) -> Option<u32> {
    if allow_2400 && s == "24:00" {
        return Some(24 * 60);
    }
    let (h, m) = s.split_once(':')?;
    if h.len() != 2 || m.len() != 2 {
        return None;
    }
    let h: u32 = h.parse().ok()?;
    let m: u32 = m.parse().ok()?;
    if h > 23 || m > 59 {
        return None;
    }
    Some(h * 60 + m)
}

impl PolicySchedule {
    /// Whether the instant `now` falls inside this window. Evaluation
    /// converts UTC → the schedule's local wall clock, which is total
    /// (no DST ambiguity — that only exists in the local→UTC
    /// direction). Any unparseable field makes the window non-matching,
    /// so a malformed schedule fails toward *enforcing* the policy.
    fn matches(&self, now: DateTime<Utc>) -> bool {
        let Ok(tz) = self.timezone.parse::<chrono_tz::Tz>() else {
            return false;
        };
        let Some(start) = parse_hhmm(&self.start_time, false) else {
            return false;
        };
        let Some(end) = parse_hhmm(&self.end_time, true) else {
            return false;
        };
        let local = now.with_timezone(&tz);
        let minute = local.time().hour() * 60 + local.time().minute();
        let today = local.date_naive();
        if start < end {
            // Same-day window [start, end).
            self.selects_day(today) && minute >= start && minute < end
        } else if start > end {
            // Cross-midnight window owned by the start day:
            // [start, 24:00) on a selected day D, plus [00:00, end) on D+1.
            (self.selects_day(today) && minute >= start)
                || (today
                    .pred_opt()
                    .is_some_and(|yesterday| self.selects_day(yesterday))
                    && minute < end)
        } else {
            // start == end: an empty window (cp-api rejects the shape;
            // the DP's own write surface admits it and it matches
            // nothing).
