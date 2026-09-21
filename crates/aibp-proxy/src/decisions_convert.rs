//! Conversion between the two decision wire formats `/v1/systemone` and
//! `/v1/decisions` speak, for a request whose upstream speaks the other one.
//!
//! - **System One** (TypeSafe's format, also served by Microsoft Foundry and
//!   OpenRouter): `{model, state, questions: {<name>: noul | choice | score}}`
//!   answered by `{model, answers: {<name>: …}, usage}`.
//! - **Decisions** (OpenAI's format): `{model, input, questions: [predicate |
//!   choice | score]}` answered by `{model, answers: [...in question order],
//!   usage}`.
//!
//! Both directions go through one intermediate shape ([`Request`] and
//! [`Answer`]), so each format has exactly one reader and one writer. The
//! mapping follows the mainstream gateway convention for these two formats:
//!
//! - message input becomes a `state` string joined with blank lines, and an
//!   image part cannot reach a System One upstream;
//! - System One keys are the question names when every question has a
//!   distinct one, else `"0".."n-1"` for all of them, mapped back by position;
//! - a noul question's `true` / `false` criteria fold into the predicate's
//!   instructions, and a predicate becomes a noul with instructions only;
//! - boolean choice values travel as the keys `"true"` / `"false"` and are
//!   restored on the way back;
//! - score levels travel as `"label: description"` criteria, and answers come
//!   back labelled from the request, with a level the upstream gave no
//!   probability reported as 0;
//! - an answer that is missing, or whose `type` is not its question's, is a
//!   refusal on the Decisions side and an absent key on the System One side;
//!   a response without its `answers` collection, or with an answer that
//!   lacks a field its own type requires, fails as a whole instead, since the
//!   upstream did not answer in its format;
//! - anything one format has no place for is dropped.
//!
//! Object member order is load-bearing here (question order IS answer order on
//! the Decisions side, and choice order is the option order a model is shown),
//! and `serde_json::Map` sorts its keys, so the request side reads into
//! [`Json`], which keeps document order.

use std::collections::HashMap;

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, SerializeMap, SerializeSeq, Serializer};
use serde_json::Value;

/// A JSON value whose objects keep their members in document order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Json {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            // The last occurrence wins, as it does for `serde_json::Value`.
            Json::Object(members) => members.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// A member that is present and not `null`.
    fn field(&self, key: &str) -> Option<&Json> {
        self.get(key).filter(|v| !matches!(v, Json::Null))
    }

    /// The top-level `model` string of a request.
    pub(crate) fn model(&self) -> Option<&str> {
        self.get("model").and_then(Json::as_str)
    }

    /// This document with its top-level `model` replaced.
    pub(crate) fn with_model(&self, model: &str) -> Json {
        match self {
            Json::Object(members) => Json::Object(
                members
                    .iter()
                    .filter(|(k, _)| k != "model")
                    .cloned()
                    .chain([("model".to_owned(), Json::str(model))])
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    /// The value as model-facing text: a string as-is, anything else as
    /// compact JSON.
    fn text(&self) -> String {
        match self {
            Json::String(s) => s.clone(),
            other => serde_json::to_string(other).unwrap_or_default(),
        }
    }

    fn number(n: f64) -> Json {
        serde_json::Number::from_f64(n).map_or(Json::Null, Json::Number)
    }

    fn str(s: impl Into<String>) -> Json {
        Json::String(s.into())
    }
}

impl From<&Value> for Json {
    fn from(v: &Value) -> Self {
        match v {
            Value::Null => Json::Null,
            Value::Bool(b) => Json::Bool(*b),
            Value::Number(n) => Json::Number(n.clone()),
            Value::String(s) => Json::String(s.clone()),
            Value::Array(a) => Json::Array(a.iter().map(Json::from).collect()),
            Value::Object(o) => {
                Json::Object(o.iter().map(|(k, v)| (k.clone(), v.into())).collect())
            }
        }
    }
}

impl Serialize for Json {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Json::Null => s.serialize_unit(),
            Json::Bool(b) => s.serialize_bool(*b),
            Json::Number(n) => n.serialize(s),
            Json::String(v) => s.serialize_str(v),
            Json::Array(items) => {
                let mut seq = s.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Json::Object(members) => {
                let mut map = s.serialize_map(Some(members.len()))?;
                for (k, v) in members {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct JsonVisitor;
        impl<'de> Visitor<'de> for JsonVisitor {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_none<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
                Ok(Json::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
                Ok(Json::Number(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
                Ok(Json::Number(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Json, E> {
                Ok(Json::number(v))
            }
            fn visit_str<E>(self, v: &str) -> Result<Json, E> {
                Ok(Json::String(v.to_owned()))
            }
            fn visit_string<E>(self, v: String) -> Result<Json, E> {
                Ok(Json::String(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Json::Array(items))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
                let mut members = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, Json>()? {
                    members.push((k, v));
                }
                Ok(Json::Object(members))
            }
        }
        d.deserialize_any(JsonVisitor)
    }
}

// ---------------------------------------------------------------------------
// The intermediate request
// ---------------------------------------------------------------------------

pub(crate) struct Request {
    input: Input,
    questions: Vec<Question>,
    safety_identifier: Option<String>,
    /// System One's embedded media clips; there is no Decisions equivalent.
    audio: Option<Json>,
    videos: Option<Json>,
}

enum Input {
    State(Json),
    Messages(Vec<Vec<Part>>),
}

enum Part {
    Text(String),
    Image,
}

struct Question {
    name: Option<String>,
    instructions: Option<Json>,
    kind: Kind,
}

enum Kind {
    /// A noul (System One) / predicate (Decisions) question.
    Predicate {
        criteria: Option<Vec<(String, Json)>>,
    },
    Choice(Vec<ChoiceOption>),
    Score(Vec<Level>),
}

struct ChoiceOption {
    value: ChoiceValue,
    description: Option<Json>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ChoiceValue {
    Text(String),
    Bool(bool),
}

impl ChoiceValue {
    /// The System One key a value travels as.
    fn key(&self) -> String {
        match self {
            ChoiceValue::Text(s) => s.clone(),
            ChoiceValue::Bool(b) => b.to_string(),
        }
    }

    fn to_json(&self) -> Json {
        match self {
            ChoiceValue::Text(s) => Json::str(s.clone()),
            ChoiceValue::Bool(b) => Json::Bool(*b),
        }
    }

    fn from_value(v: &Value) -> Option<Self> {
        match v {
            Value::String(s) => Some(ChoiceValue::Text(s.clone())),
            Value::Bool(b) => Some(ChoiceValue::Bool(*b)),
            _ => None,
        }
    }
}

struct Level {
    label: Json,
    description: Option<String>,
}

const NOT_AN_OBJECT: &str = "request body must be a JSON object";

/// Read a `/v1/systemone` request body.
pub(crate) fn parse_systemone_request(doc: &Json) -> Result<Request, String> {
    let Json::Object(_) = doc else {
        return Err(NOT_AN_OBJECT.into());
    };
    let state = doc.field("state").ok_or("`state` is required")?.clone();
    let Some(Json::Object(entries)) = doc.get("questions") else {
        return Err("`questions` must be an object of named questions".into());
    };
    if entries.is_empty() {
        return Err("`questions` must not be empty".into());
    }
    // A repeated name is one question, the last spelling winning, as it is
    // for every other JSON reader of the same body.
    let entries: Vec<&(String, Json)> = entries
        .iter()
        .enumerate()
        .filter(|(i, (name, _))| !entries[i + 1..].iter().any(|(k, _)| k == name))
        .map(|(_, e)| e)
        .collect();
    let questions = entries
        .iter()
        .map(|(name, q)| systemone_question(name, q))
        .collect::<Result<_, _>>()?;
    Ok(Request {
        input: Input::State(state),
        questions,
        safety_identifier: None,
        audio: doc.field("audio").cloned(),
        videos: doc.field("videos").cloned(),
    })
}

fn systemone_question(name: &str, q: &Json) -> Result<Question, String> {
    let Json::Object(_) = q else {
        return Err(format!("question `{name}` must be an object"));
    };
    let instructions = q.field("instructions").cloned();
    let kind = match q.get("type").and_then(Json::as_str) {
        Some("noul") => {
            let criteria = match q.field("criteria") {
                None => None,
                Some(Json::Object(rules)) => {
                    if rules.iter().any(|(k, _)| k != "true" && k != "false") {
                        return Err(format!(
                            "question `{name}`: noul criteria keys must be `true` or `false`"
                        ));
                    }
                    Some(rules.clone())
                }
                Some(_) => {
                    return Err(format!(
                        "question `{name}`: noul criteria must be an object"
                    ))
                }
            };
            if instructions.is_none() && criteria.is_none() {
                return Err(format!(
                    "question `{name}`: a noul question needs instructions or criteria"
                ));
            }
            Kind::Predicate { criteria }
        }
        Some("choice") => match q.get("criteria") {
            Some(Json::Object(options)) if !options.is_empty() => Kind::Choice(
                options
                    .iter()
                    .map(|(value, description)| ChoiceOption {
                        value: ChoiceValue::Text(value.clone()),
                        description: (!matches!(description, Json::Null))
                            .then(|| description.clone()),
                    })
                    .collect(),
            ),
            _ => {
                return Err(format!(
                    "question `{name}`: choice criteria must be a non-empty object of options"
                ))
            }
        },
        Some("score") => match q.get("criteria") {
            Some(Json::Array(levels)) if !levels.is_empty() => Kind::Score(
                levels
