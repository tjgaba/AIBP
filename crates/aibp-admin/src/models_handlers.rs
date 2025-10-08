//! Read handlers for `/admin/v1/models`: list and get-by-id over the
//! configured [`crate::ConfigStore`], returning `ResourceEntry<Model>`
//! as JSON. Models are written declaratively (resources file or etcd),
//! not through this surface.

use aibp_core::resource::ResourceEntry;
use aibp_core::Model;
use axum::extract::{Path, State};
use axum::Json;

use crate::auth::AdminAuth;
use crate::error::AdminError;
use crate::state::AdminState;

