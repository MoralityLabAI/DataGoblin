//! CDE Certificate Verify, a Goose GDK app.
//!
//! Verifies the Lean 4 CDE-final proof certificates offline through the repo's own checks:
//! hashes of committed git blobs, receipt exit codes, principal formula literals, smoke-word
//! digests and optional regenerated artifacts. It never claims a pass a check did not return,
//! and it never presents certificates as a hill-climb target.

pub mod agent;
pub mod skills;
pub mod text_tools;
pub mod tools;
pub mod lean;
pub mod verify;
