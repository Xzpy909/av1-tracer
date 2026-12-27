//! Notes the commit, so that the example programs can show which version they are.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // This file changes with each commit and each checkout.
    if let Some(log) = git(&["rev-parse", "--git-path", "logs/HEAD"]) {
        if std::path::Path::new(&log).exists() {
            println!("cargo:rerun-if-changed={log}");
        }
    }
    // If this is a part of another repository, such as a program with a copy of the library, its
    // commits are of no use here.
    let is_own = git(&["rev-parse", "--show-prefix"]).is_some_and(|prefix| prefix.is_empty());
    let commit = git(&["rev-parse", "--short", "HEAD"]).filter(|_| is_own);
    println!("cargo:rustc-env=AV1_TRACER_COMMIT={}", commit.unwrap_or_default());
}

fn git(arguments: &[&str]) -> Option<String> {
    let output = Command::new("git").args(arguments).output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    output.status.success().then(|| text.trim().to_string())
}
