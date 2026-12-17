//! The codec-free and oracle-isolated boundary of `jpxl-perceptual`, asserted
//! rather than assumed.
//!
//! `jpxl-perceptual` is a codec-agnostic clean-room SSIMULACRA2 implementation
//! (AKR `jpegxl-rs.policy.perceptual-metric-clean-room`). Its default build
//! must pull zero JPXL codec crates (`jpxl-core`, `jpxl-encode`,
//! `jpxl-encode-policy`, `jpxl-plan-render`) and zero third-party oracle crates
//! (`ssimulacra2`). Nothing in Rust prevents someone from dropping
//! `optional = true` or wiring an extra feature into `default` — the build
//! would still compile while silently widening the dependency graph. The
//! manifest is the real enforcement, so the manifest is what this test reads.

use std::path::Path;

fn read_manifest() -> String {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    std::fs::read_to_string(&manifest)
        .unwrap_or_else(|err| panic!("reading {}: {err}", manifest.display()))
}

/// Proves `[features]` defines `default = []` so a default build enables no
/// codec integration and no oracle crate.
#[test]
fn default_features_are_empty() {
    let text = read_manifest();
    let features = toml_section(&text, "[features]");
    let default_rhs = features.iter().find_map(|line| {
        let (key, rhs) = line.split_once('=')?;
        (key.trim() == "default").then(|| {
            rhs.chars()
                .filter(|ch| !ch.is_whitespace())
                .collect::<String>()
        })
    });
    assert_eq!(
        default_rhs.as_deref(),
        Some("[]"),
        "jpxl-perceptual/Cargo.toml must define `default = []` in [features] \
         so default builds stay codec-free and free of third-party oracle crates"
    );
}

/// Proves every entry in `[dependencies]` is optional, so `default = []` pulls
/// zero codec crates (`jpxl-core`, `jpxl-encode`, `jpxl-encode-policy`,
/// `jpxl-plan-render`) and zero third-party oracle crates (`ssimulacra2`).
#[test]
fn all_dependencies_are_optional() {
    let text = read_manifest();
    for raw_line in text.lines() {
        let trimmed = strip_comment(raw_line).trim();
        assert!(
            !trimmed.starts_with("[dependencies."),
            "unexpected sub-table `{trimmed}` in jpxl-perceptual/Cargo.toml: \
             keep all dependencies as single-line `optional = true` entries \
             under [dependencies] so the default codec-free boundary stays auditable"
        );
    }

    let entries = toml_section(&text, "[dependencies]");
    for line in entries {
        let Some((key, rhs)) = line.split_once('=') else {
            panic!(
                "unexpected non-assignment line in [dependencies]: `{line}` \
                 (each dependency must be a single-line `key = {{ ..., optional = true }}` entry)"
            );
        };
        assert!(
            rhs.contains("optional = true"),
            "dependency `{}` in jpxl-perceptual/Cargo.toml must set `optional = true`: \
             default features (`default = []`) must pull zero codec crates \
             (jpxl-core, jpxl-encode, jpxl-encode-policy, jpxl-plan-render) and \
             zero third-party oracle crates (ssimulacra2)",
            key.trim()
        );
    }
}

/// Proves no feature other than `parity-oracle` references `parity-oracle` or
/// `ssimulacra2`, keeping the test-only oracle isolated from production builds.
#[test]
fn parity_oracle_is_isolated() {
    let text = read_manifest();
    let features = toml_section(&text, "[features]");
    let mut current_feature: Option<&str> = None;
    for line in features {
        let value = if let Some((key, rhs)) = line.split_once('=') {
            current_feature = Some(key.trim());
            rhs
        } else {
            line
        };
        if current_feature == Some("parity-oracle") {
            continue;
        }
        assert!(
            !value.contains("parity-oracle") && !value.contains("ssimulacra2"),
            "feature `{}` in jpxl-perceptual/Cargo.toml must not reference \
             `parity-oracle` or `ssimulacra2`: the rust-av oracle is test-only \
             and must stay isolated behind the `parity-oracle` feature",
            current_feature.unwrap_or("<unknown>")
        );
    }
}

/// Returns the non-empty, comment-stripped lines belonging to the TOML table
/// `header` (for example `"[features]"` or `"[dependencies]"`), stopping at
/// the next `[table]` header.
///
/// Uses `str::lines()`, which handles both `\n` and `\r\n` line endings, and
/// strips both full-line and inline `#` comments outside quoted strings.
fn toml_section<'a>(manifest: &'a str, header: &str) -> Vec<&'a str> {
    let mut in_section = false;
    let mut lines = Vec::new();
    for raw_line in manifest.lines() {
        let trimmed = strip_comment(raw_line).trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            if in_section {
                break;
            }
            if trimmed == header {
                in_section = true;
            }
            continue;
        }
        if in_section {
            lines.push(trimmed);
        }
    }
    lines
}

/// Strips a `#` comment outside single- or double-quoted TOML strings.
fn strip_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return line.get(..idx).unwrap_or(line),
                _ => {}
            }
        }
    }
    line
}

#[test]
fn toml_section_handles_crlf_and_comments() {
    let sample = "\
[package]\r\n\
name = \"example\"\r\n\
\r\n\
# leading comment mentioning [features] and ssimulacra2\r\n\
[features] # inline header comment\r\n\
# full-line comment: parity-oracle = [\"dep:ssimulacra2\"]\r\n\
default = [] # keep empty, never ssimulacra2\r\n\
extra = [\"dep:foo\"] # mentions parity-oracle only in a comment\r\n\
\r\n\
[dependencies]\r\n\
foo = { path = \"../foo\", optional = true } # comment\r\n\
";
    assert_eq!(
        toml_section(sample, "[features]"),
        vec!["default = []", "extra = [\"dep:foo\"]"]
    );
    assert_eq!(
        toml_section(sample, "[dependencies]"),
        vec!["foo = { path = \"../foo\", optional = true }"]
    );
}
