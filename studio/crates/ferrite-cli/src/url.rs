//! Server URL validation for `--server`.

use crate::CliError;

/// Validate a remote server base URL.
///
/// Accepts only `http://` / `https://` origins without credentials, query, or fragment;
/// trailing `/` is stripped. Returns the normalized base URL.
pub fn validate_server_url(raw: &str) -> Result<String, CliError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliError::Config("server URL is empty".into()));
    }
    let url = reqwest::Url::parse(trimmed)
        .map_err(|e| CliError::Config(format!("invalid server URL '{trimmed}': {e}")))?;
    match url.scheme() {
        "http" | "https" => {}
        other => {
            return Err(CliError::Config(format!(
                "unsupported scheme '{other}' (expected http or https)"
            )));
        }
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(CliError::Config(
            "server URL must not embed credentials (user:pass@)".into(),
        ));
    }
    if url.query().is_some() {
        return Err(CliError::Config(
            "server URL must not contain a query string".into(),
        ));
    }
    if url.fragment().is_some() {
        return Err(CliError::Config(
            "server URL must not contain a fragment".into(),
        ));
    }
    let base = url.as_str().trim_end_matches('/').to_string();
    if base.is_empty() {
        return Err(CliError::Config("server URL must include a host".into()));
    }
    Ok(base)
}
