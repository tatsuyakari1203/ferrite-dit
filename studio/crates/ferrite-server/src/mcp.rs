//! Streamable HTTP MCP endpoint: JSON-RPC 2.0 over `POST /v1/mcp`.

use serde_json::{Value, json};

use crate::ServerState;

/// MCP protocol version advertised by `initialize`.
const PROTOCOL_VERSION: &str = "2024-11-05";

/// Handle one JSON-RPC 2.0 request; returns `(status_code, response_body_or_none)`.
pub fn handle_rpc(state: &ServerState, req: &Value) -> (axum::http::StatusCode, Option<Value>) {
    use axum::http::StatusCode;

    let id = req.get("id").cloned().unwrap_or(Value::Null);
    // JSON-RPC 2.0 envelope check: anything else is an invalid request (-32600).
    if req.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return (
            StatusCode::OK,
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32600, "message": "invalid request: 'jsonrpc' must be \"2.0\"" }
            })),
        );
    }
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(Value::Null);

    match method {
        "initialize" => (
            StatusCode::OK,
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "ferrite-server", "version": env!("CARGO_PKG_VERSION") },
                }
            })),
        ),
        "notifications/initialized" => (StatusCode::ACCEPTED, None),
        "ping" => (
            StatusCode::OK,
            Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} })),
        ),
        "tools/list" => (
            StatusCode::OK,
            Some(json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": tool_defs() } })),
        ),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or(json!({}));
            if !TOOL_NAMES.contains(&name) {
                // Unknown tool → JSON-RPC error (per MCP spec), not an isError content block.
                return (
                    StatusCode::OK,
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": format!("unknown tool: {name}") }
                    })),
                );
            }
            match call_tool(state, name, &args) {
                Ok(text) => (
                    StatusCode::OK,
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "content": [{ "type": "text", "text": text }], "isError": false }
                    })),
                ),
                Err(msg) => (
                    StatusCode::OK,
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "content": [{ "type": "text", "text": msg }], "isError": true }
                    })),
                ),
            }
        }
        "" if req.get("id").is_none() => (StatusCode::ACCEPTED, None), // bare notification
        _ => (
            StatusCode::OK,
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {method}") }
            })),
        ),
    }
}

/// The eight crisp tools advertised by `tools/list`.
const TOOL_NAMES: [&str; 8] = [
    "ferrite_health",
    "ferrite_list_models",
    "ferrite_generate",
    "ferrite_upscale",
    "ferrite_darkroom",
    "ferrite_job_status",
    "ferrite_job_cancel",
    "ferrite_unload_models",
];

fn tool_defs() -> Value {
    json!([
        {
            "name": "ferrite_health",
            "description": "Return the studio health snapshot (engine mode, tokenizer, prompt cache).",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "ferrite_list_models",
            "description": "List registered model descriptors.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "ferrite_generate",
            "description": "Enqueue a Generate job with a Ferrite recipe; returns the job id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "recipe": { "type": "object", "description": "FerriteRecipe JSON" },
                    "ref_asset_sha256s": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Uploaded-asset SHA keys appended as image refs"
                    },
                    "mask_asset_sha256": {
                        "type": "string",
                        "description": "Uploaded-asset SHA key used as the mask ref"
                    }
                },
                "required": ["recipe"],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_upscale",
            "description": "Enqueue a SeedVR2 Upscale job; returns the job id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "request": { "type": "object", "description": "SeedVr2UpscaleRequest JSON" },
                    "input_asset_sha256": {
                        "type": "string",
                        "description": "Uploaded-asset SHA key resolved to the upscale input path"
                    }
                },
                "required": ["request"],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_darkroom",
            "description": "Render a graded darkroom preview for a stored shot; returns asset sha256 + elapsed ms.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "shot_id": { "type": "string" },
                    "request": { "type": "object", "description": "DarkroomPreviewRequest JSON" },
                    "format": { "type": "string", "enum": ["png", "jpeg", "webp"] }
                },
                "required": ["shot_id", "request"],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_job_status",
            "description": "Fetch a job record by id.",
            "inputSchema": {
                "type": "object",
                "properties": { "job_id": { "type": "string" } },
                "required": ["job_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_job_cancel",
            "description": "Request cancellation of a queued or running job.",
            "inputSchema": {
                "type": "object",
                "properties": { "job_id": { "type": "string" } },
                "required": ["job_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_unload_models",
            "description": "Unload all resident GPU models (free VRAM).",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
    ])
}

fn call_tool(state: &ServerState, name: &str, args: &Value) -> Result<String, String> {
    match name {
        "ferrite_health" => {
            Ok(serde_json::to_string_pretty(&state.service.health()).map_err(|e| e.to_string())?)
        }
        "ferrite_list_models" => Ok(serde_json::to_string_pretty(&state.service.list_models())
            .map_err(|e| e.to_string())?),
        "ferrite_generate" => {
            let recipe: ferrite_studio_core::recipe::FerriteRecipe = serde_json::from_value(
                args.get("recipe")
                    .cloned()
                    .ok_or("missing 'recipe' argument")?,
            )
            .map_err(|e| e.to_string())?;
            let ref_asset_sha256s: Vec<String> = args
                .get("ref_asset_sha256s")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let mask_asset_sha256 = args
                .get("mask_asset_sha256")
                .and_then(Value::as_str)
                .map(str::to_string);
            let record = state
                .jobs
                .submit(crate::jobs::JobRequest::Generate {
                    recipe,
                    ref_asset_sha256s,
                    mask_asset_sha256,
                })
                .map_err(|e| e.to_string())?;
            Ok(format!(
                "job {} queued (status: {})",
                record.id,
                record.status.as_str()
            ))
        }
        "ferrite_upscale" => {
            let request: ferrite_studio_core::pipeline::SeedVr2UpscaleRequest =
                serde_json::from_value(
                    args.get("request")
                        .cloned()
                        .ok_or("missing 'request' argument")?,
                )
                .map_err(|e| e.to_string())?;
            let input_asset_sha256 = args
                .get("input_asset_sha256")
                .and_then(Value::as_str)
                .map(str::to_string);
            let record = state
                .jobs
                .submit(crate::jobs::JobRequest::Upscale {
                    request,
                    input_asset_sha256,
                })
                .map_err(|e| e.to_string())?;
            Ok(format!(
                "job {} queued (status: {})",
                record.id,
                record.status.as_str()
            ))
        }
        "ferrite_darkroom" => {
            let shot_id = args
                .get("shot_id")
                .and_then(Value::as_str)
                .ok_or("missing 'shot_id'")?;
            let request: ferrite_studio_core::DarkroomPreviewRequest = serde_json::from_value(
                args.get("request")
                    .cloned()
                    .ok_or("missing 'request' argument")?,
            )
            .map_err(|e| e.to_string())?;
            let format = match args.get("format").and_then(Value::as_str).unwrap_or("png") {
                "jpeg" => ferrite_studio_core::PreviewFormat::Jpeg,
                "webp" => ferrite_studio_core::PreviewFormat::Webp,
                _ => ferrite_studio_core::PreviewFormat::Png,
            };
            let (bytes, elapsed_ms) = state
                .service
                .render_darkroom_bytes(shot_id, &request, format)
                .map_err(|e| e.to_string())?;
            let meta = state
                .assets
                .put(&bytes, mime_for(format))
                .map_err(|e| e.to_string())?;
            Ok(format!(
                "darkroom rendered in {:.1} ms; asset sha256 {}",
                elapsed_ms, meta.sha256
            ))
        }
        "ferrite_job_status" => {
            let job_id = args
                .get("job_id")
                .and_then(Value::as_str)
                .ok_or("missing 'job_id'")?;
            let record = state
                .jobs
                .get(job_id)
                .ok_or_else(|| format!("unknown job {job_id}"))?;
            Ok(serde_json::to_string_pretty(&record).map_err(|e| e.to_string())?)
        }
        "ferrite_job_cancel" => {
            let job_id = args
                .get("job_id")
                .and_then(Value::as_str)
                .ok_or("missing 'job_id'")?;
            let ok = state.jobs.cancel(job_id);
            Ok(if ok {
                format!("job {job_id} cancellation requested")
            } else {
                format!("job {job_id} not found or already terminal")
            })
        }
        "ferrite_unload_models" => {
            state.service.unload_models();
            Ok("all models unloaded".into())
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

fn mime_for(format: ferrite_studio_core::PreviewFormat) -> &'static str {
    match format {
        ferrite_studio_core::PreviewFormat::Png => "image/png",
        ferrite_studio_core::PreviewFormat::Jpeg => "image/jpeg",
        ferrite_studio_core::PreviewFormat::Webp => "image/webp",
    }
}
