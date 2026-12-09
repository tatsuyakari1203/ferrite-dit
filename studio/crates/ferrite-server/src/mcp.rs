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

/// The crisp tools advertised by `tools/list` (Wave FD-W10c2 adds the two MoGe-2 depth tools;
/// Wave FD-W11d adds the PramaLLC/BEN3 foreground-matting tool; Wave FD-W25l-v2 adds the three
/// zero-Python V8 skin-blotch / lens-match / ROI chain-lock tools).
const TOOL_NAMES: [&str; 17] = [
    "ferrite_health",
    "ferrite_list_models",
    "ferrite_generate",
    "ferrite_generate_image",
    "ferrite_edit_image",
    "ferrite_upscale",
    "ferrite_upscale_image",
    "ferrite_darkroom",
    "ferrite_depth_estimate",
    "ferrite_depth_bokeh",
    "ferrite_matting_ben3",
    "ferrite_skin_blotch_v8",
    "ferrite_lens_match",
    "ferrite_roi_chain_lock",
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
            "name": "ferrite_generate_image",
            "description": "Generate an image from flat arguments; every Wave FD-W6b knob (guidance, step cache, samplers, detail daemon, .fditkv, multi-ref, AlphaAnything, Optical V4.2) is optional and maps into the FerriteRecipe.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": { "type": "string" },
                    "negative_prompt": { "type": "string" },
                    "model": {
                        "type": "string",
                        "description": "Model id (examples: \"klein-4b\", \"flux3\", \"z-image-turbo\", \"z-image-base\", \"z-image-edit\").",
                        "examples": ["klein-4b", "flux3", "z-image-turbo", "z-image-base", "z-image-edit"]
                    },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "steps": { "type": "integer" },
                    "seed": { "type": "integer" },
                    "guidance_mode": { "type": "string", "enum": ["standard", "cfg_zero_star", "apg", "fresca"] },
                    "cfg_zero_init_steps": { "type": "integer" },
                    "apg_momentum": { "type": "number" },
                    "apg_norm_threshold": { "type": "number" },
                    "fresca_scale_low": { "type": "number" },
                    "fresca_scale_high": { "type": "number" },
                    "sampler": { "type": "string", "enum": ["euler", "res_2m", "res_2s", "er_sde", "grad_est", "dpmpp_2m", "heun_pp", "res_3s"] },
                    "scheduler": { "type": "string", "enum": ["flux2", "beta57", "beta", "bong_tangent", "linear_quadratic", "kl_optimal", "gits"] },
                    "step_cache_mode": { "type": "string", "enum": ["none", "fbc", "taylorseer", "magcache"] },
                    "step_cache_threshold": { "type": "number" },
                    "step_cache_interval": { "type": "integer" },
                    "step_cache_warmup": { "type": "integer" },
                    "detail_daemon_amount": { "type": "number" },
                    "detail_daemon_start": { "type": "integer" },
                    "detail_daemon_end": { "type": "integer" },
                    "detail_daemon_bias": { "type": "number" },
                    "detail_daemon_exponent": { "type": "number" },
                    "kv_cache_load_path": { "type": "string" },
                    "kv_cache_save_path": { "type": "string" },
                    "ref_images": { "type": "array", "items": { "type": "string" } },
                    "alpha_mode": { "type": "boolean" },
                    "optical_v4": { "type": "boolean" },
                    "vae_despike": { "type": "boolean" },
                    "tpdf_quantize": { "type": "boolean" },
                    "zimage_vae_path": {
                        "type": "string",
                        "description": "Optional 16-ch FLUX.1/Z-Image VAE checkpoint override for z-image-* models (registered into AuxPaths)."
                    }
                },
                "required": ["prompt"],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_edit_image",
            "description": "E1-v2c edit (inpaint / eraser / outpaint) with mask, outpaint padding and seamless blend; feather/lanpaint refinement engages automatically once edit_mode + mask_path are bound.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": { "type": "string" },
                    "negative_prompt": { "type": "string" },
                    "model": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "steps": { "type": "integer" },
                    "seed": { "type": "integer" },
                    "edit_mode": { "type": "string", "enum": ["inpaint", "outpaint", "eraser"] },
                    "mask_path": { "type": "string" },
                    "outpaint_pad": { "type": "string", "enum": ["gray_808080", "harmonic", "mirror_blur"] },
                    "edit_blend": { "type": "string", "enum": ["multiband", "poisson"] },
                    "edit_task": { "type": "string", "enum": ["outpaint", "object_removal"] },
                    "ref_images": { "type": "array", "items": { "type": "string" } },
                    "guidance_mode": { "type": "string", "enum": ["standard", "cfg_zero_star", "apg", "fresca"] },
                    "step_cache_mode": { "type": "string", "enum": ["none", "fbc", "taylorseer", "magcache"] }
                },
                "required": ["prompt"],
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
            "name": "ferrite_upscale_image",
            "description": "SeedVR2 optical-optimized upscale with the V4.2 color_fix knob; runs synchronously and returns the upscale result JSON.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "shot_id": { "type": "string" },
                    "input_path": { "type": "string" },
                    "input_asset_sha256": { "type": "string" },
                    "target_width": { "type": "integer" },
                    "target_height": { "type": "integer" },
                    "seed": { "type": "integer" },
                    "color_fix": { "type": "string", "enum": ["none", "wavelet", "adain", "lab"] },
                    "noise_scale": { "type": "number" },
                    "input_noise_scale": { "type": "number" },
                    "latent_noise_scale": { "type": "number" },
                    "lab_lum_weight": { "type": "number" }
                },
                "required": ["target_width", "target_height"],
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
            "name": "ferrite_depth_estimate",
            "description": "Run MoGe-2 monocular metric depth estimation on an image (asset SHA or inline base64 PNG); stores depth/normal/mask PNG assets and returns their SHAs plus stats.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_sha256": { "type": "string", "description": "Uploaded-asset SHA key of the input image" },
                    "image_png_b64": { "type": "string", "description": "Inline base64-encoded input image" },
                    "image_bytes_b64": { "type": "string", "description": "Alias of image_png_b64" },
                    "want_normal_png": { "type": "boolean", "description": "Also store an L2-normal PNG asset" },
                    "want_mask_png": { "type": "boolean", "description": "Also store a sigmoid confidence-mask PNG asset" }
                },
                "anyOf": [
                    { "required": ["image_sha256"] },
                    { "required": ["image_png_b64"] },
                    { "required": ["image_bytes_b64"] }
                ],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_depth_bokeh",
            "description": "Apply physical linear-light optical depth bokeh (signed-CoC polygonal iris) to an image; chains a MoGe-2 estimate first unless depth_sha256 supplies an explicit metric depth plane. Returns shot_id, stats, and stored asset SHAs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_sha256": { "type": "string" },
                    "image_png_b64": { "type": "string" },
                    "image_bytes_b64": { "type": "string" },
                    "depth_sha256": { "type": "string", "description": "Raw little-endian f32 metric depth plane asset ([H, W])" },
                    "focus_depth": { "type": "number" },
                    "aperture_radius_px": { "type": "number" },
                    "near_scale": { "type": "number" },
                    "far_scale": { "type": "number" },
                    "blades": { "type": "integer" },
                    "highlight_gain": { "type": "number" },
                    "highlight_thresh": { "type": "number" },
                    "cats_eye": { "anyOf": [ { "type": "boolean" }, { "type": "integer" } ] },
                    "input_is_srgb": { "anyOf": [ { "type": "boolean" }, { "type": "integer" } ] },
                    "output_as_srgb": { "anyOf": [ { "type": "boolean" }, { "type": "integer" } ] }
                },
                "anyOf": [
                    { "required": ["image_sha256"] },
                    { "required": ["image_png_b64"] },
                    { "required": ["image_bytes_b64"] }
                ],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_matting_ben3",
            "description": "Run PramaLLC/BEN3 foreground matting (Wave FD-W11d) on an image (asset SHA or inline base64); returns best-hypothesis alpha stats plus stored alpha/RGBA PNG asset SHAs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_sha256": { "type": "string" },
                    "image_png_b64": { "type": "string" },
                    "image_bytes_b64": { "type": "string" },
                    "model_path": { "type": "string", "description": "Explicit BEN3 checkpoint override" },
                    "refine_guided": { "type": "boolean", "description": "Color Guided Filter edge refine inside the cutout pass" },
                    "estimate_fg_ml": { "type": "boolean", "description": "Germer 2020 multi-level foreground estimation" },
                    "output_rgba_png": { "type": "boolean", "description": "Also return a straight-alpha RGBA8 cutout PNG" }
                },
                "anyOf": [
                    { "required": ["image_sha256"] },
                    { "required": ["image_png_b64"] },
                    { "required": ["image_bytes_b64"] }
                ],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_skin_blotch_v8",
            "description": "Run the zero-Python V8 skin-blotch evening (Wave FD-W25l-v2) on a stored asset; dry_run=true returns the resolved config summary fully offline (no CUDA, no image decode).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_sha256": { "type": "string", "description": "Stored-asset SHA key of the input image" },
                    "preset": { "type": "string", "enum": ["natural", "editorial", "angel-tan", "off"] },
                    "opacity": { "type": "number", "description": "Blend opacity in [0.0, 1.0] (default 1.0)" },
                    "linear": { "type": "boolean", "description": "Input is linear-light RGB" },
                    "dry_run": { "type": "boolean", "description": "Return the resolved config summary without executing" }
                },
                "required": ["image_sha256"],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_lens_match",
            "description": "Run the zero-Python 4-stage optical lens match (Wave FD-W25l-v2) on a stored asset; dry_run=true returns the resolved config summary fully offline (no CUDA, no image decode).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_sha256": { "type": "string", "description": "Stored-asset SHA key of the input image" },
                    "preset": { "type": "string", "enum": ["wide-13to27", "pro", "subtle", "natural", "off"] },
                    "opacity": { "type": "number", "description": "Blend opacity in [0.0, 1.0] (default 1.0)" },
                    "linear": { "type": "boolean", "description": "Input is linear-light RGB" },
                    "dry_run": { "type": "boolean", "description": "Return the resolved config summary without executing" }
                },
                "required": ["image_sha256"],
                "additionalProperties": false
            }
        },
        {
            "name": "ferrite_roi_chain_lock",
            "description": "Run the zero-Python 0-ULP ROI chain-lock restore (Wave FD-W25l-v2): source bytes win inside every protected shape over the edited composite; dry_run=true returns the shape summary fully offline (no CUDA, no image decode).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_sha256": { "type": "string", "description": "Stored-asset SHA key of the original source image" },
                    "edited_sha256": { "type": "string", "description": "Stored-asset SHA key of the edited composite image" },
                    "shapes": {
                        "type": "array",
                        "maxItems": 16,
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": { "type": "string", "enum": ["rect", "rotated_ellipse"] },
                                "x0": { "type": "number" },
                                "y0": { "type": "number" },
                                "x1": { "type": "number" },
                                "y1": { "type": "number" },
                                "cx": { "type": "number" },
                                "cy": { "type": "number" },
                                "rx": { "type": "number" },
                                "ry": { "type": "number" },
                                "angle_rad": { "type": "number" },
                                "feather_px": { "type": "number" },
                                "normalized": { "type": "boolean" }
                            },
                            "required": ["kind"]
                        }
                    },
                    "dry_run": { "type": "boolean", "description": "Return the shape summary without executing" }
                },
                "required": ["source_sha256", "edited_sha256"],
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
        "ferrite_generate_image" => {
            if args.get("linear_hdr") == Some(&Value::Bool(true)) {
                return Err(
                    "linear_hdr is only supported on POST /v1/images/generations".to_string(),
                );
            }
            let req: crate::ImageGenRequest =
                serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
            req.validate_paths().map_err(|e| e.to_string())?;
            let recipe = req.to_recipe();
            recipe.validate().map_err(|e| e.to_string())?;
            // Forward a per-request Z-Image VAE override into the service's AuxPaths
            // (only after the request fully validates: invalid calls never mutate state).
            if let Some(p) = req.zimage_vae_path.as_deref() {
                state.service.register_zimage_vae_path(p.to_string());
            }
            let record = state
                .jobs
                .submit(crate::jobs::JobRequest::Generate {
                    recipe,
                    ref_asset_sha256s: Vec::new(),
                    mask_asset_sha256: None,
                })
                .map_err(|e| e.to_string())?;
            Ok(format!(
                "job {} queued (status: {})",
                record.id,
                record.status.as_str()
            ))
        }
        "ferrite_edit_image" => {
            let req: crate::ImageEditRequest =
                serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
            req.validate_paths().map_err(|e| e.to_string())?;
            let recipe = req.to_recipe();
            recipe.validate().map_err(|e| e.to_string())?;
            let record = state
                .jobs
                .submit(crate::jobs::JobRequest::Generate {
                    recipe,
                    ref_asset_sha256s: Vec::new(),
                    mask_asset_sha256: None,
                })
                .map_err(|e| e.to_string())?;
            Ok(format!(
                "job {} queued (status: {})",
                record.id,
                record.status.as_str()
            ))
        }
        "ferrite_upscale_image" => {
            let req: crate::UpscaleImageRequest =
                serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
            req.validate_paths().map_err(|e| e.to_string())?;
            let input_path = req
                .resolve_input(&state.assets)
                .map_err(|e| e.to_string())?;
            let opt = req.to_opt_request(input_path);
            opt.validate().map_err(|e| e.to_string())?;
            let resp = state
                .service
                .upscale_seedvr2_opt(&opt)
                .map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())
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
        // Wave FD-W10c2: MoGe-2 depth estimate / physical optical bokeh share the HTTP handler
        // cores (identical validation + AssetStore wiring as POST /v1/depth/*).
        "ferrite_depth_estimate" => {
            let body: crate::DepthEstimateBody =
                serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
            let v = crate::depth_estimate_core(state, &body).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&v).map_err(|e| e.to_string())
        }
        "ferrite_depth_bokeh" => {
            let body: crate::DepthBokehBody =
                serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
            let v = crate::depth_bokeh_core(state, &body).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&v).map_err(|e| e.to_string())
        }
        // Wave FD-W11d: PramaLLC/BEN3 foreground matting shares the HTTP handler core
        // (identical validation + AssetStore wiring as POST /v1/matting/ben3).
        "ferrite_matting_ben3" => {
            let body: crate::MattingBen3Body =
                serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
            let v = crate::matting_ben3_core(state, &body).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&v).map_err(|e| e.to_string())
        }
        // Wave FD-W25l-v2: the three zero-Python V8 engines share the HTTP handler cores
        // (identical upfront validation + AssetStore wiring as POST /v1/v8/*).
        "ferrite_skin_blotch_v8" => {
            let body: crate::V8SkinBlotchBody =
                serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
            let v = crate::v8_skin_blotch_core(state, &body).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&v).map_err(|e| e.to_string())
        }
        "ferrite_lens_match" => {
            let body: crate::V8LensMatchBody =
                serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
            let v = crate::v8_lens_match_core(state, &body).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&v).map_err(|e| e.to_string())
        }
        "ferrite_roi_chain_lock" => {
            let body: crate::V8RoiChainLockBody =
                serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
            let v = crate::v8_roi_chain_lock_core(state, &body).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&v).map_err(|e| e.to_string())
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
