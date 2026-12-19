//! Direct, offline tools for the CDE Certificate Verify app. No MCP server.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use goose_agent::operation::Emitter;
use goose_agent::tool::ToolProvider;

use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, ErrorData, JsonObject, Tool};
use serde_json::{json, Value};

use crate::verify;

const TOOL_VERIFY: &str = "verify";
const TOOL_READ_QUALIFICATION: &str = "read_qualification";
const TOOL_READ_RECEIPT: &str = "read_receipt";

fn text_result(text: &str) -> CallToolResult {
    CallToolResult::success(vec![ContentBlock::text(text.to_string())])
}

fn text_error(message: &str) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(message.to_string())])
}

fn tool(name: &str, description: &str, schema: Value) -> Tool {
    let mut tool = Tool::new(name.to_string(), description.to_string(), JsonObject::new());
    tool.input_schema = Arc::new(serde_json::from_value(schema).unwrap_or_else(|_| {
        rmcp::model::JsonObject::new().into()
    }));
    tool
}

pub struct CdeTools {
    pub root: PathBuf,
    pub tools: Vec<Tool>,
    pub read_only: std::collections::HashSet<String>,
    pub instructions: String,
}

impl CdeTools {
    pub fn new(root: PathBuf) -> Result<Arc<Self>> {
        let root = std::fs::canonicalize(&root)
            .map_err(|e| anyhow!("root {}: {e}", root.display()))?;
        let research = root.join("research").join("cde-final");
        if !research.join("QUALIFICATION.json").is_file() {
            return Err(anyhow!(
                "{} is not a CDE-final research checkout with research/cde-final/QUALIFICATION.json",
                root.display()
            ));
        }
        let tools = vec![
            tool(TOOL_VERIFY,
                "Run the offline CDE-final certificate verification: SHA-256 of committed git blobs, upstream-unchanged diff, receipt exit codes, principal formula literals, smoke-word digests, and (with generated=true) regenerated artifact digests. Returns the report as JSON text. Never claims a pass a check did not return.",
                json!({"type": "object", "properties": {"generated": {"type": "boolean", "description": "Also check GENERATED.sha256 artifacts (70 files) and sizes.mjs"}}, "additionalProperties": false})),
            tool(TOOL_READ_QUALIFICATION,
                "Return the CDE-final QUALIFICATION.json as text: verdict, principal results, gates, audits.",
                json!({"type": "object", "properties": {}, "additionalProperties": false})),
            tool(TOOL_READ_RECEIPT,
                "Return a receipt file from research/cde-final (name like build, replay, smoke, export, history, controls, audit, sizes.json). Never returns files outside research/cde-final.",
                json!({"type": "object", "required": ["name"], "properties": {"name": {"type": "string", "description": "receipt name, e.g. build, replay, smoke, sizes.json"}}, "additionalProperties": false})),
        ];
        let read_only = tools.iter().map(|t| t.name.to_string()).collect();
        Ok(Arc::new(Self {
            root,
            tools,
            read_only,
            instructions: "CDE Certificate Verify tools. verify runs the offline checks and returns the report; read_qualification and read_receipt return repo files. These tools never modify the checkout.".to_string(),
        }))
    }

    pub fn names(&self) -> std::collections::HashSet<String> {
        self.tools.iter().map(|t| t.name.to_string()).collect()
    }

    fn read_file(&self, name: &str) -> Result<String> {
        let name = name.trim();
        if name.is_empty() || name.contains("..") || name.contains('/') || name.contains('\\') || name.contains('\\') {
            return Err(anyhow!("unsafe receipt name: {name}"));
        }
        let research = self.root.join("research").join("cde-final");
        let path = if name.ends_with(".json") || name.ends_with(".md") {
            research.join(name)
        } else {
            research.join("receipts").join(format!("{name}.txt"))
        };
        if !path.is_file() {
            return Err(anyhow!("no such receipt: {name}"));
        }
        let text = std::fs::read_to_string(&path)?;
        let limit = 96 * 1024;
        if text.len() > limit {
            Ok(format!("{}... [truncated, {} bytes]", &text[..limit], text.len()))
        } else {
            Ok(text)
        }
    }
}

#[async_trait]
impl ToolProvider<crate::agent::Session> for CdeTools {
    async fn tools(&self, _session: &crate::agent::Session) -> Result<Vec<Tool>> {
        Ok(self.tools.clone())
    }

    async fn call(
        &self,
        _session: &crate::agent::Session,
        _request_id: &str,
        call: CallToolRequestParams,
        _emit: &Emitter,
    ) -> Result<CallToolResult, ErrorData> {
        let arguments = call.arguments.clone().unwrap_or_default();
        let result = async {
            match call.name.as_ref() {
                TOOL_VERIFY => {
                    let generated = arguments.get("generated").and_then(Value::as_bool).unwrap_or(false);
                    let report = verify::run_verify(&self.root, generated);
                    Ok(text_result(&verify::report_json(&report).to_string()))
                }
                TOOL_READ_QUALIFICATION => {
                    let path = self.root.join("research").join("cde-final").join("QUALIFICATION.json");
                    Ok(text_result(&std::fs::read_to_string(path)?))
                }
                TOOL_READ_RECEIPT => {
                    let name = arguments.get("name").and_then(Value::as_str)
                        .ok_or_else(|| anyhow!("read_receipt needs a name"))?;
                    Ok(text_result(&self.read_file(name)?))
                }
                other => Err(anyhow!("unknown tool {other}")),
            }
        }
        .await;
        match result {
            Ok(result) => Ok(result),
            Err(error) => Ok(text_error(&format!("tool_call_error: {error:#}"))),
        }
    }
}
