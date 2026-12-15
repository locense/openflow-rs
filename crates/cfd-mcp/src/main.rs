//! `cfd-mcp` binary: openflow-rs stdio MCP server.
//!
//! Protocol red line: stdout carries only legal JSON-RPC frames; every
//! diagnostic (including startup configuration) goes to stderr.
//!
//! Configuration via environment: `OPENFLOW_CASES_DIR` (default
//! `./cases`), `OPENFLOW_PYTHON` (default: local `.venv/bin/python`,
//! then `python3`).

#![forbid(unsafe_code)]

use cfd_mcp::config::McpConfig;
use cfd_mcp::tools::serve_stdio;

#[tokio::main]
async fn main() {
    let config = McpConfig::from_env();
    eprintln!(
        "openflow-mcp {} starting (stdio): cases_dir={} python={} ({:?})",
        env!("CARGO_PKG_VERSION"),
        config.cases_dir.display(),
        config.python.path.display(),
        config.python.source,
    );
    if let Err(err) = serve_stdio(config).await {
        eprintln!("openflow-mcp: server error: {err}");
        std::process::exit(1);
    }
}
