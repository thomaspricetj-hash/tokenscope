use ndarray::Array3;
use ndarray_npy::read_npz;
use serde::Deserialize;
use std::fs::File;
use std::path::Path;

#[derive(Deserialize, Clone, Debug)]
pub struct TokenInfo {
    pub text: String,

    // Future‑proof fields (ignored if not present)
    #[serde(default)]
    pub id: Option<usize>,

    #[serde(default)]
    pub position: Option<usize>,
}

#[derive(Debug)]
pub struct LoadedData {
    pub layers: Array3<f32>,
    pub tokens: Vec<TokenInfo>,
    pub num_layers: usize,
    pub num_tokens: usize,
    pub hidden_dim: usize,
}

/// Fully upgraded loader:
/// - validates NPZ structure
/// - checks shape consistency
/// - checks token count consistency
/// - provides detailed diagnostics
pub fn load_data(npz_path: &str, tokens_path: &str) -> anyhow::Result<LoadedData> {
    // ------------------------------------------------------------
    // 1. Validate file existence
    // ------------------------------------------------------------
    if !Path::new(npz_path).exists() {
        anyhow::bail!("NPZ file not found: {}", npz_path);
    }
    if !Path::new(tokens_path).exists() {
        anyhow::bail!("Tokens file not found: {}", tokens_path);
    }

    // ------------------------------------------------------------
    // 2. Load NPZ
    // ------------------------------------------------------------
    let npz = read_npz(npz_path)
        .map_err(|e| anyhow::anyhow!("Failed to read NPZ '{}': {}", npz_path, e))?;

    if !npz.contains_key("layers") {
        anyhow::bail!("NPZ missing required key 'layers'");
    }

    let layers: Array3<f32> = npz["layers"]
        .to_owned()
        .map_err(|e| anyhow::anyhow!("Failed to extract 'layers' array: {}", e))?;

    let (num_layers, num_tokens, hidden_dim) = layers.dim();

    if num_layers == 0 || num_tokens == 0 || hidden_dim == 0 {
        anyhow::bail!(
            "Invalid NPZ shape: layers={} tokens={} dim={}",
            num_layers,
            num_tokens,
            hidden_dim
        );
    }

    // ------------------------------------------------------------
    // 3. Load tokens JSON
    // ------------------------------------------------------------
    let file = File::open(tokens_path)
        .map_err(|e| anyhow::anyhow!("Failed to open tokens file '{}': {}", tokens_path, e))?;

    let tokens: Vec<TokenInfo> = serde_json::from_reader(file)
        .map_err(|e| anyhow::anyhow!("Failed to parse tokens JSON '{}': {}", tokens_path, e))?;

    if tokens.is_empty() {
        anyhow::bail!("Tokens JSON contains zero tokens");
    }

    // ------------------------------------------------------------
    // 4. Validate token count matches NPZ
    // ------------------------------------------------------------
    if tokens.len() != num_tokens {
        anyhow::bail!(
            "Token count mismatch: NPZ has {} tokens, JSON has {} tokens",
            num_tokens,
            tokens.len()
        );
    }

    // ------------------------------------------------------------
    // 5. Return enriched metadata
    // ------------------------------------------------------------
    Ok(LoadedData {
        layers,
        tokens,
        num_layers,
        num_tokens,
        hidden_dim,
    })
}
