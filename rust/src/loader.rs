use ndarray::Array3;
use ndarray_npy::NpzReader;
use serde::Deserialize;
use std::fs::File;
use std::path::Path;

#[derive(Deserialize, Clone, Debug)]
pub struct TokenInfo {
    pub text: String,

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

pub fn load_data(npz_path: &str, tokens_path: &str) -> anyhow::Result<LoadedData> {
    if !Path::new(npz_path).exists() {
        anyhow::bail!("NPZ file not found: {}", npz_path);
    }
    if !Path::new(tokens_path).exists() {
        anyhow::bail!("Tokens file not found: {}", tokens_path);
    }

    // ------------------------------------------------------------
    // Load NPZ using NpzReader
    // ------------------------------------------------------------
    let file = File::open(npz_path)
        .map_err(|e| anyhow::anyhow!("Failed to open NPZ '{}': {}", npz_path, e))?;

    let mut npz = NpzReader::new(file)
        .map_err(|e| anyhow::anyhow!("Failed to read NPZ '{}': {}", npz_path, e))?;

    // Correct key check: npz.names() returns Result<Vec<String>>
    let names = npz
        .names()
        .map_err(|e| anyhow::anyhow!("Failed to list NPZ keys: {}", e))?;

    if !names.iter().any(|name| name == "layers") {
        anyhow::bail!("NPZ missing required key 'layers'");
    }

    let layers: Array3<f32> = npz
        .by_name("layers")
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
    // Load tokens JSON
    // ------------------------------------------------------------
    let file = File::open(tokens_path)
        .map_err(|e| anyhow::anyhow!("Failed to open tokens file '{}': {}", tokens_path, e))?;

    let tokens: Vec<TokenInfo> = serde_json::from_reader(file)
        .map_err(|e| anyhow::anyhow!("Failed to parse tokens JSON '{}': {}", tokens_path, e))?;

    if tokens.is_empty() {
        anyhow::bail!("Tokens JSON contains zero tokens");
    }

    if tokens.len() != num_tokens {
        anyhow::bail!(
            "Token count mismatch: NPZ has {} tokens, JSON has {} tokens",
            num_tokens,
            tokens.len()
        );
    }

    Ok(LoadedData {
        layers,
        tokens,
        num_layers,
        num_tokens,
        hidden_dim,
    })
}
