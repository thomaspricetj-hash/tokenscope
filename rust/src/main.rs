mod loader;
mod tsne;
mod heatmap;
mod cluster;
mod compress;

use crate::loader::load_data;
use crate::compress::build_compressed;

use rayon::prelude::*;
use serde_json::to_writer_pretty;
use std::fs::File;
use anyhow::Result;

fn main() -> Result<()> {
    // ------------------------------------------------------------
    // 1. Load data
    // ------------------------------------------------------------
    let data = load_data(
        "examples/qwen2.5/embeddings.npz",
        "examples/qwen2.5/tokens.json",
    )?;

    let (num_layers, num_tokens, hidden_dim) = data.layers.dim();
    println!(
        "Loaded embeddings: layers={} tokens={} dim={}",
        num_layers, num_tokens, hidden_dim
    );

    // ------------------------------------------------------------
    // 2. Build averaged token vectors (parallelized)
    // ------------------------------------------------------------
    println!("Computing averaged token vectors...");
    let token_vecs: Vec<Vec<f64>> = (0..num_tokens)
        .into_par_iter()
        .map(|t| {
            let mut v = vec![0.0f64; hidden_dim];
            for l in 0..num_layers {
                for h in 0..hidden_dim {
                    v[h] += data.layers[[l, t, h]] as f64;
                }
            }
            for h in 0..hidden_dim {
                v[h] /= num_layers as f64;
            }
            v
        })
        .collect();

    // ------------------------------------------------------------
    // 3. TSNE → 3D coordinates
    // ------------------------------------------------------------
    println!("Running TSNE projection...");
    let coords_3d = tsne::embed_tokens_3d(token_vecs);

    // ------------------------------------------------------------
    // 4. Compute multi-layer intensities
    // ------------------------------------------------------------
    println!("Computing multi-layer intensities...");
    let intensities = heatmap::compute_intensity_per_layer(&data.layers);

    // ------------------------------------------------------------
    // 5. Cluster tokens in 3D
    // ------------------------------------------------------------
    println!("Clustering tokens...");
    let cluster_ids = cluster::kmeans_3d(&coords_3d, 16, 50);

    // ------------------------------------------------------------
    // 6. Build compression metadata
    // ------------------------------------------------------------
    println!("Building compression map...");
    let compressed = build_compressed(&data.tokens, &intensities, &cluster_ids);

    // ------------------------------------------------------------
    // 7. Write output
    // ------------------------------------------------------------
    let out_path = "examples/qwen2.5/compressed_tokens.json";
    let out = File::create(out_path)?;
    to_writer_pretty(out, &compressed)?;

    println!("Wrote {}", out_path);
    println!("Done.");

    Ok(())
}
