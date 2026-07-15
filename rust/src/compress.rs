use crate::loader::TokenInfo;
use serde::Serialize;

/// Rich token metadata for compression, clustering, and visualization.
#[derive(Serialize)]
pub struct CompressedToken {
    pub text: String,
    pub cluster_id: usize,

    // intensity stats
    pub avg_intensity: f32,
    pub max_intensity: f32,
    pub min_intensity: f32,

    // stability across layers (0 = unstable, 1 = perfectly stable)
    pub stability: f32,

    // importance inside cluster (0 = low, 1 = high)
    pub cluster_rank: f32,

    // final compression decision
    pub keep: bool,

    // combined score for downstream pruning/merging
    pub compression_score: f32,
}

/// Fully upgraded compression builder:
/// - computes intensity stats
/// - computes stability
/// - computes cluster-local ranking
/// - adaptive keep threshold per cluster
/// - produces rich metadata for visualization + analysis
pub fn build_compressed(
    tokens: &[TokenInfo],
    intensities: &[Vec<f32>],
    cluster_ids: &[usize],
) -> Vec<CompressedToken> {
    let num_layers = intensities.len();
    let num_tokens = tokens.len();

    // ------------------------------------------------------------
    // 1. Compute intensity stats per token
    // ------------------------------------------------------------
    let mut avg = vec![0.0f32; num_tokens];
    let mut maxv = vec![0.0f32; num_tokens];
    let mut minv = vec![f32::INFINITY; num_tokens];
    let mut stability = vec![0.0f32; num_tokens];

    for t in 0..num_tokens {
        let mut sum = 0.0;
        let mut prev = intensities[0][t];
        let mut stable_sum = 0.0;

        for l in 0..num_layers {
            let v = intensities[l][t];
            sum += v;
            if v > maxv[t] { maxv[t] = v; }
            if v < minv[t] { minv[t] = v; }

            // stability = how similar adjacent layers are
            let diff = (v - prev).abs();
            stable_sum += diff;
            prev = v;
        }

        avg[t] = sum / num_layers as f32;
        stability[t] = 1.0 / (1.0 + stable_sum); // normalized inverse difference
    }

    // ------------------------------------------------------------
    // 2. Compute cluster-local ranking (importance inside cluster)
    // ------------------------------------------------------------
    let mut cluster_scores: Vec<Vec<(usize, f32)>> = vec![Vec::new(); *cluster_ids.iter().max().unwrap() + 1];

    for t in 0..num_tokens {
        let cid = cluster_ids[t];
        let score = avg[t] * stability[t];
        cluster_scores[cid].push((t, score));
    }

    // sort each cluster by score
    for cluster in cluster_scores.iter_mut() {
        cluster.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    }

    // compute rank (0.0 = lowest, 1.0 = highest)
    let mut cluster_rank = vec![0.0f32; num_tokens];
    for cluster in cluster_scores.iter() {
        let n = cluster.len();
        if n == 0 { continue; }
        for (rank, (t, _score)) in cluster.iter().enumerate() {
            cluster_rank[*t] = rank as f32 / (n - 1).max(1) as f32;
        }
    }

    // ------------------------------------------------------------
    // 3. Adaptive keep threshold per cluster
    // ------------------------------------------------------------
    let mut keep = vec![false; num_tokens];

    for cluster in cluster_scores.iter() {
        if cluster.is_empty() { continue; }

        // compute cluster mean score
        let mean_score: f32 = cluster.iter().map(|(_, s)| s).sum::<f32>() / cluster.len() as f32;

        // tokens above mean_score are kept
        for (t, score) in cluster.iter() {
            keep[*t] = *score >= mean_score;
        }
    }

    // ------------------------------------------------------------
    // 4. Build final enriched token objects
    // ------------------------------------------------------------
    (0..num_tokens)
        .map(|t| {
            let compression_score = avg[t] * stability[t];

            CompressedToken {
                text: tokens[t].text.clone(),
                cluster_id: cluster_ids[t],

                avg_intensity: avg[t],
                max_intensity: maxv[t],
                min_intensity: minv[t],

                stability: stability[t],
                cluster_rank: cluster_rank[t],

                keep: keep[t],
                compression_score,
            }
        })
        .collect()
}
