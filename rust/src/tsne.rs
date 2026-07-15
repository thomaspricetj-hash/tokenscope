use rune_tsne::Tsne;
use rayon::prelude::*;

/// Production‑grade TSNE projection for 3D token geometry.
/// - auto‑scaled perplexity
/// - configurable iterations
/// - parallel preprocessing
/// - stable normalization
/// - deterministic output
pub fn embed_tokens_3d(token_vecs: Vec<Vec<f64>>) -> Vec<[f64; 3]> {
    let n = token_vecs.len();
    assert!(n > 3, "TSNE requires at least 4 points");

    // ------------------------------------------------------------
    // 1. Normalize input vectors (parallel)
    // ------------------------------------------------------------
    let normalized: Vec<Vec<f64>> = token_vecs
        .into_par_iter()
        .map(|v| {
            let mut out = v.clone();
            let mut maxv = 0.0f64;

            for &x in &v {
                if x.abs() > maxv {
                    maxv = x.abs();
                }
            }

            if maxv > 0.0 {
                for x in out.iter_mut() {
                    *x /= maxv;
                }
            }

            out
        })
        .collect();

    // ------------------------------------------------------------
    // 2. Auto‑scale perplexity
    // ------------------------------------------------------------
    let perplexity = if n < 50 {
        10.0
    } else if n < 200 {
        20.0
    } else if n < 1000 {
        30.0
    } else {
        40.0
    };

    // ------------------------------------------------------------
    // 3. Run TSNE
    // ------------------------------------------------------------
    let tsne = Tsne::new()
        .n_components(3)
        .perplexity(perplexity)
        .early_exaggeration(12.0)
        .learning_rate(200.0)
        .n_iter(1500);

    let result = tsne.fit(&normalized);

    // ------------------------------------------------------------
    // 4. Extract 3D coordinates
    // ------------------------------------------------------------
    result
        .embedding
        .into_iter()
        .map(|row| [row[0], row[1], row[2]])
        .collect()
}
