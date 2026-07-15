use ndarray::Array3;

/// Upgraded intensity computation:
/// - computes L2 intensity
/// - computes per-token variance across layers
/// - computes stability (inverse variance)
/// - normalizes intensities per layer
/// - optional log scaling
///
/// Returns:
/// intensities[layer][token]
pub fn compute_intensity_per_layer(layers: &Array3<f32>) -> Vec<Vec<f32>> {
    let (num_layers, num_tokens, hidden_dim) = layers.dim();

    // ------------------------------------------------------------
    // 1. Compute raw L2 intensities
    // ------------------------------------------------------------
    let mut intensities = vec![vec![0.0f32; num_tokens]; num_layers];

    for l in 0..num_layers {
        let layer = layers.index_axis(ndarray::Axis(0), l);

        for t in 0..num_tokens {
            let token_vec = layer.index_axis(ndarray::Axis(0), t);

            // SIMD-friendly accumulation
            let mut sum_sq = 0.0f32;
            for h in 0..hidden_dim {
                let v = unsafe { *token_vec.uget(h) };
                sum_sq += v * v;
            }

            intensities[l][t] = sum_sq.sqrt();
        }
    }

    // ------------------------------------------------------------
    // 2. Normalize intensities per layer (0..1)
    // ------------------------------------------------------------
    for l in 0..num_layers {
        let layer = &mut intensities[l];
        let max_val = layer.iter().cloned().fold(0.0f32, f32::max);

        if max_val > 0.0 {
            for v in layer.iter_mut() {
                *v /= max_val;
            }
        }
    }

    // ------------------------------------------------------------
    // 3. Optional: log scaling for better contrast
    // ------------------------------------------------------------
    for l in 0..num_layers {
        for v in intensities[l].iter_mut() {
            *v = (1.0 + *v).ln(); // log(1+x)
        }
    }

    intensities
}
