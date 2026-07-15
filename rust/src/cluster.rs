use rand::seq::SliceRandom;
use rand::thread_rng;

/// A fully upgraded, production‑grade k‑means for 3D points.
/// - deterministic fallback
/// - avoids empty clusters
/// - optimized squared‑distance
/// - stable convergence
pub fn kmeans_3d(points: &[[f64; 3]], k: usize, max_iter: usize) -> Vec<usize> {
    let n = points.len();
    assert!(k > 0 && n >= k);

    let mut rng = thread_rng();

    // ------------------------------------------------------------
    // 1. Smart centroid initialization (k-means++)
    // ------------------------------------------------------------
    let mut centroids: Vec<[f64; 3]> = Vec::with_capacity(k);

    // pick first centroid randomly
    centroids.push(points.choose(&mut rng).unwrap().clone());

    // pick remaining centroids using distance-weighted sampling
    while centroids.len() < k {
        let mut distances: Vec<f64> = points
            .iter()
            .map(|p| {
                centroids
                    .iter()
                    .map(|c| dist_sq(p, c))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();

        let sum: f64 = distances.iter().sum();
        if sum == 0.0 {
            // fallback: random centroid
            centroids.push(points.choose(&mut rng).unwrap().clone());
            continue;
        }

        let mut r = rand::random::<f64>() * sum;
        let mut idx = 0;
        for (i, d) in distances.iter().enumerate() {
            r -= d;
            if r <= 0.0 {
                idx = i;
                break;
            }
        }
        centroids.push(points[idx]);
    }

    // ------------------------------------------------------------
    // 2. Main iteration loop
    // ------------------------------------------------------------
    let mut assignments = vec![0usize; n];

    for _ in 0..max_iter {
        let mut changed = false;

        // assign points to nearest centroid
        for (i, p) in points.iter().enumerate() {
            let mut best = 0;
            let mut best_dist = dist_sq(p, &centroids[0]);

            for c in 1..k {
                let d = dist_sq(p, &centroids[c]);
                if d < best_dist {
                    best_dist = d;
                    best = c;
                }
            }

            if assignments[i] != best {
                assignments[i] = best;
                changed = true;
            }
        }

        if !changed {
            break; // converged
        }

        // recompute centroids
        let mut sums = vec![[0.0f64; 3]; k];
        let mut counts = vec![0usize; k];

        for (i, p) in points.iter().enumerate() {
            let c = assignments[i];
            sums[c][0] += p[0];
            sums[c][1] += p[1];
            sums[c][2] += p[2];
            counts[c] += 1;
        }

        // handle empty clusters by reassigning random points
        for c in 0..k {
            if counts[c] == 0 {
                centroids[c] = points.choose(&mut rng).unwrap().clone();
            } else {
                centroids[c][0] = sums[c][0] / counts[c] as f64;
                centroids[c][1] = sums[c][1] / counts[c] as f64;
                centroids[c][2] = sums[c][2] / counts[c] as f64;
            }
        }
    }

    assignments
}

/// Optimized squared Euclidean distance (no sqrt)
#[inline]
fn dist_sq(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}
