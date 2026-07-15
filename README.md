TOKEN SCOPE - README (NOTEPAD VERSION)



TokenScope

3D Token Geometry, Multi-Layer Heatmaps, Clustering, and Compression for LLM Embeddings



TokenScope is a hybrid Rust and Python toolkit for analyzing, visualizing, and compressing token embeddings from modern language models. It converts per-layer embeddings into 3D geometric structures, multi-layer heatmaps, cluster-aware compression maps, and detailed token metrics.



This project is designed for:



AI engineers



LLM researchers



Model visualization developers



Token compression and pruning work



Anyone exploring internal model geometry



FEATURES



3D Token Geometry

Projects high-dimensional token embeddings into 3D using TSNE with normalization, auto-scaled perplexity, and early exaggeration.



Multi-Layer Heatmaps

Computes intensity values across all transformer layers. Includes normalization, log scaling, and stability metrics.



Cluster-Aware Token Compression

Uses upgraded k-means++ clustering to identify token groups, compute stability, rank tokens inside clusters, and generate compression scores.



Hybrid Architecture

Python extracts embeddings from LLMs.

Rust performs TSNE, clustering, heatmap generation, and compression.



Clean GitHub-Ready Design

Clear module layout, strong error handling, metadata export, and extensible architecture.



PROJECT STRUCTURE



tokenscope/

python/

extractor.py

rust/

Cargo.toml

src/

main.rs

loader.rs

tsne.rs

heatmap.rs

cluster.rs

compress.rs

examples/

qwen2.5/

README.txt (this file)



INSTALLATION



Rust:

cd tokenscope/rust

cargo build --release



Python:

pip install ollama numpy



USAGE



Step 1: Extract embeddings using Python



from extractor import dump\_embeddings



dump\_embeddings(

prompt="Explain quantum entanglement.",

model="qwen2.5:7b",

out\_dir="examples/qwen2.5"

)



This produces:

embeddings.npz

tokens.json

metadata.json



Step 2: Run TokenScope in Rust



cd tokenscope/rust

cargo run --release



Output:

examples/qwen2.5/compressed\_tokens.json



COMPRESSION LOGIC



TokenScope computes:



average intensity



maximum intensity



minimum intensity



stability across layers



cluster rank



compression score (intensity multiplied by stability)



Tokens are kept or pruned using adaptive cluster-local thresholds.



This produces high-quality compression maps for:



prompt compression



memory compression



token merging



visualization



model analysis



WHY TOKEN SCOPE EXISTS



Modern language models encode geometric structures inside their hidden states. TokenScope reveals these structures by projecting embeddings into 3D, analyzing multi-layer activation patterns, clustering tokens by geometric similarity, identifying stable semantic cores, and pruning noise.



ROADMAP



Current:



TSNE 3D projection



Multi-layer heatmaps



K-means++ clustering



Compression scoring



Hybrid Rust and Python pipeline



Planned:



UMAP 3D projection



GPU TSNE using wgpu



DBSCAN and HDBSCAN clustering



Interactive 3D viewer using egui and wgpu



WebAssembly visualization for GitHub Pages



Reversible token compression maps



LICENSE



MIT License



CONTRIBUTING



Pull requests are welcome. TokenScope is designed to be easy to extend. You can add new projection methods, clustering algorithms, visualization modules, or compression heuristics.



ACKNOWLEDGEMENTS



TokenScope is inspired by modern research into token geometry, transformer interpretability, embedding visualization, and compression techniques.

