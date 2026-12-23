# Clustering of Forest Sounds

Unsupervised grouping of the sounds in a 24 h rainforest recording from northern Congo, by the
spectral shape of 25 ms audio frames. The pipeline turns a snippet of the recording into MFCC
features, clusters them, and gives back **one audio clip per cluster** so you can hear what the
algorithm grouped, plus the diagnostics that explain why.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JuliaAlkmimSantos/Clustering-of-Forest-Sounds/blob/main/notebooks/forest_sounds_clustering_colab.ipynb)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

| | Night (20:08) | Day (07:51) |
|---|---|---|
| Spectrogram | ![night spectrogram](figures/night_spectrogram.png) | ![day spectrogram](figures/day_spectrogram.png) |
| Clusters | ![night clusters](figures/night_pca_clusters.png) | ![day clusters](figures/day_pca_clusters.png) |
| Mean MFCC shape | ![night lines](figures/night_mfcc_lines.png) | ![day lines](figures/day_mfcc_lines.png) |

## What it does

Passive acoustic monitoring produces far more audio than anyone can listen to. Before any species
classifier can be trained, it helps to know **what kinds of sound a recorder actually captures**:
how much is background, how many distinct recurring patterns there are, and when they occur.

This project answers that for one recorder of the Elephant Listening Project's Congo soundscape
grid, with no labels at all:

- a 120 s night snippet separates into **2 clusters**: a steady background (92 % of frames) and a
  pulsating, periodic call that occupies the remaining 8 %, consistent with an insect or frog;
- a 120 s day snippet separates into **4 clusters**: a background cluster (65 % of frames) and
  three smaller clusters (7 %, 8 %, 20 %) with strong and distinct spectral shapes, the
  signature of overlapping bird vocalisations in the dawn chorus.

Every cluster can be played back (`audio/`), and the figures in `figures/` show which cepstral
coefficients drive the separation. Results are written to `results/*.json`.

## How it works

```
24 h WAV ─► cut 120 s snippet ─► STFT (look) ─┐
                                              ├─► MFCC frames (13 × ~12 000) ─► StandardScaler
                                              │        ─► PCA (≈95 % variance) ─► Agglomerative (Ward)
                                              │                  ├─► dendrogram, mean-MFCC heatmap & curves, violin plots
                                              └──────────────────┴─► one continuous audio clip per cluster
```

| Step | Choice | Why |
|---|---|---|
| Frames | 200-sample window (25 ms), 80-sample hop (10 ms), 256-point FFT at 8 kHz | short enough to resolve single insect pulses and bird syllables |
| Features | 13 MFCCs per frame, each standardised | MFCCs summarise spectral *shape*, which is what distinguishes a call from background |
| Reduction | PCA, 11 components at night (93 % of variance), all 13 by day | denoise before clustering; the elbow plot picks the count |
| Clustering | agglomerative, Ward linkage | no assumption of spherical clusters; the dendrogram shows how many groups exist |
| Diagnostics | per-cluster mean MFCC vector; the five coefficients with the largest between-cluster variance | makes the clusters interpretable instead of just numbered |
| Listening | frames of a cluster merged back into continuous audio | the final check is a human ear |

The package is four small modules:

| Module | Contents |
|---|---|
| `soundscape/features.py` | `load_snippet`, `spectrogram_db`, `mfcc_features` |
| `soundscape/clustering.py` | `reduce_and_cluster`, `cumulative_variance`, `linkage_matrix`, `cluster_means`, `discriminative_coefficients` |
| `soundscape/audio.py` | `cluster_audio` (merge frames of one cluster into playable audio), `write_wav` |
| `soundscape/plots.py` | every figure; clusters use a fixed categorical palette plus marker shapes, spectrograms a single-hue ramp, centred MFCC means a diverging map |
| `soundscape/pipeline.py` | `SnippetConfig` → `cluster_snippet()` → `export()` (figures, audio, JSON summary) |

The diagram and node descriptions used by my portfolio site live in `portfolio/system.json`.

### Results

Night snippet (offset 60 s, 2 clusters, PCA 11 components):

| Cluster | Share of frames | Audio | Character |
|---|---|---|---|
| 0 | 91.8 % | 117.8 s | background: mean MFCCs all close to 0 |
| 1 | 8.2 % | 17.5 s | extreme values on every coefficient: a repetitive, periodic call |

Most discriminative coefficients: zH3, zH6, zH5, zH11, zH8.

Day snippet (offset 42 200 s, 4 clusters, PCA 13 components):

| Cluster | Share of frames | Audio |
|---|---|---|
| 0 | 6.9 % | 9.6 s |
| 1 | 8.2 % | 10.7 s |
| 2 | 20.3 % | 27.4 s |
| 3 | 64.6 % | 81.3 s (background) |

Most discriminative coefficients: zH7, zH2, zH9, zH5, zH4.

<details>
<summary>All figures</summary>

| | Night | Day |
|---|---|---|
| PCA variance | ![](figures/night_pca_variance.png) | ![](figures/day_pca_variance.png) |
| Dendrogram | ![](figures/night_dendrogram.png) | ![](figures/day_dendrogram.png) |
| Mean MFCC heatmap | ![](figures/night_mfcc_heatmap.png) | ![](figures/day_mfcc_heatmap.png) |
| Violin plots | ![](figures/night_violins.png) | ![](figures/day_violins.png) |

</details>

### Limitations and next steps

- Two 120 s windows of one day at one recorder. The next step is to run the same pipeline over the
  whole 24 h in sliding windows and plot cluster occupancy against time of day.
- Clusters are spectral shapes, not species. Labelling a few clips per cluster would turn this
  into a weakly supervised classifier.
- MFCCs discard pitch contour; adding delta features or a learned embedding (for example BirdNET
  or Perch) would separate overlapping bird calls better than the dawn-chorus clusters here.

## Run it

```bash
git clone https://github.com/JuliaAlkmimSantos/Clustering-of-Forest-Sounds
cd Clustering-of-Forest-Sounds
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# reproduce every figure, audio clip and number above (about 40 s on a laptop)
python scripts/reproduce.py

# or run on any WAV, any window
python -m soundscape data/raw/nn06c_20171105_000000.wav --name dawn --offset 42200 --duration 120 \
    --n-clusters 4 --n-components 13 --out outputs
```

From Python:

```python
from soundscape import SnippetConfig, cluster_snippet, export

cfg = SnippetConfig(name="night", path="data/snippets/night_20171105_offset60s_120s.wav",
                    n_components=11, n_clusters=2)
result = cluster_snippet(cfg)
result.labels            # cluster id per frame
result.cluster_audio[1]  # numpy audio of cluster 1
export(result, "figures", "audio", "results")
```

The original exploratory notebook is in `notebooks/` (outputs stripped). It expects the full
recording in Google Drive; the package above runs on the two snippets shipped in `data/snippets/`.

## Data and credits

- **Recording:** Elephant Listening Project (K. Lisa Yang Center for Conservation Bioacoustics,
  Cornell Lab of Ornithology), Congo Soundscapes public database,
  file `nn06c_20171105_000000.wav`. See `data/README.md` for details and terms.
- **Libraries:** librosa, scikit-learn, SciPy, pandas, matplotlib, seaborn, soundfile.
- **Author:** Júlia Alkmim Lessa Santos. MIT license for the code; the audio excerpts remain the
  property of the Elephant Listening Project.
