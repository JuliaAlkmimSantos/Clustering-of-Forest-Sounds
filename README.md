# Clustering of Forest Sounds

An exploratory project: how do you turn raw rainforest audio into something a clustering algorithm
can separate, and do the groups it finds mean anything? I took a 24 h recording from a national park
in northern Congo, cut a night and a day snippet, and grouped every 25 ms frame by its spectral shape,
with no labels. Then I listened to each cluster and read the plots to interpret what is in the sound.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JuliaAlkmimSantos/Clustering-of-Forest-Sounds/blob/main/notebooks/forest_sounds_clustering_colab.ipynb)

**What you can do here**

- Read the walkthrough below, step by step, with the figures and my interpretation of each.
- Listen to every cluster in [`audio/`](audio/): `night_cluster0.wav` is the background, `night_cluster1.wav` the pulsating call.
- Rerun the whole analysis on the shipped snippets in about 40 seconds, or on any other window of the recording.

---

## Pipeline for analysis

1. **Import and segment audio.** Load the 24 h recording and cut 120 s snippets: night at 20:08 and day at 07:51 the next morning.
2. **Visualise spectrograms.** Apply the short-time Fourier transform (STFT) to look at the acoustic patterns before modelling them.
3. **Extract features.** Compute 13 MFCC coefficients for each 25 ms frame, with a 10 ms hop, and standardise them. That gives about 12 000 frames per snippet.
4. **Reduce dimensions and cluster.** Use PCA to keep the components that hold about 95 % of the variance, then agglomerative clustering (Ward) to group frames with similar spectral shapes.
5. **Analyse cluster relationships.** Use a dendrogram to see how far apart the groups are and to choose the number of clusters.
6. **Visualise cluster patterns.** Plot heatmaps and line plots of the mean MFCCs per cluster to find each cluster's characteristic spectral shape.
7. **Identify key features.** Use violin plots of the coefficients that differ most between clusters.
8. **Interpret results.** Listen to each cluster, separate background noise from biological signals, and check whether the clusters are good enough to become classes.

## Visualisation and results

### Spectrograms

| Night (20:08) | Day (07:51) |
|---|---|
| ![night spectrogram](figures/night_spectrogram.png) | ![day spectrogram](figures/day_spectrogram.png) |

The night snippet is dominated by a constant band between about 2 and 2.8 kHz, typical of insect choruses,
with a fainter band near 1.7 kHz. The day snippet shows two calls repeating about every 15 seconds: a
burst around 3 to 3.5 kHz that trails down to 2.5 kHz, and from 0:45 a descending note from about 1.4 to
1 kHz, preceded by a short note near 2 kHz. Their regular rhythm suggests birds calling and answering.

### PCA clusters

| Night: 2 clusters | Day: 4 clusters |
|---|---|
| ![night clusters](figures/night_pca_clusters.png) | ![day clusters](figures/day_pca_clusters.png) |

Frames plotted on the two principal components with the most variance. At night, a small group (8 % of
frames) pulls away from one large mass. By day, the background (65 %) sits apart from three smaller groups.

### Dendrograms

| Night | Day |
|---|---|
| ![night dendrogram](figures/night_dendrogram.png) | ![day dendrogram](figures/day_dendrogram.png) |

The tree diagrams show how frames merge into groups. The largest jumps in merge distance confirm
2 clusters at night and 4 by day.

### Heatmaps

| Night | Day |
|---|---|
| ![night heatmap](figures/night_mfcc_heatmap.png) | ![day heatmap](figures/day_mfcc_heatmap.png) |

Each row is a cluster's average MFCC vector. Values near zero (grey) mean "typical frame". Strong red
or blue means the cluster has a distinctive spectral shape on that coefficient.

### Violin distributions

| Night | Day |
|---|---|
| ![night violins](figures/night_violins.png) | ![day violins](figures/day_violins.png) |

These are the five coefficients that separate the clusters most. By day, the low coefficients such as
zH2 matter a lot because bird vocalisations make frequency differences very noticeable.

### Line graphs of MFCCs

| Night | Day |
|---|---|
| ![night lines](figures/night_mfcc_lines.png) | ![day lines](figures/day_mfcc_lines.png) |

Each line is the spectral shape shared by the frames of one cluster.

- **Night** is the easiest to interpret. The background cluster barely moves from 0. The other cluster
  takes extreme values on every coefficient, the signature of a repetitive, seemingly periodic sound
  such as an insect or a frog's call.
- **Day** has more clusters with extreme and complex shapes, most likely dominated by several birds
  calling at once.

## Are the clusters good enough for a classifier?

Not yet, and checking why was the most useful part of the project. The numbers come from
[`scripts/separation_check.py`](scripts/separation_check.py) and are saved in `results/separation.json`.

| Check | Night | Day | How to read it |
|---|---|---|---|
| Silhouette | 0.13 | 0.23 | above about 0.5 means clearly separated groups |
| Stability when minute 2 is clustered alone (ARI) | 0.35 | 0.88 | 1 means the same groups come back |
| Classifier trained on minute 1, tested on minute 2 | 90 % | 94 % | the clusters are consistent, not that they are species |

- **The day clusters are stable but overlap.** The same four groups come back when the data changes, so
  they reflect real structure. One of them (cluster 1) forms events of 60 ms to about 400 ms, the length
  of a bird syllable, which makes it the best candidate class.
- **The night split is weak.** Two thirds of the "call" cluster's events are single 10 ms frames, and the
  grouping changes a lot when only half the data is used. It is consistent with a fast pulse train, but
  the boundary with the background is fuzzy.
- **A high classifier score here is circular.** The labels come from the same features the classifier
  sees, so 90 % only proves the clusters are learnable. It says nothing about which animal made the sound.

**So the end product of this project** is the cluster explorer: a way to listen to and inspect what a
recorder captures, and to pull out candidate sound events quickly. To become a classifier it needs:

1. **Events instead of frames.** Merge consecutive frames and drop single-frame blips before clustering.
2. **A few human labels per cluster,** taken from the audio clips, to turn clusters into named classes.
3. **Better features,** such as delta MFCCs or a learned bird-sound embedding (for example BirdNET), to separate the overlapping dawn calls.
4. **More data:** run the pipeline over the full 24 h in sliding windows, which would also show when each sound occurs.

## Data information

- **Dataset:** [Elephant Listening Project, Congo Soundscapes public database](https://www.elephantlisteningproject.org/congo-soundscapes-public-database/)
- **Location:** national park in northern Congo, Gilbertiodendron forest, 25 km² recorder grid
- **Date:** recorded on 5 November 2017, file `nn06c_20171105_000000.wav`
- **Time:** the recording started at 20:07:47 (UTC+08:00) and lasts 24 h
- **Audio:** 8 kHz, 16 bit, at a SWIFT gain setting of 47.5 dB

The two 120 s snippets analysed here are in [`data/snippets/`](data/snippets/). See [`data/README.md`](data/README.md)
for how they were cut and the terms of use.

---

## Repository guide

| Folder | What it holds |
|---|---|
| [`notebooks/`](notebooks/) | the original Colab notebook where the exploration happened (outputs stripped) |
| [`soundscape/`](soundscape/) | the same steps as tidy, reusable code: features, clustering, audio, plots |
| [`scripts/`](scripts/) | `reproduce.py` regenerates every figure, clip and number; `separation_check.py` runs the classifier-readiness checks |
| [`figures/`](figures/), [`audio/`](audio/), [`results/`](results/) | the outputs used in this README |
| `portfolio/` | metadata for my portfolio website |

### Run it

```bash
git clone https://github.com/JuliaAlkmimSantos/Clustering-of-Forest-Sounds
cd Clustering-of-Forest-Sounds
pip install -r requirements.txt

python scripts/reproduce.py         # figures, cluster audio and summaries
python scripts/separation_check.py  # the classifier-readiness table

# any other window of the full recording, once downloaded into data/raw/
python -m soundscape data/raw/nn06c_20171105_000000.wav --name dawn --offset 42200 --duration 120 \
    --n-clusters 4 --n-components 13 --out outputs
```

Two differences from the notebook. Cluster audio is now merged into continuous segments, so it plays in
real time. The notebook's day "listen" cell reused the night variables, and the code fixes that.

## Credits

Recordings from the Elephant Listening Project, K. Lisa Yang Center for Conservation Bioacoustics,
Cornell Lab of Ornithology. Built with librosa, scikit-learn, SciPy, pandas, matplotlib and seaborn.
Code by Júlia Alkmim Lessa Santos under the MIT license. The audio excerpts remain the property of the
Elephant Listening Project.
