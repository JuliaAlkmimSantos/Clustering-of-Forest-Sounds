# Clustering of Forest Sounds

**Can an algorithm pick out the animals calling in raw rainforest audio, with no labels at all?**

I took a 24 h recording from a national park in northern Congo, cut a two-minute night window and a
two-minute dawn window, and grouped every 25 ms of sound by its spectral shape. Then I checked the
groups against what is actually visible and audible in the recording.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JuliaAlkmimSantos/Clustering-of-Forest-Sounds/blob/main/notebooks/forest_sounds_clustering_colab.ipynb)

## What I found

1. **At dawn, clustering found both bird calls on its own.** One cluster holds 85 % of the loudest
   frames of a high call near 3.2 kHz. Two other clusters split a descending low call into its upper
   and lower halves. Both calls repeat every 13 to 16 seconds, and the low call joins at 0:45, which
   looks like two birds answering each other.
2. **At night, the "call" cluster is a second caller that switches on at 1:30.** Over a constant
   insect chorus at 2 to 2.8 kHz, a sound near 1.7 kHz rises by about 10 dB in the last 30 seconds
   and pulses about every 30 ms. That is a fast trill, consistent with an insect or a frog.
3. **One method change mattered most: giving each frame 100 ms of context.** It doubled the
   separation between clusters, made the night result stable, and stopped the night cluster from
   firing on random frames. Adding delta features made things worse.

**Conclusion:** unsupervised clustering of MFCC frames can isolate distinct, repeating calls in raw
forest audio, provided they stand apart in frequency and each frame sees some surrounding sound.
It finds *sounds*, not *species*: turning these clusters into a classifier needs labels.

| | Night, 20:08 | Dawn, 07:51 |
|---|---|---|
| Background | a constant insect chorus, 2 to 2.8 kHz, 92 % of frames | quiet gaps between calls, 65 % of frames |
| Callers found | one pulsing caller near 1.7 kHz, from 1:30 | a high call near 3.2 kHz and a descending call from 1.4 to 1 kHz |
| Rhythm | pulses about every 30 ms | each call repeats every 13 to 16 s |
| Listen | [`night_cluster1.wav`](audio/night_cluster1.wav) | [`day_cluster2.wav`](audio/day_cluster2.wav) (high call), [`day_cluster1.wav`](audio/day_cluster1.wav) (low call) |

---

## The evidence

### Finding 1. At dawn, the clusters line up with the calls

![Dawn spectrogram with the time each cluster occurs](figures/day_timeline.png)

The spectrogram shows two calls. A burst near 3.2 kHz trails down to 2.5 kHz every 13 to 16 seconds.
From 0:45, a note descends from about 1.4 to 1 kHz, preceded by a short note near 2 kHz. The
coloured rows underneath show when each cluster occurs: cluster 2 sits under every high call, and
clusters 1 and 0 sit under every low call.

![Mean spectrum of each dawn cluster in Hz](figures/day_cluster_spectra.png)

Turning each cluster back into frequencies shows what it "hears". Cluster 2 peaks at 3.2 kHz, the
high call, with a second peak at its 2.4 kHz tail. Cluster 1 peaks at 1.3 kHz, the start of the low
call. Cluster 0 peaks at 1.06 kHz, the end of the low call, and at 2 kHz, the lead note.

| Call | Loudest frames captured | By cluster | Repeats every |
|---|---|---|---|
| High call, 3 to 3.6 kHz | 85 % | 2 | about 13 s (median) |
| Low call, 1 to 1.5 kHz | 64 % and 36 % | 1 (upper part) and 0 (lower end) | about 16 s (median), from 0:45 |

**The cluster tree is a hierarchy of sounds.**

![Dawn dendrogram with the cuts at 2, 3 and 4 groups](figures/day_dendrogram_story.png)

Reading the dendrogram from the top down, each cut splits the sound in a meaningful way. Two groups
separate the background from every call. Three groups separate the high call from the low call. Only
at four groups does the low call split into its upper and lower halves, and those two halves are the
last to separate. So the two low-call clusters are one call, which the algorithm treats as two
because its pitch sweeps from 1.4 to 1 kHz.

**In feature space, the background and the high call occupy their own regions.**

![Dawn frames on the first two principal components](figures/day_pca_story.png)

The background (yellow) and the high call (green) form compact, separate clouds. The two halves of the
low call sit next to each other, overlapping, as the tree suggests. This view holds only 40 % of the
variance, so some of the overlap here is resolved in the full 13 dimensions the clustering uses.

### Finding 2. At night, a caller arrives on top of the chorus

![Night spectrogram with the time each cluster occurs, two methods](figures/night_timeline.png)

The bright band at 2 to 2.8 kHz is there for the whole two minutes: that is the background insect
chorus. A fainter band near 1.7 kHz appears at about 1:30. The two rows underneath compare methods.
The notebook method marks scattered frames as "caller" from the start, but adding 100 ms of context
confines it to the last 30 seconds, where the caller actually is.

![Mean spectrum of each night cluster in Hz](figures/night_cluster_spectra.png)

The caller cluster is 12 dB louder than average at 1.75 kHz and nowhere else. The 1.6 to 1.9 kHz band
rises from about −3 dB to +6 dB in the last 30 seconds. Its energy repeats every 30 ms (autocorrelation
0.75), which is why my first reading of this cluster was a "pulsating call".

### Finding 3. Giving each frame 100 ms of context is what worked

![Night frames on the first two principal components, without and with context](figures/night_pca_context.png)

With the notebook method, the night caller is a thin fringe on the edge of the chorus cloud. With
100 ms of context, it pulls away into its own cloud, and the first two components explain 45 % of the
variance instead of 24 %. I compared this change with two others; the numbers come from
[`scripts/compare_methods.py`](scripts/compare_methods.py).

| Method | Separation, night / dawn | Stability, night / dawn | Night caller captured (cluster size) | Dawn low call captured |
|---|---|---|---|---|
| Notebook: MFCC + Ward | 0.13 / 0.23 | 0.35 / 0.88 | 70 % (8 % of frames) | 64 % |
| Add delta MFCCs | 0.06 / 0.12 | 0.37 / 0.84 | 89 % (15 %) | 60 % |
| **Add 100 ms context** | **0.29 / 0.44** | **0.80** / 0.84 | **99 % (15 %)** | **76 %** |
| K-means instead of Ward | 0.11 / 0.25 | 0.55 / 0.98 | 100 % (30 %) | 75 % |

How to read it: separation is the silhouette score, where above about 0.5 means clearly separated
groups. Stability is the agreement (ARI) between the full run and the second minute clustered on
its own, where 1 means identical. Capture is the share of a call's loudest frames that land in a
single non-background cluster; the cluster's size shows whether it is specific or just large.

- **Context is the change that worked.** A single 25 ms frame is too short to describe a call, so
  frames inside one call were split apart and stray frames were grouped with real calls.
- **Delta features added noise.** At 8 kHz with 10 ms hops they mostly track frame-to-frame jitter.
- **K-means is more stable on dawn but less specific at night.** It catches the night caller only by
  putting 30 % of all frames in its cluster.

## Is it ready for a classifier?

Not yet. Even with context, dawn separation (0.44) is below the 0.5 that would mean clearly separated
groups, and one call is split across two clusters. At night, the frames themselves overlap:

![Night: the five MFCC coefficients that separate the clusters most](figures/night_violins.png)

On every one of the five most useful coefficients, the caller's median sits about one standard
deviation from the background's, but most of the two distributions still overlap. A frame-by-frame
classifier would confuse them often.

A classifier trained on these clusters would reproduce them with over 90 % accuracy, but that is
circular: the labels come from the same features. See
[`scripts/separation_check.py`](scripts/separation_check.py).

## Next steps

1. **Label by ear.** Listen to the clips in [`audio/`](audio/) and name each cluster. A few labels
   per cluster turn this into a training set for a real classifier.
2. **Work on events, not frames.** Merge consecutive frames into calls before clustering, so one call
   becomes one sample. The split low call would become one sample.
3. **Turn the clusters into a call detector.** Train a model on the cluster labels and run it over the
   full 24 h recording to count each call per hour: when the dawn chorus starts and when the insects
   take over.
4. **Compare with a learned bird-sound model** such as BirdNET, to see whether it separates the dawn
   calls better than MFCCs.

---

<details>
<summary><b>Method details: the original walkthrough and figures</b></summary>

### Pipeline for analysis

1. **Import and segment audio.** Load the 24 h recording and cut 120 s snippets, night at 20:08 and day at 07:51.
2. **Visualise spectrograms.** Use the short-time Fourier transform (STFT) to inspect the acoustic patterns.
3. **Extract features.** Compute 13 MFCC coefficients for each 25 ms frame with a 10 ms hop, and standardise them, giving about 12 000 frames per snippet.
4. **Reduce dimensions and cluster.** Keep the PCA components that hold about 95 % of the variance, then group frames with agglomerative clustering (Ward).
5. **Analyse cluster relationships.** Use a dendrogram to see how far apart groups are and choose the number of clusters.
6. **Visualise cluster patterns.** Plot heatmaps and line plots of the mean MFCCs per cluster.
7. **Identify key features.** Use violin plots of the coefficients that differ most between clusters.
8. **Interpret results.** Listen to each cluster and separate background noise from biological signals.

### Choosing the number of PCA components

| Night | Day |
|---|---|
| ![night variance](figures/night_pca_variance.png) | ![day variance](figures/day_pca_variance.png) |

### Choosing the number of clusters at night

The largest jump in merge distance suggests 2 clusters.

![night dendrogram](figures/night_dendrogram.png)

### Heatmaps of mean MFCC per cluster

Each row is a cluster's average MFCC vector; strong red or blue marks a distinctive spectral shape.
The Hz spectra in the evidence section show the same information in frequencies.

| Night | Day |
|---|---|
| ![night heatmap](figures/night_mfcc_heatmap.png) | ![day heatmap](figures/day_mfcc_heatmap.png) |

### Line graphs of mean MFCCs

At night the background barely moves from 0, while the caller cluster takes extreme values on every
coefficient, the signature of a repetitive sound. By day the clusters have more complex shapes.

| Night | Day |
|---|---|
| ![night lines](figures/night_mfcc_lines.png) | ![day lines](figures/day_mfcc_lines.png) |

### Day violin distributions

By day the low coefficients such as zH2 matter because bird calls make frequency differences very
noticeable.

![day violins](figures/day_violins.png)

</details>

## Data information

- **Dataset:** [Elephant Listening Project, Congo Soundscapes public database](https://www.elephantlisteningproject.org/congo-soundscapes-public-database/)
- **Location:** national park in northern Congo, Gilbertiodendron forest, 25 km² recorder grid
- **Date:** recorded on 5 November 2017, file `nn06c_20171105_000000.wav`
- **Time:** the recording started at 20:07:47 (UTC+08:00) and lasts 24 h
- **Audio:** 8 kHz, 16 bit, at a SWIFT gain setting of 47.5 dB

The two 120 s snippets are in [`data/snippets/`](data/snippets/). See [`data/README.md`](data/README.md)
for how they were cut and the terms of use.

## Repository guide

| Folder | What it holds |
|---|---|
| [`notebooks/`](notebooks/) | the original Colab notebook where the exploration happened (outputs stripped) |
| [`soundscape/`](soundscape/) | the analysis as reusable code: features, clustering, interpretation in Hz and seconds, audio, plots |
| [`scripts/`](scripts/) | one script per result: `reproduce.py`, `findings.py`, `compare_methods.py`, `separation_check.py` |
| [`figures/`](figures/), [`audio/`](audio/), [`results/`](results/) | the outputs used in this README |
| `portfolio/` | metadata for my portfolio website |

### Run it

```bash
git clone https://github.com/JuliaAlkmimSantos/Clustering-of-Forest-Sounds
cd Clustering-of-Forest-Sounds
pip install -r requirements.txt

python scripts/reproduce.py         # clusters, cluster audio and the method-detail figures
python scripts/findings.py          # the evidence: timelines, spectra in Hz, dendrogram, PCA views, call capture
python scripts/compare_methods.py   # the "what worked" table
python scripts/separation_check.py  # the classifier-readiness checks
```

Two differences from the notebook. Cluster audio is merged into continuous segments, so it plays in
real time. The notebook's day "listen" cell reused the night variables, and the code fixes that.

## Credits

Recordings from the Elephant Listening Project, K. Lisa Yang Center for Conservation Bioacoustics,
Cornell Lab of Ornithology. Built with librosa, scikit-learn, SciPy, pandas, matplotlib and seaborn.
Code by Júlia Alkmim Lessa Santos under the MIT license. The audio excerpts remain the property of the
Elephant Listening Project.
