# Clustering of Forest Sounds

**Can an algorithm pick out the animals calling in raw rainforest audio, with no labels at all?**

I built this project to learn how to handle audio data: how a recording becomes frames, features and
clusters, what each of those layers shows and hides, and whether unsupervised clustering can do the
first sorting that a bird-call classifier would need. The data is a 24 h recording from a national
park in northern Congo, from which I cut a two-minute night window and a two-minute dawn window.
Along the way I found a few things.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JuliaAlkmimSantos/Clustering-of-Forest-Sounds/blob/main/notebooks/forest_sounds_clustering_colab.ipynb)

## What I found

- **Clustering separated the background from each repeating call without labels.** 65 % of dawn and
  92 % of night went to a background cluster. Each call got its own cluster: a dawn call near
  3.2 kHz, a descending dawn call from 1.4 to 1 kHz (split across two clusters), and a night sound
  at 1.75 kHz pulsing every 30 ms.
- **The low dawn call is a starting point for classifier data.** BirdNET labels four of its five
  occurrences as a Red-billed Dwarf Hornbill (confidence up to 0.81, still to confirm by ear). It
  names neither the high call, which sits at the 4 kHz limit of this 8 kHz recording, nor the night
  sound, whose steady pulse is more typical of frogs and insects than birds.
- **The clustering sorts kinds of sound, not species.** It put a probable bird and a probable
  non-bird in different clusters because their spectra differ, without knowing what either is.
- **One method change mattered most:** giving each 25 ms frame 100 ms of context roughly doubled the
  separation between clusters and made the night result stable.

| | Night, 20:08 | Dawn, 07:51 |
|---|---|---|
| Background | insect chorus, 2 to 2.8 kHz, 92 % of frames | gaps between calls, 65 % of frames |
| Calls found | one pulsing sound near 1.75 kHz, audible from 1:30 | a high call near 3.2 kHz; a descending call from 1.4 to 1 kHz |
| Rhythm | pulses every 30 ms | high call every ~13 s, low call every ~16 s |
| BirdNET | nothing for the caller | low call: hornbill (to confirm); high call: nothing |
| Listen | [`night_cluster1.wav`](audio/night_cluster1.wav) | [`day_cluster2.wav`](audio/day_cluster2.wav), [`day_cluster1.wav`](audio/day_cluster1.wav) |

## The layers of audio data, and what each one showed

Each layer is a different view of the same sound. Learning which question each one answers was the
point of the project.

**1. Spectrogram: the listener's view.** Time across, frequency up, loudness as colour. Night is a
constant band at 2 to 2.8 kHz with a fainter one near 1.7 kHz in the last 30 s. Dawn is silence with
two shapes repeating.

| Night | Dawn |
|---|---|
| ![night spectrogram](figures/night_spectrogram.png) | ![day spectrogram](figures/day_spectrogram.png) |

**2. Features and clusters: the algorithm's view.** Each 25 ms frame becomes 13 MFCCs, a summary of
its spectral shape. PCA rotates them (11 components held 93 % at night; at dawn all 13 were kept),
and Ward clustering groups the frames. The dendrogram sets the number of clusters: the long last
merge at night gives 2, the even gaps at dawn give 4. The scatter plot then shows whether they
separate: at dawn, yes; at night the caller is a fringe on the chorus, the first sign the night
result needed work.

| Dawn dendrogram | Dawn frames on PC1 and PC2 |
|---|---|
| ![day dendrogram](figures/day_dendrogram_story.png) | ![day PCA](figures/day_pca_story.png) |

Cut by cut, the tree says four clusters are three sounds: background, then the high call, then the
low call, which only splits into its upper and lower halves at the last cut because its pitch sweeps.

**3. Which features separate the clusters.** The violins show the five coefficients that differ most,
with their full distributions. At night the caller's median sits a standard deviation from the
background's but the distributions overlap; at dawn the gaps are wider on the low-order coefficients,
which describe the broad tilt of the spectrum, where a 3 kHz and a 1 kHz call differ most.

![day violins](figures/day_violins.png)

**4. Back to Hz: what each cluster sounds like.** MFCC units are not frequencies, so I averaged the
spectrogram over each cluster's frames. Dawn cluster 2 is 17 dB louder than average at 3.2 kHz (the
high call); cluster 1 is 25 dB up at 1.3 kHz and cluster 0 is 17 dB up at 1.06 kHz (the start and
end of the low call). The night caller cluster is 12 dB up at 1.75 kHz and nowhere else.

![day cluster spectra](figures/day_cluster_spectra.png)

**5. Back to seconds: when each cluster occurs.** The rows under the spectrogram mark each cluster's
frames. Cluster 2 sits under each of the nine high calls and holds 85 % of their loudest frames;
clusters 1 and 0 sit under each of the five low calls. At night the caller band rises about 9 dB
over the last 30 s, and its energy repeats every 30 ms.

![day timeline](figures/day_timeline.png)

**6. Listen.** Merging each cluster's frames into audio gives about 50 s of candidate calls out of
240 s of recording, in [`audio/`](audio/). This is the check that the clusters sound like what the
figures say.

**7. A pretrained model as a labeller.** BirdNET ran on the snippets in 3 s windows, with no cluster
information; I lined its labels up with the cluster bursts. Hornbill windows land on the low call
and nowhere else. The night owl label is as strong before the caller arrives as after, so it is not
the caller.

![BirdNET against the dawn clusters](figures/birdnet_day.png)

## What worked and what did not

| Method | Separation, night / dawn | Stability, night / dawn | Night caller captured (cluster size) |
|---|---|---|---|
| Notebook: MFCC + Ward | 0.13 / 0.23 | 0.35 / 0.88 | 70 % (8 % of frames) |
| Add delta MFCCs | 0.06 / 0.12 | 0.37 / 0.84 | 89 % (15 %) |
| **Add 100 ms context** | **0.29 / 0.44** | **0.80** / 0.84 | **99 % (15 %)** |
| K-means instead of Ward | 0.11 / 0.25 | 0.55 / 0.98 | 100 % (30 %) |

Separation is the silhouette score; stability is the agreement (ARI) between the full run and the
second minute clustered alone; capture is the share of the caller's loudest frames in one
non-background cluster. A single 25 ms frame is too short to describe a call; 100 ms of context fixed
that. Delta features lowered separation. K-means caught the night caller only by making its cluster
large.

![night PCA without and with context](figures/night_pca_context.png)

A simple classifier trained on the cluster labels of alternate 10 s blocks and tested on the others
reaches precision 0.96 to 0.99 on all three calls, with recall 0.92 (high call), 0.68 (low call) and
0.61 (night caller). The labels come from the same features, so this shows the clusters are
learnable, not that they are right. Its 24 h counts are not reported until a listening check is done.

## Limits and next steps

- Calls must stand apart in frequency: the two ends of one sweeping call were split.
- Only the loudest frames are counted, so faint or distant calls are under-represented by an unknown
  amount. A next step is to fade a clean call into background and find where clustering loses it.
- Clusters are sounds, not species. Naming them needs a listener, or a model; on 8 kHz audio BirdNET
  covered one call in three.
- Still to do: confirm the hornbill by ear on xeno-canto; finish the listening check of the 24 h
  detections; cluster whole call events instead of frames.

## Data and code

Recording `nn06c_20171105_000000.wav` from the
[Elephant Listening Project, Congo Soundscapes](https://www.elephantlisteningproject.org/congo-soundscapes-public-database/):
northern Congo, 5 November 2017, start 20:07:47, 8 kHz, 16 bit. The two 120 s snippets are in
[`data/snippets/`](data/snippets/) (see [`data/README.md`](data/README.md)).

| Folder | What it holds |
|---|---|
| [`notebooks/`](notebooks/) | the original Colab notebook |
| [`soundscape/`](soundscape/) | the pipeline as code: features, clustering, interpretation in Hz and seconds, audio, plots, detector |
| [`scripts/`](scripts/) | one script per result; `reproduce.py` makes the clusters, `findings.py` the Hz spectra and timelines, `compare_methods.py` the method table, `birdnet_check.py` and `birdnet_figures.py` the BirdNET check, `detect_calls.py` the classifier |
| [`figures/`](figures/), [`audio/`](audio/), [`results/`](results/) | outputs, including the figures not shown here (variance curves, heatmaps, line graphs, night violins) |

```bash
pip install -r requirements.txt
python scripts/reproduce.py && python scripts/findings.py && python scripts/compare_methods.py
```

Recordings from the Elephant Listening Project, K. Lisa Yang Center for Conservation Bioacoustics,
Cornell Lab of Ornithology. BirdNET by the same center and Chemnitz University of Technology. Code by
Júlia Alkmim Lessa Santos, MIT license; the audio excerpts remain the property of the Elephant
Listening Project.
