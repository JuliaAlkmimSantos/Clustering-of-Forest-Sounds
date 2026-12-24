# Clustering of Forest Sounds

**Can an algorithm pick out the animals calling in raw rainforest audio, with no labels at all?**

A rainforest recorder captures far more audio than anyone can listen to, and most of it is background:
insects, wind, rain. Before a bird-call classifier can be trained, someone has to find the calls in
that noise and label them. This project asks how much of that first sorting an unsupervised algorithm
can do by itself.

I took a 24 h recording from a national park in northern Congo, cut a two-minute night window and a
two-minute dawn window, and grouped every 25 ms of sound by its spectral shape. Then I followed the
clusters through a series of visualisations to understand what each one had separated, checked them
against what is visible and audible in the recording, and asked a pretrained bird model whether it
could name any of them.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JuliaAlkmimSantos/Clustering-of-Forest-Sounds/blob/main/notebooks/forest_sounds_clustering_colab.ipynb)

## The short answer

- **Yes for the calls, no for the animals.** Without labels, clustering set aside the background (65 % of
  dawn, 92 % of night) and put each repeating call into its own cluster. It cannot say what made the
  call. A pretrained bird model suggested a species for one of the three calls.
- **The low dawn call is the start of a training set.** It was separated cleanly, repeats every 16 s,
  and BirdNET labels four of its five occurrences as a Red-billed Dwarf Hornbill (confidence up to 0.81,
  still to be confirmed by ear).
- **The clusters separate kinds of sound that a listener would also separate.** A dawn call near
  3.2 kHz, a descending dawn call from 1.4 to 1 kHz, and a night sound at 1.75 kHz that pulses every
  30 ms, a pattern more typical of insects and frogs than of birds, each landed in its own cluster.
- **The visualisations are what made the clusters readable.** Each one answered a question the previous
  one raised: how many kinds of sound, whether they separate, which features separate them, what those
  features mean in Hz, and when each cluster occurs.
- **One method change mattered most.** Giving each 25 ms frame 100 ms of context roughly doubled the
  separation between clusters and made the night result stable.

| | Night, 20:08 | Dawn, 07:51 |
|---|---|---|
| Background | a constant insect chorus, 2 to 2.8 kHz, 92 % of frames | quiet gaps between calls, 65 % of frames |
| Calls found | one pulsing sound near 1.75 kHz, audible from 1:30 | a high call near 3.2 kHz and a descending call from 1.4 to 1 kHz |
| Rhythm | pulses about every 30 ms | the high call repeats about every 13 s, the low call about every 16 s |
| BirdNET suggests | nothing for the caller | low call: Red-billed Dwarf Hornbill, up to 0.81 (to confirm); high call: nothing |
| Listen | [`night_cluster1.wav`](audio/night_cluster1.wav) | [`day_cluster2.wav`](audio/day_cluster2.wav) (high call), [`day_cluster1.wav`](audio/day_cluster1.wav) (low call) |

---

## The exploration, one visualisation at a time

Each figure below is a step. The question it answers is in the heading, and what it contributed to
the exploration is in the text. The numbers come from [`scripts/findings.py`](scripts/findings.py),
[`scripts/compare_methods.py`](scripts/compare_methods.py) and
[`scripts/separation_check.py`](scripts/separation_check.py); the figures from those and
[`scripts/reproduce.py`](scripts/reproduce.py).

### 1. What is in the recording? The spectrograms

| Night | Dawn |
|---|---|
| ![night spectrogram](figures/night_spectrogram.png) | ![day spectrogram](figures/day_spectrogram.png) |

The spectrogram is the listener's view: time across, frequency up, loudness as colour. At night a
band at 2 to 2.8 kHz runs through the whole two minutes, the insect chorus, and a fainter band near
1.7 kHz appears in the last 30 seconds. At dawn there is no constant band. Instead two shapes repeat:
a burst near 3.2 kHz that trails down to about 2.4 kHz, and from 0:45 a note that descends from
about 1.4 to 1 kHz, preceded by a short note near 2 kHz.

**What it contributed:** the targets. Everything that follows is checked against these shapes, and the
difference between the two snippets, calls in silence against calls on a chorus, turns out to decide
how well the clustering works.

### 2. How many numbers describe a frame? The variance curves

| Night | Dawn |
|---|---|
| ![night variance](figures/night_pca_variance.png) | ![day variance](figures/day_pca_variance.png) |

Each 25 ms frame is described by 13 MFCCs, which summarise its spectral shape. PCA rotates them so the
first components carry the most variation. At night 11 components hold 93 % of the variance; at dawn
all 13 are needed, so PCA rotates the data without reducing it. The first two components alone hold
only 24 % at night and 40 % at dawn.

**What it contributed:** a warning. The two-dimensional scatter plots that follow show less than half
of what the clustering sees, so overlap in them is not proof of overlap in the full space.

### 3. How many kinds of sound? The dendrograms

| Night | Dawn |
|---|---|
| ![night dendrogram](figures/night_dendrogram.png) | ![day dendrogram](figures/day_dendrogram.png) |

Ward clustering merges the most similar frames first and records the distance at each merge. Reading
the tree from the top, the last merge at night (distance 121) is much longer than the ones before it
(75 to 85), which is why I cut it into 2 clusters. At dawn the gaps are more even and I cut at 4,
the point after which the merges become small. This is the one place a human judgement enters the
clustering.

**What it contributed:** the number of clusters, and the first hint that night has one distinct
sound over a background while dawn has several.

### 4. Do the kinds separate? The PCA scatter plots

| Night | Dawn |
|---|---|
| ![night PCA](figures/night_pca_clusters.png) | ![day PCA](figures/day_pca_clusters.png) |

Each point is a frame, placed by its first two principal components and coloured by cluster. At dawn
the background and the largest call cluster form separate clouds; the two small clusters overlap each
other. At night the minor cluster is a fringe on the edge of the background cloud, not a cloud of its
own.

**What it contributed:** a first measure of trust. The dawn clusters looked like real groups. The
night cluster did not, and that doubt led to the method comparison in step 9.

### 5. What makes the clusters different? Heatmaps, line graphs and violins

| Night | Dawn |
|---|---|
| ![night heatmap](figures/night_mfcc_heatmap.png) | ![day heatmap](figures/day_mfcc_heatmap.png) |
| ![night lines](figures/night_mfcc_lines.png) | ![day lines](figures/day_mfcc_lines.png) |

The heatmap shows each cluster's mean on every coefficient; the line graph shows the same as a
profile. At night the background sits near zero on every coefficient, which is what "average" means
after standardising, while the caller cluster swings far from zero on almost all of them: a sound with
a spectral shape unlike the rest of the snippet. At dawn each cluster has its own profile, and the two
small clusters have similar ones, shifted.

| Night | Dawn |
|---|---|
| ![night violins](figures/night_violins.png) | ![day violins](figures/day_violins.png) |

The violins show the full distribution, not just the mean, on the five coefficients that differ most
between clusters. At night the caller's median sits about one standard deviation from the
background's on each of them, but most of the two distributions still overlap. At dawn the gaps are
wider, especially on the low-order coefficients, which describe the broad tilt of the spectrum: where
a 3 kHz call and a 1 kHz call differ most.

**What it contributed:** understanding of the clusters as the algorithm sees them. These figures show
*which* features separate the clusters and *how reliably*, frame by frame. They cannot show what the
clusters sound like, because MFCC units are not frequencies. That is the next step.

### 6. What does each cluster sound like, in Hz? The cluster spectra

![Mean spectrum of each dawn cluster in Hz](figures/day_cluster_spectra.png)

Averaging the spectrogram over each cluster's frames, relative to the snippet average, translates the
MFCC profiles back into frequencies. At dawn, cluster 2 is 17 dB louder than average at 3.2 kHz with
a second peak at 2.4 kHz, the high call and its tail. Cluster 1 peaks 25 dB up at 1.3 kHz, the start
of the low call. Cluster 0 peaks 17 dB up at 1.06 kHz, the end of the low call, and again near 2 kHz,
the lead note. Cluster 3 is flat: the background.

![Mean spectrum of each night cluster in Hz](figures/night_cluster_spectra.png)

At night the caller cluster is 12 dB louder than average at 1.75 kHz and nowhere else. The background
cluster is flat.

**What it contributed:** the link between clusters and the shapes in the spectrograms. Each
non-background cluster matches one call, and the two small dawn clusters match the two ends of the
same descending call.

### 7. When does each cluster occur? The timelines

![Dawn spectrogram with the time each cluster occurs](figures/day_timeline.png)

The coloured rows mark the frames of each cluster under the spectrogram. Cluster 2 sits under each of
the nine high calls, and clusters 1 and 0 sit under each of the five low calls. Counting the loudest
5 % of frames in each call's frequency band, 85 % of the high call's fall in cluster 2, and the low
call's split 64 % into cluster 1 and 36 % into cluster 0. The high call repeats about every 13 s
(median gap between bursts) and the low call about every 16 s, starting at 0:45.

![Night spectrogram with the time each cluster occurs, two methods](figures/night_timeline.png)

At night, the caller band at 1.6 to 1.9 kHz rises from about −3 dB to +6 dB relative to the snippet
average over the last 30 seconds, and its energy repeats every 30 ms (autocorrelation 0.75). The two
rows compare methods, explained in step 9: the notebook method marks scattered frames as "caller"
from the start, while adding 100 ms of context confines it to the last 30 seconds, where the sound
actually is.

**What it contributed:** the evidence that the clusters are calls, not noise, and the first usable
data product: for each call, the times at which it occurs. A 30 ms pulse that gets 9 dB louder could
be an animal that started calling or one that came closer; a single microphone cannot tell.

### 8. Is one cluster one call? The dendrogram, cut by cut

![Dawn dendrogram with the cuts at 2, 3 and 4 groups](figures/day_dendrogram_story.png)

Returning to the dawn tree with the clusters named: two groups separate the background from every
call; three separate the high call from the low call; only at four does the low call split into its
upper and lower halves, and those two are the last to separate. The split is most likely because the
call's pitch sweeps from 1.4 to 1 kHz, so its start and end have different spectral shapes.

![Dawn frames on the first two principal components, named](figures/day_pca_story.png)

The same scatter as step 4, now with names: the background and the high call are compact, separate
clouds; the two halves of the low call sit next to each other, overlapping, as the tree says.

**What it contributed:** the correction that four clusters are three sounds. For labelling, the two
low-call clusters should be merged first.

### 9. What made the night result trustworthy? The method comparison

![Night frames on the first two principal components, without and with context](figures/night_pca_context.png)

A single 25 ms frame is a short description of a call. Smoothing each frame's features over 100 ms
(ten frames) gives it some of its surroundings. With that change, the night caller pulls away from
the chorus into its own cloud, and the first two components explain 45 % of the variance instead of
24 %. I compared this with two other changes.

| Method | Separation, night / dawn | Stability, night / dawn | Night caller captured (cluster size) | Dawn low call captured |
|---|---|---|---|---|
| Notebook: MFCC + Ward | 0.13 / 0.23 | 0.35 / 0.88 | 70 % (8 % of frames) | 64 % |
| Add delta MFCCs | 0.06 / 0.12 | 0.37 / 0.84 | 89 % (15 %) | 60 % |
| **Add 100 ms context** | **0.29 / 0.44** | **0.80** / 0.84 | **99 % (15 %)** | **76 %** |
| K-means instead of Ward | 0.11 / 0.25 | 0.55 / 0.98 | 100 % (30 %) | 75 % |

Separation is the silhouette score, where above about 0.5 is commonly read as clearly separated
groups. Stability is the agreement (ARI) between the full run and the second minute clustered on its
own, where 1 means identical. Capture is the share of a call's loudest frames that land in a single
non-background cluster; the cluster's size shows whether it is specific or just large.

- **Context is the change that worked.** It raised separation and stability together and made the
  night cluster specific to the last 30 seconds.
- **Delta features lowered separation** without improving stability. They captured more of the night
  caller, but only by doubling the cluster's size.
- **K-means is more stable at dawn but less specific at night.** It catches the night caller only by
  putting 30 % of all frames in its cluster.

**What it contributed:** the setting to use when the aim is to extract calls from a noisy
background, and a measure of how far the night result could be trusted before and after.

### 10. What does it sound like? The cluster audio

Merging each cluster's frames into continuous audio gives something a person can listen to. The
non-background clusters hold about 42 s of the dawn snippet and about 10 s of the night snippet:
roughly 50 s of candidate calls out of 240 s of recording.

| Cluster | Clip | What you hear |
|---|---|---|
| Dawn, high call | [`day_cluster2.wav`](audio/day_cluster2.wav) | the 3.2 kHz call, one after another |
| Dawn, low call (upper part) | [`day_cluster1.wav`](audio/day_cluster1.wav) | the start of the descending call |
| Dawn, low call (lower end and lead note) | [`day_cluster0.wav`](audio/day_cluster0.wav) | the end of the descending call |
| Dawn, background | [`day_cluster3.wav`](audio/day_cluster3.wav) | the gaps |
| Night, caller | [`night_cluster1.wav`](audio/night_cluster1.wav) | the pulsing 1.75 kHz sound |
| Night, background | [`night_cluster0.wav`](audio/night_cluster0.wav) | the chorus |

**What it contributed:** the material a labeller would work from, and the check that the clusters
sound like what the figures say they are.

### 11. Can a model name them? BirdNET against the clusters

BirdNET, from the Cornell Lab of Ornithology, is a neural network trained to recognise birds by their
calls. I ran it on both snippets, restricted to species expected in northern Congo in early
November ([`scripts/birdnet_check.py`](scripts/birdnet_check.py)), and lined its 3-second windows up
with the cluster bursts ([`scripts/birdnet_figures.py`](scripts/birdnet_figures.py)). BirdNET did not
see the clusters; the comparison is by time.

![Dawn spectrogram with the clustered calls and BirdNET's labels per 3 s window](figures/birdnet_day.png)

**The low call: a suggested Red-billed Dwarf Hornbill** (*Lophoceros camurus*). Four of the five low
calls overlap a window with that label, at confidence 0.31, 0.18, 0.77 and 0.81; the first overlap is
under half a second, so the strong evidence is the last three. The call at 1:01 gets no label. The
only other dawn label, a Eurasian Scops-Owl at 0.36, appears once at 1:15, and I treat it as noise.

**The high call: no match.** None of the nine high calls gets a label. In the first 45 seconds only
the high call is sounding, and BirdNET labels nothing there.

![Night spectrogram with the caller and BirdNET's labels per 3 s window](figures/birdnet_night.png)

**The night caller: no match.** BirdNET suggests an African Wood-Owl (*Strix woodfordii*) in 25 of 40
windows, at low confidence, from the first seconds. It does not react when the caller arrives: mean
confidence 0.24 before 1:30 and 0.22 after, with the highest score, 0.62, at 0:03. Either a faint owl
is calling that the clustering did not separate from the chorus, or the chorus itself triggers the
label. It is not the 1.75 kHz sound.

Why only the low call? The recording was sampled at 8 kHz, so it holds nothing above 4 kHz. That
suits its original purpose, monitoring forest elephants, whose calls are very low, but BirdNET learned
from audio that goes up to about 15 kHz, and many birds are recognised by their higher notes. The low
call sits well inside the 4 kHz limit; the high call sits at its edge, so any part above 4 kHz is
missing. The night sound's steady 30 ms pulse is typical of insects and frogs, which BirdNET is not
built to name. Species of the Congo Basin are also probably less represented in its training data
than European or North American ones.

**What it contributed:** a species suggestion for one cluster, checkable because the clustering says
where the call is, and a clear limit: a pretrained bird model fills in one of three calls on 8 kHz
audio.

### 12. Can a classifier learn from the clusters?

As a first test, I trained a simple classifier (logistic regression, with frames far from every class
rejected as "other") on the cluster labels of alternate 10-second blocks and tested it on the blocks
in between ([`scripts/detect_calls.py`](scripts/detect_calls.py)). The two low-call clusters were
merged into one class.

| Class | Recall | Precision |
|---|---|---|
| High call | 0.92 | 0.99 |
| Low call | 0.68 | 0.97 |
| Night caller | 0.61 | 0.96 |

The labels come from the same features the classifier uses, so this is not independent evidence that
the classes are right. It does show that the clusters are consistent enough within a snippet to be
learned: what the classifier finds, it finds precisely, and it misses a third of the low-call and
night-caller frames. The same classifier has been run over the full 24 h recording; those counts are
not reported here until a listening check of sampled detections is complete.

**What it contributed:** the step from clusters to a model. The clusters can train one. Whether the
model generalises beyond the two minutes it learned from is the open question.

---

## Conclusions

**1. The low call is a starting point for classifier data.** The clustering separated it without
labels, located its five occurrences in time, and a pretrained model suggests a species for it. If
the hornbill suggestion holds up by ear, those five calls are the first labelled examples of a
training set that was produced with no prior knowledge of what the recording contained.

**2. The clustering separated calls of different kinds, including, very likely, different kinds of
animal.** The dawn low call carries a bird suggestion. The night sound is a 1.75 kHz pulse every
30 ms, a pattern typical of frogs and insects, which the bird model ignores. The algorithm put them
in different clusters because their spectral shapes differ, not because it knows anything about frogs
or birds, and that is the point: it sorts sound before anyone decides what the sound is.

**3. The visualisations are what made the clusters understandable.** The dendrogram said how many
kinds; the scatter plots said whether they separate; the heatmaps, lines and violins said which
features do the separating and how reliably; the Hz spectra translated that into frequencies; the
timelines placed each cluster on the recording. Without that chain a cluster is a number. With it,
cluster 2 is "the 3.2 kHz call that repeats every 13 s".

**4. What it saves, and what it does not.** In these four minutes, 65 % of dawn and 92 % of night
went straight to background, leaving about 50 s of candidate calls for a person to listen to instead
of 240 s. At the scale of the 24 h recording the clusters trained a classifier that scans the whole
day in under two minutes of computing. What remains for a person is naming the calls, confirming a
sample of the detections, and deciding when a cluster is one sound or two. The clustering replaces
most of the listening, not the listener.

**5. The limits.** Calls have to stand apart in frequency: the two ends of the same sweeping call
were split. Each frame needs context: 25 ms alone was too short. The capture numbers count only the
loudest frames, so faint or distant calls are probably under-represented, and nothing here measures
by how much. And the clusters are sounds, not species: naming them needs a listener or a model, and
on 8 kHz audio the model covered one call in three.

## Next steps

1. **Confirm the hornbill by ear** against reference recordings on xeno-canto, using
   [`day_cluster1.wav`](audio/day_cluster1.wav).
2. **Finish the listening check** of sampled 24 h detections, then report calls per hour with a
   measured precision.
3. **Measure the loudness limit.** Scale a clean call down in steps, mix it into background, and
   find the level at which the clustering stops separating it.
4. **Work on events, not frames.** Merge consecutive frames into calls before clustering, so the
   split low call becomes one sample.
5. **Try a model for the other two calls,** trained on low-sample-rate audio or on frogs and insects.

## Method summary

1. Load the 24 h recording and cut 120 s snippets: night at 20:08 and dawn at 07:51.
2. Compute 13 MFCCs for each 25 ms frame with a 10 ms hop (about 12 000 frames per snippet) and
   standardise them. For the context variant, smooth each coefficient over 10 frames first.
3. Rotate with PCA (11 components at night, all 13 at dawn), cluster with agglomerative Ward
   clustering, and choose the number of clusters from the dendrogram.
4. Interpret: mean spectrum per cluster in Hz, timeline over the spectrogram, capture of each call's
   loudest frames, burst rhythm, cluster audio.
5. Check: silhouette, stability on half the data, a held-out classifier, and BirdNET by time overlap.

The pipeline is in [`soundscape/`](soundscape/); the original walkthrough is in the notebook.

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
| [`soundscape/`](soundscape/) | the analysis as reusable code: features, clustering, interpretation in Hz and seconds, audio, plots, detector |
| [`scripts/`](scripts/) | one script per result: `reproduce.py`, `findings.py`, `compare_methods.py`, `separation_check.py`, `detect_calls.py`, `birdnet_check.py`, `birdnet_figures.py` |
| [`figures/`](figures/), [`audio/`](audio/), [`results/`](results/) | the outputs used in this README |
| `portfolio/` | metadata for my portfolio website |

### Run it

```bash
git clone https://github.com/JuliaAlkmimSantos/Clustering-of-Forest-Sounds
cd Clustering-of-Forest-Sounds
pip install -r requirements.txt

python scripts/reproduce.py         # clusters, cluster audio and the figures of steps 1 to 5
python scripts/findings.py          # timelines, spectra in Hz, dendrogram and PCA stories, call capture
python scripts/compare_methods.py   # the method comparison table
python scripts/separation_check.py  # silhouette, stability, event lengths
python scripts/birdnet_figures.py   # the BirdNET figures, from the saved BirdNET results

# Optional: rerun BirdNET itself (needs TensorFlow)
pip install -r requirements-birdnet.txt
python scripts/birdnet_check.py

# The held-out classifier and 24 h scan need the full recording in data/raw/
python scripts/detect_calls.py
```

Two differences from the notebook. Cluster audio is merged into continuous segments, so it plays in
real time. The notebook's day "listen" cell reused the night variables, and the code fixes that.

## Credits

Recordings from the Elephant Listening Project, K. Lisa Yang Center for Conservation Bioacoustics,
Cornell Lab of Ornithology. BirdNET by the K. Lisa Yang Center and Chemnitz University of Technology.
Built with librosa, scikit-learn, SciPy, pandas, matplotlib and seaborn. Code by Júlia Alkmim Lessa
Santos under the MIT license. The audio excerpts remain the property of the Elephant Listening Project.
