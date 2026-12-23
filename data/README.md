# Data

## Source recording

- **Dataset:** Elephant Listening Project, Congo Soundscapes public database
  <https://www.elephantlisteningproject.org/congo-soundscapes-public-database/>
- **Site:** national park in northern Republic of the Congo, Gilbertiodendron forest, 25 km² recorder grid
- **File used:** `nn06c_20171105_000000.wav`, 24 h starting 2017-11-05 at 20:07:47 local time
- **Format:** 8 kHz, 16-bit mono, SWIFT recorder at 47.5 dB gain

The full file is about 1.4 GB and is **not** in this repository. Download it from the database above
into `data/raw/` if you want to cut your own snippets.

## Snippets in `data/snippets/`

Two 120 s cuts of that recording, the ones analysed in the original notebook:

| file | offset into recording | local time (approx.) | content |
|---|---|---|---|
| `night_20171105_offset60s_120s.wav` | 60 s | 20:08 | nocturnal: insects, frogs, a pulsating repeated call |
| `day_20171105_offset42200s_120s.wav` | 42 200 s | 07:51 next morning | diurnal: many overlapping bird vocalisations |

They were recovered from the notebook's embedded audio players, so their amplitude is normalised
to full scale. MFCCs are standardised per coefficient before clustering, so this does not change the
results. The recordings belong to the Elephant Listening Project (Cornell Lab of Ornithology) and are
redistributed here only as short research excerpts; please cite them when you reuse them.
