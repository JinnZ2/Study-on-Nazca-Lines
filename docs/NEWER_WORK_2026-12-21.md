# Newer work on the Nazca lines: hypotheses and gaps (2026-12-21)

written by: Claude (claude-opus-5-5, self-report) · sweep of repos against current studies · 2026-12-21
asked for: the owner, voice, 2026-12-21: "let's add those into the repo ... they are hypotheses and they are
interesting and they need more exploration between that and the gaps."
status: PROPOSED notes beside the shadow model. Nothing in `shadow/` changes. Co-authored, CC0.

Every item is a hypothesis with its source, date and read depth. Tags: OBSERVED (a source measured or
counted it) / DERIVED (follows from sources) / PROPOSED (an idea to test). VOID = could not be checked.
Read depth: SNIPPET | ABSTRACT | SECTION | FULL_TEXT | BLOCKED.

## H1. AI-assisted survey: counts

```text
source   Sakai, Sakurai, Lu, Olano, Albrecht, Hamann, Freitag. "AI-accelerated Nazca survey nearly
         doubles the number of known figurative geoglyphs and sheds light on their purpose."
         PNAS 121(40) e2407652121, 2024-09-23. doi 10.1073/pnas.2407652121 · SECTION (PMC copy)
OBSERVED 303 new figurative geoglyphs "within only 6 mo of field survey" (Sep 2022 - Feb 2023).
OBSERVED totals in the paper's figures: about 430 known before, about 733 after
         (50 line-type, 683 relief-type). "Nearly doubling" holds for relief-type (380 -> 683).
source   Andina news agency, 2025-11-10, interview with M. Sakai (Yamagata Univ.) · SECTION (stored copy)
OBSERVED (reported) 248 more found in 2023-2024 field seasons, presented at Expo 2025 Osaka;
         "more than 500" found with AI in total; "over 600 candidates" still to check.
check    the voice summary said "~893 figurative total". 733 + 248 = 981, not 893; the 893 figure appears
         on a secondary page only (note.com). Total: UNKNOWN until a primary count is read.
```

## H2. Who the figures were for: the walking viewer

```text
source   Sakai et al. 2024 (above) · SECTION
OBSERVED relief-type figures: average 9 m, mainly human or human-made motifs, average 43 m from
         ancient trails, "objects to be viewed while walking along the trails"; built and viewed by
         individuals or small groups.
OBSERVED line-type figures: average 90 m, mainly wild animals, average 34 m from the
         linear/trapezoidal network; "probably built and used on a community level for ritual activities".
source   Andina 2025-11-10 · SECTION: Sakai ties the large figures to community ceremonies on
         pilgrimages to Cahuachi and the small relief figures near paths to more intimate family rituals.
DERIVED  "not for the sky" fits the relief-type set. The paper does not say this of the line-type set.
```

## H3. Trails first, gathering later

```text
claim    (voice summary) a 2026 study: early geoglyphs on hillsides, on trails, visible from
         considerable distances -> route and camp markers first, later places for gathering and feasting.
source   Live Science, "Why were the Nazca Lines built?" (no date shown; cites "a 2026 study", authors
         and journal not named) · SECTION (stored copy). It carries the quote "were visible from
         considerable distances" and the markers-then-feasting sequence.
VOID     the primary 2026 study behind this was not found. Not filed as OBSERVED.
nearest  Mesia-Montenegro et al., PLOS ONE, doi 10.1371/journal.pone.0350855 (news 2026-06-10) ·
         SECTION via news page; journal page rate-limited at the fetch service, not read.
         Region: Chillon Valley near Lima, NOT Nazca. Monte Carlo null models: Huarabi geoglyphs differ
         from chance placement near routes; Pichausa geoglyphs match random placement. Authors: terrain,
         visibility and erosion could also explain placement. Visibility not tested; feasting not mentioned.
gap      G-H3: find and read the 2026 Nazca/Palpa study the Live Science piece cites; until then
         "route markers -> feasting" is a PROPOSED sequence with one secondary source.
```

## H4. Lunar alignment

```text
source   Basche, C. Bachelor thesis, HTW Dresden, 08/2024 (poster): "Astronomische Untersuchung zur
         Kalendertheorie der Linien von Nasca/Peru hinsichtlich der Mondbahn" · SECTION (poster)
OBSERVED (thesis) ~23.5% of Nasca lines in the NascaGIS set match a lunar standstill direction
         within +-2 deg; about 1/3 point to moonrise or moonset positions regardless of standstill.
         The thesis leaves open whether this is a real lunar link or an apparent correlation.
source   Live Science (above) reports ~8% with "some form of lunar alignment" from Richter's team, and the
         earlier Richter et al. 2021 (Applied Sciences) result: the geoglyphs "certainly cannot be
         interpreted as a calendar system" as a whole.
check    8% (Live Science) vs 23.5% (thesis) differ by definition and tolerance; neither number is
         filed as settled.
gap      G-H4: no null test seen. How many lines would hit a +-2 deg band by chance, given the
         spread of line azimuths? A random-azimuth baseline is a stdlib test this repo can run.
link     the repo's shadow model already computes sun position (NOAA approximation). A moon-position
         extension (standstill azimuths at lat -14.7) sits on the roadmap line "Nighttime/moonlight".
```

## H5. Water

```text
source   Phys.org 2016 on Lasaponara et al., in "Ancient Nasca World: New Insights from Science and
         Archaeology" (Springer, 2016) · SECTION (news page; chapter not read)
OBSERVED (reported) puquios = part of an underground hydraulic system; spiral openings let wind
         push air into the channels and help move water; year-round water access.
VOID     no finding in that source links the puquios to the lines themselves.
source   Lambers 2017 (via Live Science): offerings near trapezoids (crabs, corn, Spondylus) associated
         with water and fertility · SNIPPET
PROPOSED water/fertility ritual at the lines and water engineering at the puquios are two threads,
         not yet one. Gap G-H5: a spatial test of line/trapezoid orientation against puquio and
         aquifer locations.
```

## Gaps between the threads (open)

```text
G-A   one site, several uses over time? H2 (walking viewer), H3 (trail markers, gathering) and H5 (water
      ritual) can all hold if use changed by period. Dated construction sequences are the missing data.
G-B   line-type vs relief-type: H2 splits them by size, motif and audience. H4's lunar numbers are for
      lines, not figures. Which type each claim covers must be named before comparing.
G-C   null baselines: route proximity (Chillon has one), lunar alignment (none seen), water (none seen).
G-D   shadow and visibility: this repo's shadow model can give low-sun visibility windows for a figure
      on flat pampa vs a hillside. That joins H2/H3 (seen from where, when) to the repo's own physics.
      PROPOSED, not run.
```

## Corrections to the summary given on the call

```text
- "~893 total": not found in a primary source (see H1 check).
- "2026 study, hillsides, trails, route markers, feasting": primary study not found (H3, VOID).
  The one 2026 route-proximity study found is from the Chillon Valley, not Nazca.
- "lunar alignment": two numbers in circulation (8% and 23.5%), different definitions (H4).
```

Sources (as read today):
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11459208
- https://andina.pe/ingles/noticia-perus-nasca-lines-geoglyphs-discovered-with-ai-exceed-500-1051420.aspx
- https://www.livescience.com/archaeology/why-were-the-nazca-lines-built
- https://greekreporter.com/2026/06/10/peru-geoglyphs-hidden-links-ancient-travel-routes/
- https://www2.htw-dresden.de/~nazca/diplomarbeiten/Basche/Poster_BA_Basche_2024.pdf
- https://phys.org/news/2016-04-uncovered-purpose-puquios-nasca.html
