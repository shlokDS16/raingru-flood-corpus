# Step 8 (Colab CPU) — EVENT 5 (closing) = ASSAM Jul-2020 (Brahmaputra floodplain, rural).
# Role in the corpus: pure-rural anchor in a new basin + fills the ARCHIVE-DEPTH curve at 26
# epochs (13, 13, 26, 37, 54 — dose-response for the depth axis).
#
# ── VERIFIED FACTS (ASF param API 2026-08-27) ──
#   * Four tracks alive over the AOI; chosen: **S1A Path 150 DESCENDING** (matches the
#     Kerala/Hyderabad DESC convention). 46 dates 2019-01-10..2020-07-15 with ONE missed
#     cycle (2019-08-14) → clean continuous run: **2019-08-26 -> 2020-07-15 = 28 scenes ->
#     27 consecutive 12-day pairs** (corrected from 27/26 after the live Cell-2 count;
#     full annual cycle: post-monsoon, dry winter, pre-monsoon, 2020 monsoon to the flood).
#   * Co-event pair = **2020-07-03 -> 2020-07-15**; the July wave (worst of Assam-2020's three)
#     peaked ~Jul 13-20 with the Brahmaputra above danger level -> Jul-15 acquisition in-peak
#     conditions; Barpeta among worst-hit districts (in AOI).
#
# ── DESIGN ──
#   AOI: lower Brahmaputra channel belt west of Guwahati (Barpeta/Nalbari/Kamrup south bank):
#   lon 91.00-91.60 E, lat 26.20-26.60 N. Grid EPSG:4326 @ 0.00075 deg -> W=800, H=533.
#   Project 'assam2020', looks 20x4, apply_water_mask=False. 26 pairs ≈ 260-390 credits.
#   26 pairs x 426k px ≈ 9.8M windows -> 4M cap engages (uniform rule).
#   Reference: EXACT Kerala UN-SPIDER recipe (VH, DESCENDING, ratio>1.25, JRC seasonality>=10,
#   slope<5 [flat valley — appropriate], conn>8). before = 2020-06-20..2020-07-04 (between
#   waves), after = 2020-07-12..2020-07-17 (peak; includes 07-15 P150 + 07-16 P77 DESC).
#   EXPECT a LARGE flooded fraction (Assam floods are vast; possibly 0.05-0.25) — a new
#   class-balance regime for the corpus (gate judges corridor/floodplain shape + plausibility).
#   JRC seasonality>=10 removes the braided permanent channel; seasonal floodplain remains.
#
# Cells 1-9 mirror the established flow (chat versions are the runnable ones):
#   1 install+auth (folder data/coherence_assam)
#   2 scene search: P150 DESC 2019-08-20..2020-07-16, assert 27 scenes, co-event 20200703->20200715
#   3 submit 26 jobs 'assam2020'
#   4 watch
#   5 download+crop grid 800x533 (lon 91.00-91.60, lat 26.20-26.60)
#   6 sanity (26 rasters; last coh_20200703_20200715; expect LOW rural coherence, bright villages)
#   7 CHIRPS rain -> rain_assam_{total,tail3}.csv  (expect big monsoon totals; tail3 at co likely
#     high-but-in-range — monsoon-regime WHEN data point)
#   8 GEE reference (Kerala recipe, dates above) -> 'assam2020_flood_S1' (gate: fraction+screenshot)
#   9 regrid -> assam2020_flood_ref.tif
#
# ── LOCAL RUNS (Claude) ──
#   within: --mode real --source data/coherence_assam --ref data/assam2020_flood_ref.tif
#           --rain data/rain_assam_tail3.csv --seeds 3 --outdir outputs_assam_rain
#   hub transfers: Kerala-2018 <-> Assam, cond (outputs_transfer_assam) + uncond
#           (outputs_transfer_assam_uncond), ensemble 5, epochs 20.
# After this event: corpus CLOSED at 5 events / 9 transfer directions -> title decision -> Phase-3 draft.
