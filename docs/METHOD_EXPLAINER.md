# Method explainer: how to present this project like an expert

This guide explains every method in the pipeline in plain language, with the one-line
version you can say out loud, the reasoning behind it, and the questions people are
likely to ask. Every method here is standard, transparent statistics: no black boxes.

## 1. The question in one sentence

"Which UK coastal sites have enough tide to make a tidal lagoon worthwhile, and how
sure can we be, given that the tide data itself is imperfect?"

## 2. Why tidal range is everything

A tidal lagoon is a walled-off basin. It traps water at high tide and releases it
through turbines at low tide (and the reverse). The energy available is roughly
(volume of water stored) x (height it falls through). Both grow with the tidal range R,
so **energy grows roughly with R squared**. A site with twice the range gives about four
times the energy. That is why we spend most of the effort getting R right.

**Say it:** "Energy scales with range squared, so a 1% error in range is about a 2%
error in energy. Our test on real tides shows 1.5-1.9, because turbines hit their
power limit on the biggest tides."

## 3. Harmonic analysis: turning noisy records into a clean tide

**What it is.** Tides are driven by the Moon and Sun, whose motions repeat at known
periods: M2 (main lunar, 12.42 h), S2 (main solar, 12.00 h), K1, O1 and others. The tide
at a place is a sum of sine waves at exactly those periods. Only each wave's size
(amplitude) and timing (phase) are unknown, and they differ from place to place.

**How we fit it.** Each sine wave with unknown amplitude and phase can be written as
a cos term plus a sin term with unknown weights. That makes the problem *linear*, so
ordinary least squares solves it in one step: find the weights that minimise the sum of
squared differences between the model and the measurements. We fit 20 constituents.

**Nodal correction.** The Moon's orbit wobbles on an 18.61-year cycle, which slowly
changes the size of the lunar constituents by a few percent. We correct for it so that
fits from different years are comparable, and we rebuild every station's tide with the
"nodal-mean" values so all stations are on the same footing.

**Why gaps don't need filling.** Least squares only uses the times where we have data.
Filling gaps with model values would just feed the model back into itself and make
the fit look more certain than it is.

**Likely question:** "Why not machine learning?" Answer: "The physics already tells
us the frequencies. Harmonic analysis has a handful of interpretable parameters per
station, and it extrapolates correctly to any future date. A black box would need far
more data and would not tell us anything we could check."

## 4. Data cleaning: robust statistics

**Flags.** The data provider (BODC) marks suspect values: M = improbable, N = null,
T = interpolated. We drop M and N, and keep T only for gaps up to one hour.

**Spikes.** We fit a first-pass tide, compute each reading's residual (measurement minus
model), and drop readings more than 4 robust standard deviations away.

*Why "robust":* an ordinary standard deviation is inflated by the very outliers we are
trying to catch. Instead we use the median absolute deviation (MAD): take the median of
the absolute distances from the median. For normal noise, 1.4826 x MAD equals the
standard deviation, but MAD barely moves when a few wild values are present.

**Flat lines.** Four or more identical readings in a row (an hour at 15-minute spacing)
mean a stuck sensor, so they are dropped.

**Clipped low waters.** A sensor that dries out at low tide records the lowest levels too
high. That shrinks the range, which biases energy low. The subtle point: if you fit the
whole record, least squares bends the curve to match the clipped data, and the clipping
hides itself. So we fit only the upper 85% of the readings (the part a drying sensor still
gets right) and check whether observed low waters sit above that fit's prediction.

**Result to quote:** "Across 41 gauges, low waters typically sit 0.08 m below the
extrapolated fit, because tide shapes aren't perfectly symmetric. Dover is the outlier at
+0.11 m, 3.6 robust standard deviations above the rest. Fixing it raises Dover's range by
0.6%. In estuaries like Avonmouth, extrapolation is off by 0.66 m, so the test is a prompt
to inspect, not proof."

## 5. Year triage: deciding which years to trust

A year enters the fit only if it is at least 40% usable, covers every month (so the
seasonal constituents Sa and Ssa can be estimated) and covers at least 20 of the 24
spring-neap cycles. Then two drift checks against the station's median year: mean sea
level within 0.3 m (otherwise the datum probably changed) and M2 amplitude within 5%.

**A detail worth mentioning:** the v2 plan asked for "25 complete spring-neap cycles" per
year, but a year only contains 24.7 of them (one cycle is 14.77 days), so that rule could
never pass. We used 20 of 24. Spotting that kind of thing is exactly what review is for.

## 6. Uncertainty: error bars from year-to-year scatter

Each kept year gives its own estimate of the mean range. The spread of those estimates
(standard deviation) is our error bar. We double the relative range error to get the
energy interval, which is conservative given the measured 1.5-1.9.

Stations with only one clean year get no error bar and are marked low confidence.
Mumbles, the gauge behind Swansea Bay, is one of them: its range rests on 39% of 2014.

**Say it:** "Most sites come out within plus or minus 2% on energy. So measurement noise is
not what limits this screening. Distance to the gauge and the model's physics are."

## 7. Gauge-to-site distance

A gauge measures the tide at one point. Tides change along a coast, especially in funnel-
shaped estuaries like the Severn. So:
- under 15 km: use the gauge directly
- 15-30 km: flag it; it needs a modelled range ratio to correct
- over 30 km: no estimate; the site needs its own tide survey

Result: 18 sites direct, 2 flagged (Cardiff, Solway Firth), 3 need a survey (Carmarthen
Bay, Rye Bay, The Wash).

## 8. The 0D lagoon model

"Zero-dimensional" means the lagoon is treated as one basin with one water level, not a
map. Every 2.5 minutes:
- head = sea level minus lagoon level
- flow through turbines from the orifice equation: Q = n x Cd x A x sqrt(2 g h)
- power = efficiency x density x g x Q x h, capped at the turbines' rated power
- the lagoon level changes by Q x time step / basin area

The plant holds water until the head reaches a start head, generates until it drops to a
stop head, then sluices to reset. Start and stop heads are chosen by searching a grid.

**Honest limitation:** v1 overestimates La Rance's measured output by 51%, and searching
heads on a coarse grid can move energy by up to 6% at low-range sites. The next step is
calibration against La Rance, and optimising heads per range band.

## 9. Comparing rankings: Kendall's tau

Kendall's tau compares two rankings: take every pair of sites and ask "do v1 and v2
agree on which of the two is bigger?" tau = (agreeing pairs - disagreeing pairs) / all
pairs. 1 means identical order, 0 means unrelated. We get 0.95: the cleaned data leaves
the order of sites almost unchanged.

## 10. Questions you may get, with answers

- **"So the cleaning didn't matter?"** It mattered for confidence, not for the answer. We
  now know which numbers rest on seven years of data and which on a few months, and that
  is what a decision-maker needs.
- **"What would you do with more time?"** Calibrate the model against La Rance, add the
  three missing Severn gauges, and replace the fixed basin area with a depth-based area
  curve.
- **"Why trust least squares on gappy data?"** Because each constituent has a known
  frequency: as long as the year covers all months and spring-neap cycles, the fit is well
  determined. Our tests confirm it recovers the right amplitudes with two months removed.
- **"What surprised you?"** That the biggest error isn't in the data, and that energy grows
  slower than range squared because turbines saturate.
