# Understanding successful passes using pose data

**Applying a visual analytics approach to SkillCorner Dynamic Events and body-pose data (A-League 2024/25).**

Event data shows what happened next, tracking where the ball was received, and pose how the body was set. Research question: once position, movement, the received pass and nearby players are known, does the receiver's body (facing and movement) tell us more about whether the next pass goes forward? We test the advice "receive facing forward" through five visual analytics steps.

We use two outcomes: whether the team's possession led to a shot (`lead_to_shot`, step 1), and whether the receiver's next pass went **forward**, within 45° of the attacking direction (steps 2–5).

![Tracking dots and pose skeletons of the same reception](analysis/reception-orientation/figures/progression-clip-en.gif)

## Five steps

**1. Overview.** Across 20 matches (12,709 receptions with a location), receptions in the attacking third were followed by a shot in 693 of 2,855 cases (24%), against 25 of 3,637 (0.7%) in the defensive third.

**2. Zoom and filter.** Receivers played forward less often under more pressure: 1,132 of 4,176 (27%) with no pressure, 9 of 243 (4%) under very high pressure. After a forward pass from a teammate behind, 275 of 2,853 (10%) went forward, against 670 of 2,379 (28%) when the pass came from ahead.

**3. Details on demand.** In the two matches with pose data, body facing is the angle between the chest direction (perpendicular to the shoulder line) and the direction to the opponent goal, as the median over the 0.3 s before the reception. After passes not from behind, receivers facing the opponent goal (under 60°) played forward in 165 of 530 cases (31%), against 11 of 109 (10%) when facing their own goal (over 120°). After a pass from behind: 21 of 110 (19%) against 13 of 119 (11%).

**4. Verify.** Among receptions whose nearest opponent was goal-side, those with that opponent under 2 m away mostly faced their own goal (median 141°), and 6 of 54 (11%) played forward, against 287 of 1,154 (25%) for all of them.

![Linked views of opponent distance, body facing and forward passes](analysis/reception-orientation/figures/coordinated-views-en.gif)

The test was fixed earlier: `PROTOCOL.md` was written and hashed in `LOCK.json` on 19 November 2026, before body facing was related to any outcome; steps 3 and 4 were drawn afterwards. A baseline model used receiver position, speed and movement direction, the received pass, the nearest opponent, teammates ahead and phase of play. Adding body facing changed held-out log loss (lower is better) from 0.4878 to 0.4848 on 1,362 receptions: a difference of −0.0030, 95% interval −0.0080 to +0.0022, with two of four held-out halves improved. Body facing **did not reliably improve** the prediction of a forward pass. Of seven sensitivity checks, one (forward within 60°) met all three criteria.

**5. Pattern discovery.** Seven movement groups from earlier work, learned from pose and head motion from 1 s before to 2 s after the reception, cover 684 of the 1,362 receptions. Continuous turns had the highest share of forward passes, 46 of 157 (29%); delayed turns the lowest, 4 of 46 (9%). With the baseline features held, shares were 28% and 12%: a 16-point gap, 95% interval 4 to 26, for a pair picked after seeing the shares. Exploratory, after the lock: adding the group did not improve held-out log loss. Including the two seconds after the reception, the groups describe movement, not a prediction.

## What pose data adds

- **Measure** how the body is set, which dots cannot show.
- **Find patterns**: ways of receiving, grouped from movement, for coaches to review.
- **Test advice**: facing forward and continuous turns went with forward passes, but neither reliably improved the prediction beyond the baseline (turn type: exploratory).

## Open-source potential

The approach is a conceptual framework: a coach's question becomes a chart, the chart shows a pattern, and the pattern gives the next question. It applies to other data and clubs, and can teach analysis. Reusable code in `analysis/reception-orientation/`:

- `reception_frames.py`: streams the 3 GB pose files, keeping only frames around each event.
- `features.py`: chest direction and facing angle from shoulder joints, with tests.
- `coordinated.py`: linked views as an animation, for talks and reports.
- `model.py`: held-out comparison with block bootstrap.
- `PROTOCOL.md`, `LOCK.json` (in Japanese): a template for writing the test down first.

`talk/` holds the talk deck and script. A second pre-specified test, `analysis/squaring-up/`, compared ball carriers squared up to the nearest defender with half-turned ones on their last action (completed pass, shot or foul won): adjusted difference +0.2 percentage points (95% interval −7.8 to +7.9).

## Reproduce

Requirements: Python 3.12, [Rye](https://rye.astral.sh/).

```sh
rye sync
rye run python download.py     # 20 matches' event files, about 90 MB
rye run python reproduce.py    # tests, numbers and figures
```

To rebuild the pose tables, report figures and clips from raw data (1.3 GB; needs `unzip` and `ffmpeg`):

```sh
rye run python download.py --pose
rye run python reproduce.py --full
```

## Method notes

- **Model.** Standardised L2 logistic regression, C = 1, no tuning; held-out log loss across match halves and matches.
- **Uncertainty.** Block bootstrap over match, half and five-minute block, 2,000 repeats, fixed seeds.
- **Exploration is labelled.** Only the step 4 model and the squaring-up comparison are pre-specified tests; everything else is exploratory.

## Data, prior work and licence

Only SkillCorner open data is used: [match metadata and Dynamic Events](https://github.com/SkillCorner/opendata) for 20 matches at commit `4340d27`, and [body pose, with player positions](https://huggingface.co/datasets/SkillCorner/opendata-bodypose) for Brisbane Roar v Perth Glory and Sydney FC v Adelaide United.

New for this competition: the protocols, the extraction, overview and comparison code, tests, figures, clips and the talk. Earlier work, disclosed: a pose viewer and the seven receiver movement groups from September 2026; `public/data/` holds only that work's outputs: group labels and layout, candidate contact times, and recorded pose, head and ball samples for 35 example plays.

Limits: pose data for two matches, one league, no independent validation, observational comparisons.

Code and documents: [MIT](LICENSE.md). Source data: [SkillCorner MIT notice](LICENSE-SkillCorner.txt).
