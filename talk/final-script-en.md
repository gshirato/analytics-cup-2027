# Three-minute script: Understanding successful passes using pose data

One paragraph per slide, labelled with the slide's heading. The research question is set on slide 2 and answered on slide 14; slides 3, 4 and 15 explain visual analytics, and each step says what the analyst does there. Record from `final-en.html`: the videos on slides 7, 9, 11 and 13 start when the slide opens and loop; on slide 15, each click adds the next part of the loop (nine clicks).

**1. Title.** Coaches often tell a receiving player to receive the ball facing forward. Pose data now shows how the body faces. In this talk, we check that advice with visual analytics.

**2. Research question.** Our question is: once we know where a player receives, how they move, and who is nearby, does the body tell us whether the next pass goes forward?

**3. Coaches know the game.** Coaches know the game, but an idea is hard to check clip by clip. Visual analytics splits the work. The coach asks questions and judges what matters. The computer counts every reception and runs the tests. Interactive charts sit between them, showing the coach evidence for or against an idea.

**4. The approach.** We follow Shneiderman's mantra: overview first, then zoom and filter, then details on demand. Charts can mislead, so we add verify, then pattern discovery.

**5. Step 1, overview.** First, the overview: across 20 matches, 24 percent of receptions near the opponent's goal led to a shot.

**6. Step 2, zoom and filter.** Then we filter: under pressure, or after a pass from behind, receivers pass forward less often.

**7. Step 3, details on demand: dots and pose.** Then we open one reception: the pose shows how the body was set.

**8. Step 3, details on demand: facing.** The advice looks right: without a pass from behind, receivers facing the opponent's goal played forward 31 percent; facing their own goal, 10.

**9. Step 4, verify: linked views.** To verify, we link the views. Selecting a goal-side opponent within 2 metres highlights the same receivers in every chart: most faced their own goal, and only 11 percent played forward.

**10. Step 4, verify: the test.** A test written in advance found facing did not reliably improve the prediction once position, movement, and opponents were known.

**11. Step 5, pattern discovery: seven movements.** Next, we grouped how players turn. Continuous turns played forward most often, 29 percent; delayed turns least, 9.

**12. Step 5, pattern discovery: same situations.** Allowing for the situation, continuous turns still played forward more often than delayed turns, but the turn type did not improve the prediction.

**13. Step 5, pattern discovery: similar scenes.** Three similar scenes: only the continuous turn plays forward.

**14. Conclusion: what pose data adds.** So, our answer: facing and turn type were associated with forward passes, but neither reliably improved the prediction. Pose data still measures the body and finds ways of receiving to review.

**15. Conclusion: the loop.** Every step followed one loop: a coach's question becomes a chart, the chart shows a pattern, and the pattern raises the next question. This loop works with any data, in any club, and helps teach analysis. The code is open. Thank you.
