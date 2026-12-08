# Learning and evaluation objective: electrical_delta_v1

Training and evaluation now share `placement_objectives.electrical_quality`.
Lower final cost is better. Valid geometry is required for selection/export.

| Term | Nominal weight | Normalization |
| --- | --- | --- |
| Functional grouping | 65% | Sum of functional penalties divided by total relationship weight |
| Pad connection length | 15% | Weighted pad length divided by full-graph pad weight and board diagonal |
| Annotated switching-group area | 10% | Bounding-box area divided by board area |
| Connection crossings | 5% | Count divided by full-graph edge-pair count |
| Input/output association | 5% | Fraction of placed classified parts nearer the opposite connector group |

Missing objective categories are excluded and remaining weights renormalized.
Feedback/control relationships still require correct inference; these terms do
not establish routability or electrical sign-off. Thresholds and weights are
experimental and should be compared against a baseline over multiple seeds.

Training reward is `-10 * (current_cost - previous_cost)`, plus geometry penalties
and a one-time completion bonus. For a valid episode without invalid action
indices, total reward is exactly `1 - 10 * final_cost`. Existing connections are
not charged repeatedly on later steps. Invalid geometry costs 5 on the affected
step; an invalid complete layout costs another 5; valid completion earns 1.
Unavailable action indices retain the existing fallback behavior but incur 0.1.

These are dimensionless, fixed-scale rewards (not a running VecNormalize wrapper);
no reward-normalization statistics need saving/restoring. Geometry penalties are
on the same order as whole-episode quality returns. PPO gamma is 1 for the finite
placement episode, aligning undiscounted delta rewards with the final objective.
Entropy coefficient is reduced from 0.01 to 0.001; this does not guarantee that
20k steps suffice for learning. Advantage normalization remains SB3's default.

The 20k evaluator includes one greedy baseline plus the requested PPO attempts.
It selects the valid layout with minimum explicit electrical cost, independent of
accumulated reward. Summary records include every term and contribution, and
whether the selected method was greedy or PPO. The ordinary full-run evaluator
uses the same selection rule and writes `evaluation.json` before repair/polish.
Never present a selected greedy or repaired layout as a pure PPO result.

Recent electrical cost and episode reward are printed during training. Model
files include the objective version; loading an old model produces a warning.
Old rewards/curves are not directly comparable. Start a fresh 20k experiment to
test learning under this objective. Existing models and PCBs are preserved.

The 20k runner retains its 30-minute total limit, checkpointing and bounded repair.
