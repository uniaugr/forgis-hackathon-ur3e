# Challenge 3: switchgear kitting, in one page

(Our summary of the organisers' brief. The originals are local only.)

## Task
Kit terminal blocks for a control cabinet, rejecting defective ones, from a camera-driven (ideally learned) policy.

- **Parts**: 20 DIN-rail terminal blocks per team: 10 blue, 8 black, 2 beige. 7 are defective (3 blue, 3 black,
  1 beige): e.g. missing clamp screw, cracked side, snapped rail foot. More blocks on request.
- **Layout**: source bin (all 20, jumbled; judges shuffle it), empty kit bin, empty reject bin.
- **Instruction**: five blocks by colour, e.g. "2 blue, 2 black, 1 beige". Two at the start; ask the judges for new
  ones in the demo.
- **A try succeeds when**: (1) exactly five blocks in the kit bin, colours match the instruction, and (2) every
  defective block the robot picked is in the reject bin.
- **Goals**: reasonable = a correct five-block kit with no defect in it. Stretch = a correct kit on a *new*
  instruction, and/or rejecting a defect never seen before.

## Demo (10 min, live, judged on a score sheet)
- Fully autonomous, unlimited tries, we may reset parts any time (clock keeps running).
- **Teleop or touching a part during a run disqualifies that run.**
- We may ask the judges to drop in one block with a new defect during a run.
- A good block in the reject bin is noted but doesn't fail the try if the kit is right.
- The judge decides what is defective and which colour a block is.

## Scoring areas
Demonstration (best result per instruction, tries / successes) · Run quality (smooth, fast, consistent, recovers
from mistakes) · **Pipeline** (NVIDIA tools feeding the policy: no learned policy = low score) · UI (start, stop,
monitor) · Creativity.

## Suggested pipeline (NVIDIA)
1. Collect demonstrations (teleop) → 2. Prepare data (Flora, Cosmos Curator) → 3. Augment (Cosmos Transfer) →
4. Simulate the cell (Isaac Sim) → 5. Train the policy (GR00T or Cosmos Policy) → 6. Refine with RL, optional
(Isaac Lab) → 7. Deploy on the cell, one script from new data to deployed policy.

## Resources
- CAD of two blocks (RS PRO 878-7496, Wieland WTN 4) in STEP/STL, for a sim twin or synthetic data.
- cell API docs: <https://cell-api.readthedocs.io> · repo: <https://github.com/corentinplumet/cell-api>
- Cell setup repo (Jetson, organisers): <https://github.com/ForgisX/Hackathon-NvidiaxForgis-December>
- NVIDIA Brev GPU credits: the captain redeems the coupon at brev.nvidia.com ("Billing" → "Redeem Code"), then
  invites teammates from the "Team" tab and shares SSH/Jupyter access to the instance.
