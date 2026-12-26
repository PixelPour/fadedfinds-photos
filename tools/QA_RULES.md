# FadedFinds photo QA — must pass before any listing goes up
1. Cut from the ORIGINAL photo (trace the real edge, smooth it). Knit runs straight into the tape; never cut along the tape shadow.
2. Run `ffcheck_orig.py original.jpg mask.npy` on the region that will be in the final crop: no garment cut off, no table left.
3. Run `ffcheck.py final.jpg` on every photo (front, back, tag, buttons, close-ups, pit, length): no bites/gaps, spikes or dark edge.
4. Zoom every flagged spot and every place the garment meets the tape, side by side with the original. Natural gaps (sleeve next to body, cuff next to hem, loose threads on damage photos) are fine.
5. Only then upload to Vinted, then Depop.

## Added 26 Dec 2026
- ffcheck PASS is not enough. Also run rough_edges.py and compare every measuring close-up side by side with the original.
- Close-ups: trace the edge by hand on a zoomed grid (smooth curve), never by colour alone. See fix26/trio.py and pits.py.
