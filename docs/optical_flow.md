# Optical Flow, Warping, and Occlusion Handling

## Coordinate & Sign Conventions

FrameMorph separates **forward pixel displacement** (`F_{0->1}`) from **backward sampling displacement** (`F_{t->0}`):

- Forward flow `F_{0->1}(x, y) = (dx, dy)` maps a pixel `(x, y)` in frame A (`t=0`) to `(x + dx, y + dy)` in frame B (`t=1`).
- Backward warping onto an intermediate target grid at time `t` requires target-anchored flow `F_{t->0}(x_t, y_t)` pointing *back* to frame A:

```text
I_warped(x_t, y_t) = bilinear_sample(I_A, x_t + F_{t->0,x}(x_t, y_t), y_t + F_{t->0,y}(x_t, y_t))
```

Passing forward flow `F_{0->1}` directly to backward warping without coordinate reversal introduces object-shift inversions. FrameMorph projects target-anchored flows `F_{t->0}` and `F_{t->1}` via forward bilinear splatting (`forward_splat`) with symmetric fallback in splat holes.

## Occlusion & Disocclusion Analysis

Disoccluded regions appear in one boundary frame and are occluded in the other. FrameMorph estimates occlusion masks using forward-backward consistency:

```text
err_FB(x) = || F_{0->1}(x) + F_{1->0}(x + F_{0->1}(x)) ||_2
```

Pixels exceeding `fb_consistency_threshold` or exhibiting strong spatial flow gradients (motion boundaries) receive reduced directional confidence. Confidence-weighted fusion relies on the unoccluded boundary view when one direction is consistent, and falls back to linear blending where neither direction is reliable. Intermediate frames and disoccluded regions are motion-based estimates rather than guaranteed reconstructions of unseen background geometry.
