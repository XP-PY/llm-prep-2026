# [KISS-ICP: In Defense of Point-to-Point ICP – Simple, Accurate, and Robust Registration If Done the Right Way](https://doi.org/10.1109/LRA.2023.3236571)

> **Brief:** KISS-ICP tracks the position and orientation of a laser scanner (LiDAR) from successive 3D scans. It predicts where the next scan should land, then uses **iterative closest point (ICP)** to align it with a local map. A simple point-to-point distance works well because the method uses past prediction errors to set the matching range and limits the influence of bad matches.

**Source:** Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Louis Wiesmann, Jens Behley, and Cyrill Stachniss, *IEEE Robotics and Automation Letters* 8(2), 1029–1036, 2023. Equation, figure, table, and page references follow the [eight-page author preprint](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/vizzo2023ral.pdf).

## Convenient Links

- [Paper PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/vizzo2023ral.pdf) · [Official implementation](https://github.com/PRBonn/kiss-icp) · [KITTI odometry evaluation](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)
- Background in this repo — [Modern Robotics, Chapter 3, Rigid-Body Motions](../../../Foundations/Books/Robotics/Modern_Robotics.md#chapter-3-rigid-body-motions)

## 1. How Can a Stationary Wall Reveal Sensor Motion?

A LiDAR measures points relative to its own moving coordinate frame. If a fixed wall is 5 m ahead in one scan and 4 m ahead in the next, moving the second scan forward by 1 m aligns the two wall readings. Assuming straight motion toward the wall, the sensor moved forward by 1 m. A single flat wall alone cannot tell us how far the sensor slid sideways along it.

**Registration** estimates the rigid transform that aligns overlapping point clouds. **Odometry** repeats this over time to recover the sensor trajectory. ICP alternates between two operations. Given a pose, find nearby point pairs. Given those pairs, find a rotation and translation that reduce their distances. Moving the scan can change its nearest neighbors, which is why ICP repeats both operations.

The first set of pairs matters. If a scan starts one parking space too far along a row of identical pillars, the nearest pillar may be the wrong one. ICP can then converge to a convincing but wrong alignment. KISS-ICP uses the motion between recent scans to start close enough for local matching to work.

![Four scan-to-map overlays from a car, a drone, a Segway, and a handheld Livox LiDAR](../../../../assets/KISS_ICP/KISS_ICP_platforms.png)

*Paper Figure 1, [p. 1](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/vizzo2023ral.pdf#page=1). Yellow shows the latest scan over the accumulated blue map. Compare the regular automotive scan lines at upper left with the Livox pattern at lower right. The same configuration works with visibly different sampling patterns. The overlays show local alignment qualitatively. The trajectory errors appear in Section 7 below.*

Why use plain point coordinates? The authors’ design principle is “keep it small and simple” (KISS). A point-to-plane objective needs a local surface normal, which can be unreliable on sparse returns or at a corner. Edge and plane detectors also introduce selection rules that can depend on the scanner. KISS-ICP keeps measured coordinates and spends its effort on **which pairs to trust**. It estimates motion online without training. A simultaneous localization and mapping (SLAM) system can use these poses as its odometry input. KISS-ICP itself does no loop closure, so revisiting a place does not trigger a correction of the earlier trajectory.

## 2. What Can We Predict Before Looking for Matches?

Three things carry over between scans. The last two poses predict motion. A local map of earlier points supplies the target. Statistics of past corrections set the matching distance. We will update all three at the end of the same scan.

**Running example.** All examples before the evaluation are illustrative. Track a stationary wall at world coordinate $x=10$ m. To isolate the arithmetic, let the axes coincide, fix the orientation, and estimate only translation along $x$. Scans start 0.10 s apart. The last two estimated sensor positions were 1.00 m and 1.20 m. We will follow one return from its acquisition time to its final position in the map.

### 2.1 Reuse the last motion in the sensor frame

Let $T_t=(R_t,\mathbf t_t)\in SE(3)$ map scan-$t$ coordinates into a fixed world frame $W$. For a point $p\in\mathbb R^3$ in metres, $T_t p=R_t p+\mathbf t_t$. Here $R_t\in SO(3)$ is a 3D rotation and $\mathbf t_t$ is the sensor origin in $W$. Products act on a point from right to left.

For equal scan intervals, the constant-velocity model reuses the last **relative** motion (paper Eq. 1). Write its rotation and translation as $R_d$ and $\mathbf d$.

$$
\begin{aligned}
T_{\mathrm{pred},t}&=T_{t-2}^{-1}T_{t-1}=(R_d,\mathbf d),\\
R_d&=R_{t-2}^{\top}R_{t-1},\\
\mathbf d&=R_{t-2}^{\top}(\mathbf t_{t-1}-\mathbf t_{t-2}),\\
\hat T_t&=T_{t-1}T_{\mathrm{pred},t}.
\end{aligned}
$$

The transpose expresses the world displacement in the earlier sensor axes. Right multiplication then repeats that motion in the latest axes. If the sensor now faces world $+y$, repeating a forward step moves it along $+y$, even if it used to face $+x$.

In the wall example the last step was $1.20-1.00=0.20$ m. Repeating it gives a **predicted scan-start position** of $1.40$ m. We still need to account for motion *during* this scan.

### 2.2 Put every return at the same reference time

A sweep takes time. Treating measurements made at different poses as simultaneous changes their relative spacing. A single rigid transform can move the entire distorted cloud, but cannot restore that spacing.

**Deskewing** expresses each raw return $p_i$ in the sensor frame at the start of the sweep. For a sweep of duration $\Delta t$ seconds, estimate linear and angular velocities (Eqs. 2–3), then use each return's acquisition time $u_i$ to get its corrected position $p_i^*$ (Eq. 4). Collect these points in the corrected scan $P^*$.

$$
\mathbf v_t=\frac{\mathbf d}{\Delta t},\qquad
\boldsymbol\omega_t=\frac{\operatorname{Log}(R_d)}{\Delta t},
\qquad
p_i^*=\operatorname{Exp}(u_i\boldsymbol\omega_t)p_i+u_i\mathbf v_t .
$$

$\operatorname{Log}$ converts a rotation to an axis-angle vector in radians. $\operatorname{Exp}$ converts it back. The velocities have units of m/s and rad/s. Here $u_i\in[0,\Delta t]$ denotes the time since the first return, called $s_i$ in Eq. 4. We reserve $s_i$ for a transformed source point below. Deskewing needs this timing information even though it needs no inertial measurement unit (IMU).

**Follow the return.** The inferred speed is $0.20/0.10=2$ m/s. A return 0.08 s into the sweep has measured $x=8.32$ m. The sensor has moved 0.16 m toward the wall since the sweep began, so its scan-start coordinate is $8.32+0.16=8.48$ m. A return at $u_i=0$ stays unchanged.

With the predicted pose, that wall point would land at $1.40+8.48=9.88$ m. The remaining 0.12 m gap is now a pose correction that ICP can estimate. This example assumes the within-sweep velocity is accurate even though the predicted starting position is slightly off. Abrupt motion during a sweep can leave residual distortion.

## 3. Which Points Enter ICP, and Where Does the Map Come From?

ICP looks up neighbors every iteration. The map, however, must preserve enough detail for future scans from new viewpoints. Two resolutions let the system spend fewer lookups per iteration while retaining more detail after convergence.

### 3.1 Downsample twice, preserving measured positions

A **voxel** is a cubic cell. For edge length $a$, the integer key of $(x,y,z)$ is $(\lfloor x/a\rfloor,\lfloor y/a\rfloor,\lfloor z/a\rfloor)$. For each single-scan pass, keep the **first** point inserted at each key. This preserves a measured location. Replacing it with the cell center could move a wall point off its surface.

Let $D_a$ denote that operation and $v$ the map voxel edge. Section III-B makes a denser merge cloud and then a sparser registration cloud.

$$
P_{\mathrm{merge}}^*=D_{\alpha v}(P^*),\qquad
\hat P^*=D_{\beta v}(P_{\mathrm{merge}}^*),\qquad
\hat P^*\subseteq P_{\mathrm{merge}}^*\subseteq P^* .
$$

**Illustrative slice of the wall.** The paper sets $v=0.01r_{\max}$, $\alpha=0.5$ and $\beta=1.5$. A maximum usable sensor range of $r_{\max}=100$ m therefore gives $v=1$ m. Hold $x=8.48$ m and $z=0.20$ m fixed. Process four points in the listed $y$ order and keep that order for the second pass.

| Stage | Cell edge | Input cell indices along $y$ | Retained $y$ coordinates (m) |
|---|---:|---|---|
| Deskewed scan | — | — | 0.12, 0.35, 0.65, 1.58 |
| Merge cloud | 0.50 m | 0, 0, 1, 3 | 0.12, 0.65, 1.58 |
| ICP source | 1.50 m | 0, 0, 1 | 0.12, 1.58 |

The return at $y=0.65$ m survives the fine grid, then shares a coarse cell with $y=0.12$ m. It contributes to the map **after** alignment without requiring a neighbor search in **every** ICP iteration.

### 3.2 Match against the map carried over from the previous scan

How can the sensor choose a local map before it knows its current pose? **The previous update already left a nearby map in memory.** KISS-ICP maintains it incrementally from registered scans. It never has to search an entire global map for the right region. After every successful update the system removes voxels outside $r_{\max}$ of the estimated sensor position. Nearby geometry from several passes remains available even if the immediately preceding scan missed it.

A hash table stores occupied voxel keys and their point lists. The key locates candidate cells, while actual point coordinates determine distance. Two points on opposite sides of a cell boundary can be very close, so a voxel key alone cannot decide a match. The target map stays fixed during registration.

For the sparse cloud, the predicted pose gives the initial world-frame sources (Eq. 11).

$$
S^{(0)}=\{s_i^{(0)}=\hat T_t p_i\mid p_i\in\hat P^*\}.
$$

Our predicted point $(9.88,0.12,0.20)$ and its map neighbor $(10.00,0.12,0.20)$ occupy different 1 m cells along $x$, yet their separation is only 0.12 m. Whether to accept that pair depends on how much error the motion model usually leaves.

## 4. How Far Apart Can a Plausible Pair Be?

A tight distance threshold can reject the wall before ICP has a chance to correct the pose. A loose one admits unrelated surfaces. KISS-ICP estimates a useful distance from **past discrepancies between prediction and registration**. High speed alone need not imply a large discrepancy. Steady high-speed motion can be easy to predict.

### 4.1 Convert a pose correction into metres

For a finished scan $i$, let $\Delta T_i=\hat T_i^{-1}T_i=(\Delta R_i,\Delta\mathbf t_i)$ be the correction expressed in the predicted sensor frame. It measures disagreement with ICP, so it is only a proxy for prediction error. A bad registration can also produce a large correction.

![A rotation moves the endpoint of a range vector along a chord, then a translation moves it again](../../../../assets/KISS_ICP/KISS_ICP_displacement.png)

*Paper Figure 2, [p. 5](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/vizzo2023ral.pdf#page=5). Start at the lower-right point $p$. The curved arrow rotates the range vector and the short straight arrow translates the rotated point. The straight-line displacement due to rotation is the chord joining the two positions. Adding its maximum length to the translation length gives a conservative bound.*

Drop the scan index for clarity. A rotational discrepancy of $\theta$ moves a point at perpendicular distance $r_\perp$ from its rotation axis by $2r_\perp\sin(\theta/2)$. Bisecting the isosceles triangle gives two right triangles with that half-angle. Since $r_\perp\le r_{\max}$, one common range suffices for all points (Eqs. 5–8).

$$
\begin{aligned}
\theta &= \arccos\left(\frac{\operatorname{tr}(\Delta R)-1}{2}\right),\\
\delta(\Delta T)&=\underbrace{2r_{\max}\sin(\theta/2)}_{\text{rotation bound}}
                 +\underbrace{\lVert\Delta\mathbf t\rVert_2}_{\text{translation}},\\
\lVert\Delta R p+\Delta\mathbf t-p\rVert_2
&\le \lVert\Delta R p-p\rVert_2+\lVert\Delta\mathbf t\rVert_2
\le \delta(\Delta T).
\end{aligned}
$$

**Illustrative turn.** With $r_{\max}=100$ m, a $0.1^\circ$ heading discrepancy contributes up to $200\sin(0.05^\circ)\approx0.175$ m. Adding a 0.12 m translation gives a bound of 0.295 m. A point on the rotation axis has zero rotational displacement, and the two shifts can partly cancel. The bound deliberately ignores those details. The authors report that using individual ranges instead tripled runtime without changing their results (p. 5).

### 4.2 Use only completed scans to set the next threshold

Scan $t$ needs a threshold *before* its own correction exists. The paper takes the root mean square (RMS) of selected earlier bounds, then multiplies by three (Eqs. 9–10).

$$
\begin{aligned}
M_t &= \{i\mid i<t,\ \delta(\Delta T_i)>\delta_{\min}\},\\
\sigma_t &= \sqrt{\frac{1}{\lvert M_t\rvert}
                 \sum_{i\in M_t}\delta(\Delta T_i)^2},\qquad
\tau_t=3\sigma_t .
\end{aligned}
$$

For an empty history, use the initial gate $\tau_0=2$ m. Otherwise, a count $n$ and sum of squares $A$ suffice to compute $\sigma_t=\sqrt{A/n}$. The equations accumulate all qualifying scans in the run. A long stop leaves the statistics unchanged because corrections of **0.10 m or less** are skipped. Including many zeros would shrink the gate just before motion resumes.

**Wall example, before matching.** Suppose earlier bounds were 0.30, 0.10, 0.00, and 0.30 m. Only the two 0.30 m values qualify. Then $n=2$, $A=0.18$ m², $\sigma_t=0.30$ m, and $\tau_t=0.90$ m.

| Nearest-neighbor distance | Decision this iteration | Reason |
|---:|---|---|
| 0.12 m | Keep | The wall can contribute a correction. |
| 0.80 m | Keep | An unrelated surface can still pass. |
| 0.90 m | Reject | The paper requires a distance strictly below the gate. |

The RMS uses no subtraction of a sample mean. The paper's three-sigma rule is a practical scale choice. Nonnegative displacement bounds, thresholded history, and potentially wrong neighbors give no guarantee that a fixed percentage of accepted pairs is correct.

## 5. How Does ICP Correct the Pose Without Following Every Match?

The gate decides which pairs may participate. A second decision determines how strongly a retained pair can move the pose. This matters for the 0.80 m candidate above.

### 5.1 Compute one shared rigid correction

At iteration $j$, pair each current source $s$ with its nearest map point $q$ and keep pairs with $\lVert s-q\rVert_2<\tau_t$ in $C_j$. Hold these pairs fixed while estimating a **single** rigid correction for the whole scan. Write $D_j$ for the paper's $\Delta T_{\mathrm{est},j}$. For a candidate transform $D$, the residual magnitude is $e=\lVert Ds-q\rVert_2$ (Eqs. 12–13).

$$
\begin{aligned}
D_j &= \underset{D\in SE(3)}{\arg\min}
       \sum_{(s,q)\in C_j}\rho(\lVert Ds-q\rVert_2),\\
\rho(e)&=\frac{e^2/2}{\kappa_t+e^2},\qquad
\kappa_t=\frac{\sigma_t}{3}.
\end{aligned}
$$

This is the **Geman–McClure** loss as printed in Eq. 13. When $e^2$ is small compared with $\kappa_t$, the loss behaves like $e^2/(2\kappa_t)$. As $e$ grows, the loss approaches $1/2$ and its slope approaches zero. A large mismatch therefore has diminishing influence on the update. The same history controls two operations, a hard cutoff at $\tau_t=3\sigma_t$ and a smooth loss scale $\kappa_t=\sigma_t/3$.

**What if an extra pair slips through?** Temporarily add a third pair to the wall example. Two pairs ask for a shift of $+0.12$ m each and one asks for $+0.80$ m. All pass the 0.90 m gate. Restrict $D$ to a scalar shift $d$ with fixed correspondences. Least squares chooses their mean, $(0.12+0.12+0.80)/3\approx0.347$ m.

| Candidate shift $d$ | Sum of squared residuals (m²) | Sum of robust losses with $\kappa_t=0.10$ |
|---|---:|---:|
| 0.120 m | 0.4624 | **0.4111** |
| 0.347 m (rounded mean) | **0.3083** | 0.6757 |

*Illustrative calculation using unrounded shifts. Compare the two rows within each column. At 0.120 m only the extra pair has a residual, so the robust cost is $\rho(0.68)$. The comparison establishes which of these two candidates each objective prefers. The exact robust optimum may lie between them.*

### 5.2 Move the source, recompute neighbors, then compose the result

Apply the estimated correction to every source point (Eq. 14). Refresh the pairs at the new locations and repeat. The paper stops when the incremental correction is smaller than $\gamma$ and specifies no fixed iteration cap. A small final step indicates local convergence, which can still occur at a wrong alignment.

$$
s\leftarrow D_j s,\qquad
D_{\mathrm{ICP}}=D_k\cdots D_2D_1,\qquad
T_t=D_{\mathrm{ICP}}\hat T_t .
$$

After $k$ iterations the latest correction appears on the left. All these updates act on world-frame points. To measure how much the prediction missed **in the predicted local frame**, change coordinates (Eq. 15).

$$
\Delta T_t=\hat T_t^{-1}D_{\mathrm{ICP}}\hat T_t
           =\hat T_t^{-1}T_t .
$$

For example, if the predicted sensor frame is yawed $90^\circ$ counterclockwise around world $z$, a pure world $+y$ correction corresponds to local $+x$. The two matrices describe the same correction in different frames. Using a world-frame rotation directly in the local displacement bound would also use the wrong origin.

### 5.3 Finish the wall example and prepare the next scan

Return to the two clean wall pairs. With the other degrees of freedom fixed, both agree on $+0.12$ m. Applying that shift moves the wall from 9.88 to 10.00 m. Matching again gives zero further correction. The last step is zero, yet the **total** correction for this sweep is 0.12 m.

The corrected position is $1.40+0.12=1.52$ m. Use it to insert the denser cloud $T_t P_{\mathrm{merge}}^*$ into the map, including the point at $y=0.65$ m that ICP skipped. Assume the wall cells have room for all three points. Remove voxels beyond the usable range.

With zero rotation, $\delta=0.12$ m exceeds the 0.10 m history threshold. Increment $n$ and add $0.12^2$ to $A$. The new gate is $3\sqrt{0.1944/3}\approx0.764$ m.

| State | Before this scan | Ready for the next scan |
|---|---|---|
| Last two positions | 1.00, 1.20 m | 1.20, 1.52 m |
| Local wall points | Earlier returns | Earlier returns plus 3 new points |
| Correction history | $n=2$, $A=0.18$ m² | $n=3$, $A=0.1944$ m² |
| Matching distance | 0.90 m | 0.764 m |

The next predicted position is $1.52+(1.52-1.20)=1.84$ m. A 0.80 m pair that passed this frame would now be rejected. The 0.12 m correction qualified for storage but pulled the RMS down because it was smaller than the previous 0.30 m scale.

This also explains a limitation. A sudden turn may require a wider gate immediately, but its correction can only change **future** gates. If the current match fails, the history cannot retroactively fix it.

## 6. Which Settings Stay Fixed as the Robot Moves?

The authors use one configuration across experiments. A fixed rule can still produce different distances. For example, changing the usable sensor range changes all three voxel sizes, while the sequence of pose corrections changes the gate online.

| Parameter | Paper value | What the system does with it |
|---|---:|---|
| Initial gate $\tau_0$ | 2 m | Allows matching before usable correction statistics exist. |
| Minimum deviation $\delta_{\min}$ | 0.1 m | Admits a completed scan to the history only above this bound. |
| Capacity $N_{\max}$ | 20 points | Stops inserting points into a full map voxel. |
| Map edge $v$ | $0.01r_{\max}$ | Sets the grid spacing in the local map. |
| Merge factor $\alpha$ | 0.5 | Keeps one return per $\alpha v$ cell in the first pass. |
| Registration factor $\beta$ | 1.5 | Keeps one return per $\beta v$ cell in the second pass. |
| Convergence criterion $\gamma$ | $10^{-4}$ | Stops ICP when the latest correction is sufficiently small. |

*Paper Table I, p. 6. All seven parameters, with their roles paraphrased. The paper treats $r_{\max}$ as the usable sensor range and allows adjustment for the environment. Section III-E does not specify the exact norm for combining rotation and translation at termination.*

The one-point limit applies separately to each pass on a **single scan**. A **map** cell can accumulate points over multiple sweeps. If it already contains 19 points and two arrive, it takes the first and skips the second. A later range-based removal deletes the cell, even if it was full.

**Cold start.** The paper specifies the initial gate but leaves the first two poses implicit. One consistent way to start a new, independent run is to clear the map and statistics, choose the first scan as the world origin, and seed the map with its merge cloud. Use identity motion until two poses exist, then reuse the last relative step. This is an illustrative initialization, separate from the paper's measured results. Clearing history at every scan would defeat the adaptive threshold.

## 7. Which Claims Do the Experiments Support?

The evaluation separates three questions. How accurate is the odometry on already corrected scans? How well do the same settings transfer? Which components help on their own?

The main metric is **average relative translation error**. The [KITTI protocol](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) compares estimated and reference relative motion over trajectory segments of 100 to 800 m. Translation error is normalized by segment length and expressed as a percentage. For scale, a segment error of 0.61 m over 100 m gives 0.61%. A benchmark average of 0.61% does not predict a particular trip's endpoint error. Lower is better for all errors below.

### 7.1 How competitive is the alignment itself?

KITTI Odometry supplies motion-compensated scans. The authors disable deskewing for both KISS-ICP and CT-ICP here. The labels *training* and *test* identify the benchmark splits. KISS-ICP fits no network on the training split.

| Method | Group in paper | 00–10 (%) | 11–21 (%) |
|---|---|---:|---:|
| SuMa++ | SLAM | 0.70 | 1.06 |
| MULLS | SLAM | 0.52 | — |
| CT-ICP | SLAM | 0.53 | **0.59** |
| IMLS-SLAM | Odometry | 0.55 | 0.69 |
| MULLS | Odometry | 0.55 | 0.65 |
| F-LOAM | Odometry | 0.84 | 1.87 |
| SuMa | Odometry | 0.80 | 1.39 |
| **KISS-ICP** | Odometry | **0.50** | **0.61** |

*Paper Table II, p. 6. KITTI Odometry, all rows. A dash indicates an unreported result. The two MULLS entries refer to different system configurations.*

On the held-out split, KISS-ICP has the lowest error among the listed odometry systems and trails CT-ICP by 0.02 percentage points. CT-ICP includes loop closure in this comparison. These scores compare complete pipelines, so they cannot isolate the effect of changing only the ICP distance metric.

### 7.2 Does the same configuration transfer?

On MulRan the authors average three runs per route. The table pairs short-range consistency with **absolute trajectory error (ATE)**, which measures position disagreement along the estimated trajectory in metres. Comparing both reveals when good local alignment still leaves substantial global drift.

| Route | KISS-ICP | MULLS | SuMa | F-LOAM |
|---|---:|---:|---:|---:|
| KAIST | **2.28 / 17.40** | 2.94 / 37.24 | 5.59 / 43.61 | 3.43 / 46.17 |
| DCC | **2.34 / 15.16** | 2.96 / 38.35 | 5.20 / 36.22 | 3.83 / 42.70 |
| Riverside | **2.89 / 49.02** | 5.42 / 91.16 | 13.86 / 227.24 | 5.47 / 138.09 |
| Sejong* | **4.69 / 1369.54** | 5.93 / 2151.00 | — | 7.87 / 3448.97 |

*Paper Table III, p. 7, reorganized by route. Each entry is relative translation error (%) / translational ATE (m). Only translation columns are shown. The asterisk follows the source. SuMa has no reported Sejong result. CT-ICP lacked MulRan support in this study.*

KISS-ICP has the lowest reported translation errors on all four routes. Sejong also shows why ranking alone can mislead. The lowest ATE there still exceeds a kilometre.

| Method | Newer College short | Newer College long | NCLT 2012-01-8 |
|---|---:|---:|---:|
| MULLS | 0.82 | 1.23 | — |
| F-LOAM | 2.02 | Failed | — |
| CT-ICP | **0.48** | **0.58** | **1.17** |
| KISS-ICP | 0.51 | 0.96 | 1.27 |

*Paper Table IV, p. 7. Relative translation error (%) for handheld Newer College and Segway NCLT. A reported failure differs from a missing score.*

On Newer College, the gap to CT-ICP grows from 0.03 to 0.38 percentage points on the longer run. The authors suggest loop closure as an explanation, but do not isolate it experimentally. They also flag GPS reference errors and missing frames on NCLT. The CT-ICP number there comes from the original CT-ICP paper because they could not reproduce it.

### 7.3 Does deskewing need an IMU?

The already compensated scans in Table II would hide much of the effect of deskewing. The authors therefore return to raw KITTI sweeps corresponding to the public training sequences. The last two rows change the velocity source while keeping the compensation strategy the same.

| Method on KITTI raw | Translation error (%) | Processing rate (Hz) |
|---|---:|---:|
| MULLS | 1.41 | 12 |
| IMLS-SLAM | 0.71 | 1 |
| CT-ICP | 0.55 | 15 |
| KISS-ICP without deskewing | 0.91 | 51 |
| KISS-ICP with IMU deskewing | 0.51 | 38 |
| **KISS-ICP with constant-velocity deskewing** | **0.49** | **38** |

*Paper Table V, p. 7. All methods, selected columns. The processing rate counts scans per second on the reported setup.*

Deskewing with the last relative motion reduces error from 0.91% to 0.49%, about **46% relative**, while the rate drops from 51 to 38 Hz. The IMU variant reaches 0.51% at the same rate. This supports the simpler velocity estimate on these drives. Sharp changes within a sweep remain a reason to test the assumption on another platform.

### 7.4 How much does each outlier control help?

Keeping the robust kernel enabled, the authors compare four fixed gates against the adaptive one. Sequences 00 and 04 have the highest and lowest average acceleration among the evaluated KITTI sequences.

| KITTI sequence | 0.3 m | 0.5 m | 1.0 m | 2.0 m | Adaptive |
|---|---:|---:|---:|---:|---:|
| 00 | 0.54 | **0.51** | 0.53 | 0.55 | **0.51** |
| 04 | 0.39 | 0.41 | 0.37 | 0.39 | **0.36** |
| 00–10 average | 0.53 | 0.51 | 0.51 | 0.53 | **0.50** |

*Paper Table VI, p. 7. Relative translation error (%). Bold marks the best result in each row, including ties.*

The best fixed distance changes from 0.5 m on sequence 00 to 1.0 m on 04. The adaptive gate matches or beats both without choosing a threshold per sequence. Its mean advantage over the best fixed choices is just **0.01 percentage points**. Avoiding repeated tuning is the stronger argument.

The separate **kernel ablation** in Section IV-D reports 0.67% average translation error without the robust kernel, compared with 0.50% for the full configuration. This supports the distinction in Section 5. A pair can pass the distance test and still pull the estimate in the wrong direction.

## 8. What Should You Remember?

The useful quantity in KISS-ICP is **the motion left unexplained by prediction**. In the wall example the sensor advanced 0.32 m between scan starts. The model already accounted for 0.20 m, so ICP needed to recover only 0.12 m. That correction both placed the denser scan into the map and changed the next matching threshold.

This approach works when nearby scans overlap, scene geometry constrains motion, and a short motion extrapolation gets close enough to find useful pairs. Repeated structures can support a wrong alignment, a single plane can leave motion along it ambiguous, and abrupt within-scan motion can bend the cloud. Even a good local fit can leave accumulated trajectory drift. A larger SLAM system can address that drift by recognizing places it has seen before and adjusting the trajectory globally.
