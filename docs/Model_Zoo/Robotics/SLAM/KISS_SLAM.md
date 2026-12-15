# [KISS-SLAM: A Simple, Robust, and Accurate 3D LiDAR SLAM System With Enhanced Generalization Capabilities](https://doi.org/10.1109/IROS60139.2025.11246613)

> **Brief** — KISS-SLAM turns [KISS-ICP](./KISS_ICP.md) odometry into a 3D LiDAR system for **simultaneous localization and mapping (SLAM)**. It saves short stretches of a route as local maps and requires no training. When two stretches cover the same place, their geometry supplies a new measurement of how far apart they should be. The system uses that measurement to correct drift across the route, then refines the scan poses within each stretch.

**Source** — Tiziano Guadagnino, Benedikt Mersch, Saurabh Gupta, Ignacio Vizzo, Giorgio Grisetti, and Cyrill Stachniss, *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2025, pp. 5363–5370. Page numbers below refer to the [nine-page author PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kiss2025iros.pdf). Figures are cropped from that PDF. Code references use the authors’ `IROS25` tag (p. 9).

## Convenient Links

- [Paper PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kiss2025iros.pdf) · [Paper implementation](https://github.com/PRBonn/kiss-slam/tree/IROS25) · [Current project](https://github.com/PRBonn/kiss-slam)
- Background in this repo — [KISS-ICP](./KISS_ICP.md) · [Modern Robotics, Chapter 3, Rigid-Body Motions](../../../Foundations/Books/Robotics/Modern_Robotics.md#chapter-3-rigid-body-motions)
- Jump to [the two maps](#3-what-does-a-local-map-remember) · [loop detection](#4-when-do-two-maps-describe-the-same-place) · [the two optimizations](#5-how-does-one-loop-correct-many-poses) · [experiments](#6-what-do-the-experiments-show)

## 1. Why Can a Good Local Alignment Leave a Bad Map?

A robot walks around a building and passes the same doorway twice. On both visits the latest scan fits the nearby walls. Yet the reconstructed map shows two doorways 80 cm apart. How can both fits look good?

**Odometry** estimates motion from one time to the next. The nearby points used to check a new scan were themselves placed using earlier estimates. If those estimates drift together, the scan and its neighbors still agree. They give little evidence that the whole group has moved away from its correct position. A second observation of the doorway, separated by a long trip, can expose the discrepancy.

![Avia and Ouster trajectories around a roundabout, with two distant visits to the same junction highlighted](../../../../assets/KISS_SLAM/KISS_SLAM_trajectory.png)

*Paper Figure 1, [p. 1](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kiss2025iros.pdf#page=1). The upper-left insets show different LiDAR sampling patterns. Blue and red trace separate estimates from Avia and Ouster with the same parameters over more than 9 km. The lower-left inset shows two visits within the Avia run. The agreement between scanners illustrates transfer across sensors. The two visits within one run supply a loop closure.*

Fusing inertial or satellite data can help constrain drift, but adds calibration and timing requirements. KISS-SLAM asks how far geometric matching alone can go. Its “Keep It Small and Simple” design uses the same LiDAR measurements at two scales. A scan aligns to nearby geometry for motion estimation. A completed local map aligns to an older local map to check the accumulated motion.

![The KISS-SLAM pipeline from a scan through local mapping and loop validation to a pose graph and occupancy map](../../../../assets/KISS_SLAM/KISS_SLAM_pipeline.png)

*Paper Figure 2, [p. 4](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kiss2025iros.pdf#page=4). Follow the upper row from left to right for each scan. The distance test determines when a local map is complete. Follow the right branch down and back to the left for a possible revisit. Only a verified match adds the blue edge. The black edges already record motion between consecutive maps.*

**In the running example**, Sections 2–5 follow a quadruped around a block. The numbers are illustrative. We keep the map axes parallel and work in metres, often showing only the $x$ coordinate. The actual system estimates three translations and three rotations. A map origin, the robot and a fixed point on a wall can all have different coordinates at the same instant.

## 2. How Does One Scan Enter the Map?

Registration estimates the rotation and translation that align overlapping points. The first question is where to place the new scan relative to the current local map. The [KISS-ICP note](./KISS_ICP.md) covers the adaptive matching distance and robust weighting. Here we need the pose and the points it hands to the mapper.

### 2.1 Start close enough to find useful neighbors

A LiDAR (laser scanner) collects returns at different times during a sweep. **Deskewing** expresses them at a common reference time so that motion during acquisition does not bend a wall. **Voxel downsampling** retains representative measurements from small 3D cells to reduce the number of neighbor searches. Call the resulting source points $\mathcal S$.

Let $L_t$ map scan-$t$ coordinates into the active local frame. We use $L_t$ for the paper’s odometry pose $T_t$ to distinguish it from a global keypose. A rigid pose $L=(R,\mathbf t)\in SE(3)$ acts on a 3D point as $L\mathbf s=R\mathbf s+\mathbf t$. Products act from right to left.

For equal scan intervals, repeat the last relative motion to predict the next pose (paper Eq. 1).

$$
\Delta T_t=L_{t-2}^{-1}L_{t-1},
\qquad
\widehat L_t=L_{t-1}\Delta T_t.
$$

The last two positions were 9.50 and 10.00 m. Repeating the 0.50 m step predicts 10.50 m. A good initial guess matters because the nearest doorpost in a corridor with repeated features could belong to the wrong door.

### 2.2 Correct the prediction with the observed wall

**Iterative closest point (ICP)** places the source using the current guess and looks up nearby map points $\mathbf q$. For the current set of pairs $\mathcal C$, the point-to-point objective in Eqs. 2–4 is

$$
\begin{aligned}
\mathbf r(L)&=L\mathbf s-\mathbf q,\\
\chi(L)&=\sum_{(\mathbf s,\mathbf q)\in\mathcal C}\lVert L\mathbf s-\mathbf q\rVert_2^2,\\
\delta^*&=\arg\min_{\delta\in\mathbb R^6}\chi(L\boxplus\delta).
\end{aligned}
$$

Each residual is a 3D offset in metres. All pairs share one pose correction. The operator $\boxplus$ applies the six translation and rotation increments as a rigid motion. After updating $L$, ICP finds neighbors again because moving the cloud can change the closest point. The paper gives this least-squares summary of the front end.

A post at local $x=12.00$ m appears 1.60 m ahead. The predicted return lands at $10.50+1.60=12.10$ m. Its residual is $+0.10$ m. With fixed orientation and agreement from the other pairs, a correction of $-0.10$ m places the sensor at **10.40 m**. The estimated motion since the previous scan is $+0.40$ m. The negative correction adjusts the prediction even though the robot moved forward.

The registered points now update the map. The same corrected pose also determines whether the current local map has reached its spatial limit.

## 3. What Does a Local Map Remember?

A **local map** or **submap** $\mathcal M_k$ groups geometry and motion in one coordinate frame. Keeping points in that frame lets a later correction move the entire group by changing a single global pose.

| Stored quantity | What it locates | What changes it |
|---|---|---|
| Keypose $K_k$ | The origin and orientation of submap $k$ in the global frame | Initialized at a split, then adjustable by global optimization |
| Local trajectory $\mathcal T_k$ | The sequence of scanner poses inside this submap | Each registered scan contributes another pose |
| Voxel grid $\mathcal V_k$ | Observed surfaces expressed in the submap frame | The mapper integrates registered points while the submap is active |

*Paper Section III-B, p. 3, summarized. A trajectory records where the scanner went. The grid records what it saw.*

### 3.1 Keep the reference frame explicit

A scan pose in the global frame is $X_t=K_kL_t$. A point measured in that scan therefore lands at $K_kL_t\mathbf s$. For example, if the submap origin moves from global $x=20.0$ to $19.7$ m while its orientation stays fixed, a post at local $x=12$ m moves from global 32.0 to 31.7 m. Its local coordinate remains 12 m. This is why moving a keypose is inexpensive.

The paper describes the local trajectory through consecutive motions. The [paper implementation](https://github.com/PRBonn/kiss-slam/blob/IROS25/kiss_slam/slam.py) saves poses relative to the submap origin. These representations carry the same motion information given a starting pose.

$$
D_{t,t+1}=L_t^{-1}L_{t+1},
\qquad
L_{t+1}=L_tD_{t,t+1}.
$$

In the post example, 10.00 m and 10.40 m are two positions in the same frame. Their relative translation is 0.40 m. Adding the two positions would count the distance from the origin twice.

### 3.2 Which map does ICP actually search?

Two pieces of state can contain many of the same points. They have different lifetimes. In [`process_scan` and `generate_new_node`](https://github.com/PRBonn/kiss-slam/blob/IROS25/kiss_slam/slam.py), KISS-ICP searches **`self.odometry.local_map`** to register the incoming scan. KISS-SLAM separately downsamples the deskewed scan and integrates it at the estimated pose into **`self.voxel_grid`**. The [local map graph](https://github.com/PRBonn/kiss-slam/blob/IROS25/kiss_slam/local_map_graph.py) saves a point cloud with normals from that grid when the segment ends.

An old doorway can leave the odometry neighborhood as the robot moves away. Its completed submap still retains geometry for a later visit. This distinction lets registration stay local while loop detection can look back over a long route.

### 3.3 When does one submap end and the next begin?

The system first integrates the scan and records $L_t$. It then compares the distance from the active origin with a splitting distance $\beta$. With $\mathbf t(L_t)$ the translation part of the local pose, the rule is

$$
d_t=\lVert\mathbf t(L_t)\rVert_2,\qquad \text{split if } d_t>\beta.
$$

This is displacement from the keypose. Walking 6 m out and 6 m back gives 12 m of travel but zero displacement at the end. With an illustrative $\beta=10$ m the whole excursion stays in the same map. The [`IROS25` configuration](https://github.com/PRBonn/kiss-slam/blob/IROS25/kiss_slam/config/config.py) defaults to 100 m.

In our example $K_0$ is the identity. At exactly 10.00 m the current map remains active. The corrected 10.40 m scan exceeds the threshold. Three things happen together.

1. **Finish $\mathcal M_0$.** Save its geometry and trajectory, including the last scan. Use its last local pose as the measured motion to the next origin.
2. **Open $\mathcal M_1$.** Initialize $K_1=K_0L_{\mathrm{end}}$ and reset the local pose to the identity. The sensor is at local 0 m and still at global 10.40 m. Nearby points are carried over using $L_{\mathrm{end}}^{-1}$. The post’s coordinate changes from $12.00$ to $12.00-10.40=1.60$ m in the new frame, ready for the next scan.
3. **Update the graph and search history.** Add the new keypose and the measured motion connecting it to the preceding one. Use the **just-completed** map as the search query. On the first split there is no older completed map to revisit.

A **pose graph** has variables at its nodes and relative measurements on its edges. The consecutive edges form a chain. Following that chain gives a predicted relation between any two maps, but all of those predictions inherit the same odometry errors. The next step looks for a new geometric measurement from a revisit.

> **Connection to ROS 2.** In [REP 105](https://github.com/ros-infrastructure/rep/blob/master/rep-0105.rst), the robot’s pose in `odom` must remain continuous. A submap switch takes the local coordinate from 10.40 to 0 m. Publishing that coordinate directly as `odom → base_link` would make a stationary handoff look like a jump. An integration needs a continuous odometry frame across these resets and can express global corrections through `map → odom`. The point grid used for registration and a [Nav2 costmap](https://docs.nav2.org/rolling/configuration_and_development/first_time_robot_setup_guide/sensors/mapping_localization/) also serve different purposes. One provides matching targets. The other assigns traversal costs to cells. This analogy describes the interface a robot would need. Section 6.4 below describes the paper’s actual localization setup.

## 4. When Do Two Maps Describe the Same Place?

Suppose the robot has gone around the block. When $\mathcal M_4$ finishes, the mapper opens $\mathcal M_5$ and queries the database of earlier submaps with $\mathcal M_4$. Two questions remain. Which older map might overlap it? If that hypothesis is correct, what rigid transform places one map in the other?

### 4.1 Use a top view to find a candidate

Trying 3D registration against every previous map would be expensive. Large drift also makes a proximity test based on the estimated route unreliable. KISS-SLAM searches by the geometry of the place.

1. **Align the ground.** Estimate the ground plane and rotate it onto the local $xy$-plane. This removes much of the apparent change from roll and pitch between visits.
2. **Make a bird’s-eye view (BEV).** Project points onto the plane and count returns in each cell. A vertical post contributes many points to a small patch. The image records projected point density, so different structures above the same footprint can look alike.
3. **Match local patterns.** ORB (Oriented FAST and Rotated BRIEF) describes distinctive image patches with binary strings. Match them against the stored descriptors of earlier maps. A visually similar corner proposes a correspondence.
4. **Check the arrangement.** RANSAC (random sample consensus) tries planar alignments and counts how many matches agree with each. A single inconsistent match can be discarded. Combine the planar fit with both ground alignments to get an initial 3D transform $\widehat T_{i\to j}$.

For example, take old map $i=0$ and recent map $j=4$. In a fixed-heading slice, matched posts at old coordinates 4 and 7 m appear at 3 and 6 m in the new map. Both suggest a shift of $-1$ m. A third pair $9\to 13$ suggests $+4$ m and disagrees. This toy vote illustrates consistency. Real RANSAC estimates planar rotation as well and uses many matches.

### 4.2 Test the candidate in 3D

A footprint does not tell us whether a return came from a curb or an overhead ledge. To recover that information, each occupied voxel supplies a mean point $\boldsymbol\mu$ and a local surface normal $\mathbf n$. Principal component analysis (PCA) estimates the normal as the direction in which the voxel’s points vary least. This works best when they sample a surface patch.

The paper registers the two clouds of these representatives, $\mathcal N_i$ and $\mathcal N_j$, starting from the BEV estimate. The [paper code](https://github.com/PRBonn/kiss-slam/blob/IROS25/kiss_slam/loop_closer.py) uses **point-to-plane ICP** for this check. A 10 cm mismatch along a wall normal contributes a 10 cm residual. A 10 cm slide along that same flat wall contributes zero to its normal residual. Corners and differently oriented surfaces help constrain the remaining motion. The per-scan odometry in Section 2 uses point-to-point ICP.

After refinement, $T_{i\to j}$ takes a point expressed in frame $i$ into frame $j$. We can now count occupied locations shared by the two aligned maps. The paper uses the **overlap coefficient** (Eq. 5).

$$
\Gamma =
\frac{\left\lvert\mathcal N_j\cap (T_{i\to j}\oplus\mathcal N_i)\right\rvert}
{\min\left(\lvert\mathcal N_i\rvert,\lvert\mathcal N_j\rvert\right)}.
$$

Here $\oplus$ transforms the whole cloud and the vertical bars count its representatives. The intersection tests co-occupancy at voxel resolution, so two floating-point positions need not coincide exactly. The denominator asks how much of the **smaller** map is covered. A short observation can be fully contained in a longer one.

| Shared locations | Map sizes | Overlap | Decision after registration |
|---:|---:|---:|---|
| 320 | 1,000 and 800 | 40.0% | Reject at equality |
| 600 | 1,000 and 800 | 75.0% | Accept |
| 200 | 1,000 and 200 | 100.0% | Accept complete containment |

*Illustrative cases for Eq. 5, pp. 3–4. The paper requires $\Gamma>0.40$. In the last row a union denominator would give only 20%, reversing the decision.*

If retrieval finds no candidate, or verification fails, both maps remain in the graph with their existing constraints. If verification succeeds, the system **keeps both nodes and adds a loop edge**. The score decides whether to use the edge. Its measurement is the refined 3D transform. A high overlap alone cannot guarantee that two nearly identical corridors have been distinguished.

### 4.3 Why keep both maps after a match?

The matched posts tell us that the recent origin is 1 m farther along $x$ than the old origin. They need not have been observed from the same viewpoint. For global keyposes $K_i$ and $K_j$, the transform predicted by the graph is

$$
T_{i\to j}^{\mathrm{pred}}=K_j^{-1}K_i.
$$

A point first goes from map $i$ to the global frame, then from the global frame to map $j$. With parallel axes and origins at 0 and $+1$ m, its coordinate changes by $-1$ m. The opposite signs describe the same physical arrangement. Collapsing both origins to a single pose would erase a real 1 m offset as well as the distinct scan histories.

## 5. How Does One Loop Correct Many Poses?

The loop supplies a second route between two nodes. If it disagrees with the odometry chain, updating only the last pose would concentrate the discrepancy in one link. Optimization lets all affected poses participate.

### 5.1 Online, adjust the keyposes

In our example, odometry puts the origin of map 4 at $x_4=1.80$ m relative to $x_0=0$. The verified post matches put it at $1.00$ m. The 0.80 m discrepancy is the apparent separation between the two copies of the doorway in Section 1.

To see what the optimizer can do, fix $x_0$ and keep only the $x$ component of four consecutive odometry edges. Let $d_k$ be their measured increments, with $\sum_k d_k=1.80$ m. Assume equal weights and a single loop measurement. A scalar teaching model of the graph is

$$
\min_{x_1,\ldots,x_4}
\sum_{k=0}^{3}\big[(x_{k+1}-x_k)-d_k\big]^2
+\big[(x_4-x_0)-1.00\big]^2.
$$

Each of the first four terms discourages changing a measured step. The final term favors the observed separation on revisiting the doorway. Fixing the first pose removes the freedom to shift the whole solution without changing any edge.

With equal weights the four increments share the correction equally. Reducing each by $u$ gives a total squared error of $4u^2+(0.80-4u)^2$. Its minimum occurs at $u=0.16$ m. The first keypose after the start moves from 10.40 to **10.24 m**, and $x_4$ moves from 1.80 to **1.16 m**. The cost falls from $0.64$ to $0.128$ square metres.

The remaining 0.16 m loop residual is deliberate in this example. The loop is a measurement with finite weight. Real 3D pose graphs couple translation and rotation, so corrections need not be equal. The online update changes the keyposes while preserving the coordinates stored inside each submap.

### 5.2 Offline, refine the scan poses between anchors

The first submap still records 10.40 m of local motion. The optimized start and end are now 10.24 m apart. Treating the entire submap as rigid leaves a 0.16 m mismatch at the handoff. This is why the mapper saved the trajectory along with the surfaces.

After processing all scans, the paper fixes the optimized keyposes, inserts scan poses as variables, and uses the saved relative motions as edges. In the same one-dimensional example, suppose the first segment has 40 equally weighted increments. The endpoints are now fixed, so the increments must absorb the full 0.16 m. Each changes by $-0.16/40=-0.004$ m.

| Scan index | Original position (m) | Accumulated correction (m) | Refined position (m) |
|---:|---:|---:|---:|
| 0 | 0.00 | 0.00 | 0.00 |
| 10 | 2.60 | −0.04 | 2.56 |
| 20 | 5.20 | −0.08 | 5.12 |
| 30 | 7.80 | −0.12 | 7.68 |
| 40 | 10.40 | −0.16 | 10.24 |

*Illustrative positions for Section III-D, p. 4. Each row shows a position, while the 4 mm change applies to one increment. Scan 40 meets the already optimized next keypose.*

The online graph can move an entire stretch when a revisit is verified. The offline pass can change the shape of its internal trajectory. The output poses can then place individual scans into a common occupancy map.

## 6. What Do the Experiments Show?

The paper asks whether the complete system reduces trajectory error, whether a fixed configuration transfers, and whether a second robot can localize in the resulting map. These are different tests. A good registration score at one doorway cannot answer any of them alone.

### 6.1 Does adding SLAM improve the whole route?

**Absolute trajectory error (ATE)** measures the discrepancy in metres between estimated and reference positions along the trajectory. A low value indicates that the estimated route follows the reference. The [relative KITTI translation metric](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) compares relative motions over path segments and normalizes translation error by distance traveled. For example, 0.5 m of relative error on a 100 m segment contributes 0.5%. Lower is better for both metrics.

| MulRan scene | KISS-ICP ATE (m) | KISS-SLAM ATE (m) | KISS-ICP relative (%) | KISS-SLAM relative (%) |
|---|---:|---:|---:|---:|
| DCC | 10.72 | **3.67** | **1.38** | 1.44 |
| KAIST | 14.00 | **2.98** | **0.31** | 0.34 |
| Riverside | 37.39 | **7.96** | **0.29** | 0.40 |
| Sejong | 316.20 | **178.88** | 0.27 | **0.25** |

*Paper Table II, [p. 4](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kiss2025iros.pdf#page=4). Selected methods, all four scenes. Each entry averages three runs per scene. Bold compares the two methods within a metric.*

The two methods share the odometry front end. On Riverside, ATE falls by $(37.39-7.96)/37.39\approx 79\%$, while relative error rises by 0.11 percentage points. All four scenes improve in ATE, but only Sejong improves in both columns. The loop constraints can improve the global shape of the route even when some segment estimates get worse. The comparison measures the combined SLAM additions and cannot isolate the contribution of the offline pass.

### 6.2 Does it work when the scanner or motion changes?

The paper compares geometric methods (SuMa, CT-ICP and MULLS) and a neural mapping method (PIN-SLAM). The examples below keep the metric and comparison method fixed to make both gains and failures visible.

| Dataset and sequence | Platform or LiDAR | PIN-SLAM ATE (m) | KISS-SLAM ATE (m) |
|---|---|---:|---:|
| NCLT · 2012-01-08 | Segway | **1.69** | 3.00 |
| HeLiPR · Roundabout | Aeva | Failed | 6.06 |
| HeLiPR · Roundabout | Avia | 7.02 | **3.84** |
| HeLiPR · Roundabout | Ouster | 1.47 | **1.18** |
| Apollo · H237, 2018-10-12 | Vehicle | 97.11 | **30.16** |
| Apollo · CP, 2018-10-11 | Vehicle | **0.64** | 0.80 |
| Newer College · 2020 01-short | Handheld | 0.42 | **0.30** |
| Newer College · 2021 stairs | Handheld | **0.06** | 3.58 |

*Paper Tables I, III, IV and V, [pp. 4–5](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kiss2025iros.pdf#page=5). Selected sequences and methods, ATE only. HeLiPR entries average three runs. “Failed” follows the paper’s sequence-specific error cutoff. The authors excluded HeLiPR VLP-16 recordings because surrounding sensors obstructed that scanner.*

In the three Roundabout rows, different scanners observe the same drive. KISS-SLAM returns estimates for all three. Across Tables I–V it is the only full SLAM method with no reported failures. The stairs result shows the limit of that claim. Finishing a sequence can still leave much larger error than another method. The large remaining ATE on Sejong is another reason to check absolute values as well as rankings.

### 6.3 How much tuning did that transfer require?

Table VI counts how many parameter values changed **between two tested configurations**. It does not count all settings a program exposes. The first three comparisons change the sensor on HeLiPR. The last also changes platform, motion and environment, from vehicle data to handheld Newer College data.

| Method | Aeva ↔ Avia | Aeva ↔ Ouster | Avia ↔ Ouster | Ouster ↔ NCD 2020 |
|---|---:|---:|---:|---:|
| PIN-SLAM | 12 | 11 | 13 | 23 |
| SuMa | 7 | 9 | 9 | 19 |
| CT-ICP | 16 | 16 | 16 | 16 |
| MULLS | — | — | 0 | 25 |
| **KISS-SLAM** | **0** | **0** | **0** | **0** |

*Paper Table VI, [p. 6](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kiss2025iros.pdf#page=6). All methods and comparisons, in changed parameter values. A dash means at least one sequence lacked a working configuration. NCD denotes the Newer College dataset.*

For the vehicle-to-handheld transfer, KISS-SLAM reused its settings while the other systems changed 16–25 values. This is evidence for transfer on those tests. In the separate office experiment the authors shortened the maximum point range from 100 to 50 m. The distinction matters when deciding whether to keep every default indoors.

### 6.4 Can a different robot localize on this map?

A Clearpath Husky carrying a Hesai XT-32 3D LiDAR mapped an office. A Clearpath Dingo then had to find itself with a SICK TiM781S **2D** scanner. The second robot sees obstacles at a particular height, so the floor plan must describe surfaces intersecting that height.

![A Husky builds the 3D office grid above, while a Dingo localizes using the corresponding horizontal slice below](../../../../assets/KISS_SLAM/KISS_SLAM_localization.png)

*Paper Figure 3, [p. 7](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kiss2025iros.pdf#page=7). Follow the vertical arrow from the 3D occupancy grid to the 2D map. The upper and lower robot photos identify who collected each set of observations.*

The Husky map has 5 cm voxels. The Dingo’s laser is 0.16 m above the floor. The authors take a horizontal band from 0.10 to 0.20 m and assign each 2D cell the **maximum occupancy** in its vertical column within that band. For an illustrative pair of occupancy values 0.1 and 0.9, the result is 0.9. A thin obstacle at the scanner’s height survives, while a tabletop entirely above the band contributes nothing.

To test the map, the authors use the same Monte Carlo localizer (RVP-Loc) with this slice and with a GMapping map made from the Dingo’s 2D scans. Each run starts with 10,000 candidate poses distributed over free space. Convergence requires the largest positional standard deviation to fall below 0.2 m and the heading standard deviation below $10^\circ$. A concentrated estimate could still be wrong. A camera observing ceiling AprilTags supplies an independent reference for tracking after convergence.

| Office sequence | Success, both maps | GMapping RMS (cm) | KISS-SLAM RMS (cm) |
|---|---:|---:|---:|
| Static 1 | 100% | 9.48 | 9.71 |
| Static 2 | 100% | 9.88 | 9.26 |
| Static 3 | 100% | 9.68 | 8.51 |
| Dynamic 1 | 90% | 5.71 | 9.57 |
| Dynamic 2 | 100% | 7.43 | 10.42 |

*Paper Table VII, [p. 7](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kiss2025iros.pdf#page=7). All five sequences, selected columns. Success is global localization success across ten random starts per map and sequence. RMS is mean root-mean-square translation error after convergence. The original table also reports spread, maxima, rotation and time.*

The two maps yield the same success rate in every sequence. The slice supports tracking within roughly 9–10 cm RMS, with larger errors than GMapping on both dynamic sequences. On Dynamic 2, mean convergence also takes 22.66 s versus 14.06 s. The experiment demonstrates cross-platform localization and tracking. Route planning and obstacle avoidance remain separate tests.

**Can it keep up with the scanner?** The authors report processing scans faster than the sensor produces them across their datasets, including on the robot’s Intel i7 NUC with 32 GB RAM in the office. The final scan-level refinement in Section 5.2 runs after acquisition. Real-time odometry and mapping do not imply that the final refined trajectory is available during the walk.

## 7. What Should You Remember?

When the robot passes the doorway again, ask three questions.

- **Where should the next scan land?** KISS-ICP uses recent motion and nearby points. Its current pose lets the mapper place that scan.
- **Have we seen this place before?** A completed submap provides enough structure to search history. A verified transform adds a constraint between two distinct origins, even if the scans cover the same doorway.
- **Which estimates can move?** Online optimization adjusts submap origins to reconcile the loop with the chain. Offline refinement holds those origins fixed and adjusts the intervening poses. The saved local trajectory makes the second step possible.

The most informative result is the combination of lower global error and sometimes higher segment error. A loop gives the robot information about a relationship across time that accurate short-term tracking alone cannot supply.
