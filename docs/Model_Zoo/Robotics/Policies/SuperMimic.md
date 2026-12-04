# [SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model](https://arxiv.org/abs/2610.28480v3)

SuperMimic trains a single humanoid policy to track many reference motions. It learns how a Unitree G1 responds to joint commands from simulator data, then uses that **differentiable world model** to calculate how changes in the policy would affect future tracking rewards. The policy runs directly on the robot after training.

**Source** · Qiayuan Liao et al., CoRL 2026. [Paper PDF, arXiv v3](https://arxiv.org/pdf/2610.28480v3) · [Project, browser demo, and hardware videos](https://supermimic.github.io/)

## 1. What Does a Whole-Body Motion Tracker Control?

A motion clip tells the robot where its body should be over time. To copy a skipping jump, the robot must lift its foot, balance on the opposite leg, and prepare for landing. The clip supplies the desired motion. The controller must infer which joint commands will produce it on the robot's current footing. For example, after a slightly late landing, sending the same commands as on an earlier attempt can make the robot lose balance. The controller needs feedback from the actual joints and torso.

Tracking more clips gives the policy more motions to learn. The effect of an action still follows the same body and contact dynamics across those clips. For example, a knee command on a planted leg can change the height of the pelvis, while the same command on a swinging leg mostly moves that leg. A predictor trained on both situations can use the current body state and action to distinguish them, then reuse that knowledge on other motions.

![A predicted humanoid movement sequence beside the two training budgets](../../../../assets/SuperMimic/figure_01_overview.png)

*Figure 1. The sequence on the left illustrates a world-model rollout, a chain of predicted robot states. The hardware on the right compares SuperMimic's training budget with the reported run for SONIC. Section 5 explains how the two checkpoints were compared.*

### 1.1 From a Reference Clip to Joint Commands

At each control step, a **motion encoder** compresses the next 10 reference frames into a 32-number vector $z$. The **shared decoder** reads $z$ and the most recent 10 robot observations, then emits an action $a_t$ with one value per controlled joint. The reference frames describe the intended movement. The observation history tells the decoder how much of that movement the robot has achieved so far. During the skip, the next reference frames can indicate that the supporting leg will soon push off, while the observations tell the decoder whether that leg has straightened yet.

**Table A.1, proprioceptive inputs.** These are signals about the robot's own body. The perturbations in the last column are sampled per dimension during training. $U[l,h]$ denotes uniform noise between $l$ and $h$.

| Input per control step | Values | Added noise |
|---|---:|---|
| Joint angle relative to the default pose | 29 | $U[-0.01,0.01]$ rad |
| Joint angular velocity | 29 | $U[-0.5,0.5]$ rad/s |
| Base angular velocity from the inertial measurement unit (IMU) | 3 | $U[-0.2,0.2]$ rad/s |
| Direction of gravity expressed in the base frame | 3 | $U[-0.05,0.05]$, unitless |
| Previous action | 29 | None |

A frame has 93 values. Gravity in the base frame gives the controller information about tilt. The previous action and joint history help it see how the body is responding to recent commands.

The action is converted to a joint setpoint $q_t^{\mathrm{sp}} = q^0 + \alpha a_t$, where $q^0$ is the default joint pose in radians and $\alpha$ scales the normalized action. A low-gain proportional-derivative (PD) controller uses this setpoint and measured joint state to generate torque. An action of zero therefore selects the default setpoint. The joint can be elsewhere and still receive torque as the PD controller responds to that difference.

**Table A.4, architecture summarized.** Widths are the hidden layers of each multilayer perceptron (MLP). The encoders bound $z$ with $\tanh$.

| Network | Reads | Produces | Hidden widths |
|---|---|---|---|
| Motion encoder | 10 future reference frames | Latent goal $z$ | 2048, 1024, 512, 256 |
| Velocity encoder | Normalized velocity command and a feature from 10 observation frames | Latent goal $z$ | 256, 256 |
| Shared decoder | $z$ and 10 observation frames | 29 joint action values | 2048, 1024, 512, 256 |
| Dynamics model | Current predicted state, action, simulator parameters | Next predicted state | 2048, 2048, 2048 |
| Critic | Predicted state, goal, simulator parameters | One estimate of future return | 256, 128, one critic per goal interface |

Only the goal encoder and shared decoder are needed to produce this action on the physical robot. The last two networks are used in training to evaluate the consequences of actions.

## 2. How Does the Simulator Teach the World Model?

A model-free policy optimizer such as [PPO](../../Reinforcement_Learning/PPO.md) can observe that one attempted skip earned a higher reward than another. It uses those sampled outcomes to strengthen actions that scored well. Directly calculating the effect of a small action change would require differentiating how the simulator moves the robot, including through contacts. SuperMimic learns a differentiable approximation of those transitions so it can calculate that effect through a neural network.

![Three training phases connected to a replay buffer](../../../../assets/SuperMimic/figure_02_training_loop.png)

*Figure 2. Read from left to right. The simulator writes transitions to the replay buffer. The middle phase uses recorded actions to train the predictor. The right phase uses new actions from the policy to predict future states and update the policy. Dashed arrows show what gets differentiated and the flame marks the network being updated.*

### 2.1 Record the Actions the Simulator Actually Executed

The current policy generates an action $a_t$ from its observations and goal $g_t$. The simulator executes $a_t+\epsilon_t$, where the optional action noise $\epsilon_t$ makes the dataset cover nearby commands. SuperMimic saves the state, the **executed action**, the resulting transition, and the episode's simulator parameters $\xi$ in a fixed-capacity replay buffer. If the policy outputs 0.20 for a joint and noise adds 0.05, the new state belongs to action 0.25. Recording 0.20 would give the model an incorrect action label.

The buffer starts filling as the current policy runs. Older transitions are replaced when it fills, so the predictor receives examples from earlier policies and from the latest behavior. A transition remains useful after a policy update because it records how the same body and simulator responded to a specific action.

Resets determine which parts of a motion get practice. SuperMimic keeps a running estimate of discounted return for each 1-second bin of the reference timeline. At simulator resets it samples uniformly 50% of the time, uses a softmax that favors currently low-return bins 40% of the time, and uses historical softmax weights 10% of the time. The last portion retains some practice on previously challenging motions after performance improves. If a landing bin currently scores lower than a takeoff bin, it receives a larger weight in the 40% portion, while the uniform portion still visits both.

### 2.2 Predict Several Steps Using the Model's Own Outputs

The dynamics model $f_\omega$ predicts the next simulator state $\hat s_{t+1}$ from a state $\hat s_t$, the action, and $\xi$. A hat denotes a prediction. The **simulator state** describes the conditions needed to advance the physics. The robot's **observation** is the subset available to its controller, with sensor noise added. The model predicts a noise-free observation $\hat{\bar o}_t$, and sampled noise $\eta_t$ is added outside the model when the policy reads it.

Conditioning on $\xi$ helps separate changes in physics from changes in sensor readings. A given command can produce different foot motion on a slick floor and on a grippy floor even if the starting pose is identical. The model sees the friction setting to resolve that ambiguity. The actor learns from the observation history it will have on hardware.

**Table A.3, simulator context.** One setting is sampled per episode and stays fixed through its recorded and imagined transitions.

| Parameter | Sampling range |
|---|---|
| Friction coefficient | $U[0.3,1.2]$ |
| Joint calibration offset | $U[-0.01,0.01]$ rad |
| Torso center-of-mass displacement | $U[-0.025,0.025]$ m along $x$, $U[-0.05,0.05]$ m along $y$ and $z$ |

The model starts each fitting window at a recorded state $s_0$ and takes eight **logged** actions in order. Only the starting state is supplied. For example, if the first prediction puts the pelvis 1 cm above where it was in the log, the second prediction starts from that estimated height. Its output is then compared with the second logged state. Training on these repeated predictions exposes the model to the errors it will encounter when it generates a rollout on its own. A one-step fit that always starts at the true recorded state would never practice that sequence.

The paper's Equation 1 sums prediction errors over the eight steps. It uses squared errors for state and for learned reward and noise-free observation outputs, and binary cross-entropy for a learned termination probability. A **head** is an output that converts the model state to a quantity needed by training. Outputs computed directly by known formulas require no separate fitted head. The goal is used to evaluate tracking and termination. A reference clip changes what counts as good motion, while the model can reuse the same dynamics to predict what happens.

## 3. How Does an Imagined Rollout Improve the Policy?

For a policy update, SuperMimic samples a starting state and its simulator context from replay. The policy now chooses every action from its current predicted observations and goal. The model advances the state, and the process repeats for $H=32$ steps. At 50 Hz, the eight-step fitting window is 0.16 s, while a policy update imagines 0.64 s. The model's weights stay fixed during the actor update. Its derivatives with respect to state and action still carry information back to the actor.

### 3.1 Give Credit to the Actions That Caused Later Tracking Errors

Suppose an imagined skip puts the robot's pelvis too low on landing. The later height penalty depends on where the model predicts the foot will make contact, which in turn depends on earlier actions. **Backpropagation through time (BPTT)** applies the chain rule backward through these predicted steps. It gives the policy a local estimate of how changing an early command would change the later reward.

In a simplified two-step example, suppose increasing the first normalized action by 1 unit would raise the next predicted pelvis height by 0.04 m. Suppose an extra meter of height there would locally increase the later tracking reward by 5 units, through the second predicted transition. Holding other effects fixed, that path contributes $0.04\times5=0.20$ units of reward gradient per action unit before discounting. The actual update sums paths through observations, later policy actions, rewards, and predicted states. These derivatives are exact for the learned computation and depend on how well it approximates the simulator.

The reward gives this gradient a direction at each step. The authors use BeyondMimic's dense tracking reward with a weaker joint-limit cost and with the self-collision penalty removed.

**Table A.2, tracking reward summarized.** The tracking terms use exponentials of negative scaled squared errors. Each reaches 1 at exact agreement before weighting. The costs increase with action changes and with how far measured joints go outside their limits. The control period of 0.02 s multiplies the weighted terms.

| Terms | Weight per term | What their errors measure |
|---|---:|---|
| Body position, orientation, linear velocity, angular velocity | 1.0 each | Mean squared discrepancy from the corresponding quantities on the tracked body links |
| Root position and orientation | 0.5 each | Discrepancy at the pelvis |
| Action smoothness | −0.1 | Squared change from the preceding action |
| Joint limits | −2 | Sum of distances outside allowed joint ranges |

The simulator ends a tracking episode if the pelvis is more than 0.25 m above or below its reference height, or if its tilt error exceeds 0.8. Tilt error compares the vertical components of gravity in the current and reference pelvis frames. A 0.25 m height error is still in bounds if the tilt test also passes. A body can be low or tilted in a successful side roll because these tests compare it with the reference at that moment.

### 3.2 A Short Rollout Uses the Critic to Value What Comes Next

A hard termination cuts off every future reward at a threshold. The imagined model uses a termination probability $\hat d_{t+1}$ and carries forward a **survival weight** $\hat c_{t+1}=\hat c_t(1-\hat d_{t+1})$, starting at $\hat c_0=1$. A predicted termination probability of 0 leaves the weight unchanged and a probability of 1 removes all later rewards. If the first two imagined transitions each predict a 0.2 probability of termination, the weights after them are 0.8 and 0.64. The third reward is weighted by 0.64 before discounting. Intermediate probabilities let the policy receive a gradient for improving its odds of continuing.

The actor maximizes the average imagined return. For one rollout, its objective in Equation 2 is

$$
\sum_{t=0}^{H-1}\gamma^t \hat c_t \hat r_{t+1}
+\gamma^H \hat c_H V_\psi(\hat s_H,g_H,\xi).
$$

The sum scores rewards $\hat r_{t+1}$ during the imagined steps, with discount $\gamma=0.99$ giving later rewards less weight. The last term scores the predicted position at the end of the window through the **critic** $V_\psi$, an estimate of the remaining discounted reward. This matters if stabilizing after landing takes longer than the window. For an illustrative two-step window with no predicted termination, a move with rewards 0.8 then 0.8 scores about 1.59 before the critic. A recovery move with 0.7 then 0.7 scores about 1.39. If the critic values the resulting states at 0.1 and 0.5 respectively, the full scores become about 1.69 and 1.88. The recovery move wins because it sets up more reward after step two.

The critic learns from the same imagined steps. It starts the target calculation with its own prediction at step $H$. Working backward, Equation 3 adds each immediate reward to a mixture of the next state's value estimate and the target already calculated for that state. The mixture uses weight $\lambda=0.95$ on the latter, and the future part is discounted and multiplied by the next-step survival probability. Those targets are held fixed while fitting the critic. The critic therefore extends the actor's objective without requiring the model to simulate every remaining step of the motion.

**Table A.5, selected training settings.** The horizons of 8 and 32 describe different operations. The first fits a predictor on logged actions. The second evaluates fresh policy actions in that predictor.

| Stage | Settings |
|---|---|
| Collect | MuJoCo Warp, 4,096 environments per GPU, 1,000 replay steps per environment, action noise standard deviation 0.1 per dimension |
| Fit world model | 10 batches of 2,048 eight-step windows per update |
| Improve actor | 4,096 imagined rollouts of 32 steps per update, one policy update per world-model update |
| Fit critic | Five epochs, four shuffled minibatches per epoch, $\lambda=0.95$ |
| Optimize | Adam, base learning rate $2\times10^{-4}$ on one GPU, scaled by $\sqrt{2}$ on two GPUs |

## 4. Can the Same Policy Follow a Velocity Command?

A full reference clip specifies how the joints and body should move. A command such as “move forward at 1 m/s while turning” leaves the gait unspecified. SuperMimic adds a **goal interface**, which specifies the input command, reward, and termination rule. Its velocity encoder maps the forward and sideways speeds $(v_x,v_y)$ in the robot's heading frame and yaw rate $\omega_z$ into the same 32-value space as the motion encoder. The shared decoder still reads that vector and the robot's observations to choose joint commands.

![Prior methods grouped by motion imitation, latent skill learning, and downstream training](../../../../assets/SuperMimic/table_01_training_strategies.png)

*Table 1. A merged cell spans stages trained jointly. Separate cells show successive stages with earlier parts frozen. Mimic learns reference tracking, Latent learns a reusable motion representation, and Downstream trains a new command interface. MBRL stands for model-based reinforcement learning. The Task signal column shows whether the downstream interface learns from reference motion (Distill) or its own task reward (RL).*

For example, BeyondMimic's row starts with model-free PPO for motion imitation and trains later stages separately. SONIC's joint stages also use PPO, with the downstream encoders trained by motion tracking and latent alignment. SuperMimic uses imagined returns to train its interfaces and compares both reward choices. Other abbreviations in the table include BC (behavior cloning from a fixed dataset, with a one-step consistency term for PhysicsVAE), DAgger (dataset aggregation on student rollouts), A2C (advantage actor–critic), SVG (stochastic value gradients), and CGD (classifier guidance diffusion).

- **Distillation.** Read the velocity command from a reference clip and score how well the robot copies that clip. If two gaits make comparable forward progress, the one closer to the demonstrated poses earns more reward.
- **Task-reward RL.** Score the commanded velocity directly. For an illustrative 1 m/s forward command, going 0.8 m/s leaves a 0.2 m/s speed error. A gait that reaches 1 m/s earns higher velocity reward if the other terms are held fixed, even when its footsteps differ from the reference. Some commands come from clips and some are sampled and held for five seconds. On reference commands, an auxiliary loss also pulls the velocity encoder's latent toward the motion encoder's latent.

**Table A.6, task reward and termination summarized.** Each weighted reward term is multiplied by the 0.02 s control period.

| Signal | Weight | What is scored |
|---|---:|---|
| Planar velocity and yaw rate | 2.0 each | Closeness to the requested speed and turning rate |
| Action change and joint limits | −0.3 and −2 | Sudden action changes and motion outside joint ranges |
| Sideways torso lean | −4 | Squared sine of side tilt |
| Torso roll and pitch rates | −0.05 | Squared angular rates |
| Fall termination | — | Pelvis below 0.35 m or gravity-based tilt above about 73° from upright |

The velocity return gradient passes through the shared decoder to the velocity encoder. The decoder's weights are held fixed on those updates and continue learning from motion-tracking updates. Each interface has its own critic, while both use the same dynamics model. This division lets a velocity command select motion using a new reward without using that reward to rewrite the shared action decoder.

## 5. What Do the Experiments Establish?

### 5.1 Motion Coverage and Training Compute

**Table A.7, BONES-SEED filtering.** The source clips were retargeted to the G1 skeleton. The first filter removes names that indicate external supports or objects, such as chairs and ladders. The second uses G1 body geometry to catch cases such as a stationary body with both feet floating. The remaining clips represent 264.56 hours of reference motion.

| Stage | Clips |
|---|---:|
| Public G1-retargeted release | 142,220 |
| After name filter | 129,667 |
| After feasibility filter | 129,514 |

The benchmark plays each of these clips from its first frame in a common deterministic simulator with nominal friction and no observation noise. Each policy uses its own actuator gains and action scaling. **Normalized return** divides the total undiscounted reward by the maximum possible reward over the full episode, so an early stop loses the remaining opportunity to score. A **failed motion** is a clip that triggers SuperMimic's pelvis height or tilt termination criterion in this benchmark. The clips are training motions for both methods, so the counts measure coverage of that library.

![SONIC and SuperMimic normalized return by GPU-hours, with dataset-length sweeps for compute and prediction error](../../../../assets/SuperMimic/figure_03_compute_scaling.png)

*Figure 3. In (a), the horizontal line marks the released SONIC checkpoint at about 0.90 normalized return on the shared benchmark. The bars compare elapsed time and GPU-hours. In (b) and (c), the same dataset subsets are used to track compute to a target return and state-prediction error as the library grows.*

SuperMimic surpasses that checkpoint's return within 3 h on one H100. SONIC reports training for 168 h on 128 L40s, for about 21,500 GPU-hours. This is roughly $56\times$ less elapsed training time and $7{,}200\times$ fewer GPU-hours for the stated comparison. The runs use different GPU types and different training libraries (264.56 h for SuperMimic and 611 h for SONIC). SuperMimic’s 3 h covers the full training loop and excludes checkpoint evaluation. The more controlled comparison in Section 5.2 helps interpret the algorithm's contribution.

On subsets of 1, 7, 40, and 264 hours of reference motion, the eight-step state prediction error stays between 0.007 and 0.011 when scaled by a nominal error. It is measured online on the policy's rollouts. Compute to the target return rises slowly over this sweep, which supports the idea that a single dynamics model can share what it learns across clips within this setting.

**Table A.8, failed motions on the shared training-set benchmark.** The concentration of SONIC's failures in entire groups is visible in the side rolls and flips. SuperMimic covers most of both groups at the 3-hour checkpoint and completes every benchmark clip at the 9.8-hour checkpoint.

| Motion group (clips) | Released SONIC | 1 H100 × 3 h | 2 H100s × 9.8 h |
|---|---:|---:|---:|
| Side rolls (22) | 22 | 2 | 0 |
| Flips, 360°, 180°, 90° (44) | 44 | 1 | 0 |
| Fire-in-the-hole turns (20) | 3 | 3 | 0 |
| Crossed legs (10) | 9 | 0 | 0 |
| Lying, resting and standing up (99) | 28 | 8 | 0 |
| Broad jumps (24) | 15 | 0 | 0 |
| Dance routine (8) | 8 | 0 | 0 |
| Other motions (129,287) | 50 | 11 | 0 |
| **All motions (129,514)** | **179** | **25** | **0** |

![Number of failed benchmark motions falls over elapsed training time](../../../../assets/SuperMimic/figure_a01_failures_over_training.png)

*Figure A.1. Each point counts failures across the benchmark at a checkpoint. The curves show how coverage changes with elapsed training time, while the horizontal line is the released SONIC checkpoint's count.*

### 5.2 Which Parts of the Method Save Training Time?

![LAFAN1 normalized returns for PPO-Sim and SuperMimic, plus critic and horizon ablations](../../../../assets/SuperMimic/figure_04_simulator_comparison_and_horizon.png)

*Figure 4. Panel (a) evaluates saved checkpoints on all 40 LAFAN1 clips. Panels (b) and (c) use training episodes, which can start partway through clips according to the reset sampler. Crosses in (c) mark runs that did not reach the 0.82 target.*

On LAFAN1 (40 clips, 2.45 h), PPO-Sim uses the same reference clips, observation setup, reward, termination, domain randomization, and network sizes as SuperMimic, with its own PPO hyperparameters and more simulator environments per GPU. SuperMimic reaches 0.82 evaluation return within 1.2 h on one H100. PPO-Sim reaches 0.60, 0.70, and 0.72 after 18 h on one, four, and eight GPUs respectively. This comparison reduces the dataset and hardware differences in the SONIC comparison while testing the combined effect of imagination and BPTT.

In the horizon sweep, neither variant reaches 0.82 at $H=8$. At $H=16$, the critic allows the actor to reach it. $H=32$ reaches the target fastest. Longer horizons require more computation per rollout. At similar nominal tracking return, the critic also improves recovery in the simulated T-pose push test. It settles in 0.5–2.4 s across the reported pushes, while the critic-free controller continues stumbling or falls. The short-window example in Section 3.2 explains how the critic can reward actions whose full benefit arrives later.

![World-model steps per second versus MuJoCo Warp, and BPTT versus PPO on the same learned dynamics](../../../../assets/SuperMimic/figure_05_rollout_speed_and_gradients.png)

*Figure 5. In (a), a step advances one 20 ms control interval. The shaded region covers the batch sizes used in training. In (b), the horizontal axis counts imagined steps, and all compared optimizers are trained with world-model rollouts.*

The world model rolls out more than $10\times$ faster than MuJoCo Warp at practical batch sizes on an H100. Speed per step leaves open how many steps the actor needs. PPO-WM, a PPO baseline run on the learned dynamics, addresses that question on walk, run, and sprint clips. SuperMimic matches the best PPO-WM training return using about $64\times$ fewer imagined steps, supporting a gain from differentiating the return in addition to generating steps faster.

### 5.3 How Well Does the Velocity Interface Track New Commands?

![Velocity command planes comparing the two encoders, with motion-library density as background shading](../../../../assets/SuperMimic/figure_07_velocity_commands.png)

*Figure 7. Each plane varies two command components and sets the third to zero. A ring compares the two encoders at one command. The outer disc area corresponds to the larger steady-state error and the hole to the smaller error. Blue favors task-reward RL. Black marks a command on which the distillation policy fell in all trials. Green shading shows the amount of reference data nearby.*

The step test starts from standing and holds a command for five seconds. It measures the norm of the mean velocity error over the final two seconds relative to the command magnitude, taking the median over surviving trials for each command. Of 672 tested commands, the RL encoder has lower error on 650 and the distillation encoder on 15. The remaining seven are fast turns on which the distillation controller falls in all four trials, in regions with little reference data. Median relative errors are 0.16 and 0.49 respectively. These runs suggest that directly rewarding velocity tracking helps when the library offers few examples of a command. There is one training seed per variant.

### 5.4 What Was Demonstrated on Hardware?

![A physical Unitree G1 performs a skip, a side roll, a 90-degree flip, and an in-place 360-degree flip](../../../../assets/SuperMimic/figure_06_real_robot.png)

*Figure 6. The rows show four motions from one general tracker on a physical Unitree G1. Frames progress left to right, at 0.2 s intervals except for the side roll, which uses 0.3 s.*

The controller executes the four demonstrated motions without per-motion tuning. At deployment it reads the reference and onboard proprioception and produces joint commands. The dynamics model learned entirely from simulator transitions. The hardware result shows transfer on the demonstrated motions, while the full-library failure counts are measured in simulation. Training assumes flat ground, and interactions with objects and varied terrain remain outside the study. The velocity experiment also leaves open whether task rewards should update the shared decoder or whether concurrent training offers an advantage over learning its encoder afterward.
