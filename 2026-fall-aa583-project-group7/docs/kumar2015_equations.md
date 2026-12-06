# Equations: Kumar, Vanualailai & Sharma (2015)

S. A. Kumar, J. Vanualailai, B. Sharma, "Lyapunov Functions for a Planar Swarm Model with Application to Nonholonomic Planar Vehicles," *IEEE Conference on Control Applications (CCA)*, 2015, pp. 1919–1924.

Sections 1–5 transcribe the paper's equations as printed, with the paper's numbering. Section 6 holds positions **we measured from the figures**, and Section 7 holds **our notes** for implementing them. The paper itself does not contain either.

---

## 1. Swarm model (Section II)

The $i$-th agent's position at time $t \ge 0$ is $(x_i(t), y_i(t))$, $i \in \{1, \dots, n\}$, with initial conditions $(x_i(t_0), y_i(t_0)) = (x_{i0}, y_{i0})$.

$$\mathbf{x}_i := (x_i, y_i) \in \mathbb{R}^2, \qquad \mathbf{x} := (\mathbf{x}_1, \dots, \mathbf{x}_n) \in \mathbb{R}^{2n}, \qquad \mathbf{x}_0 := (\mathbf{x}_1(0), \dots, \mathbf{x}_n(0)) \in \mathbb{R}^{2n}.$$

**Definition 2.1 (agent disk).** Agent $i$ is a disk with center $(x_i, y_i)$ and radius $r_i > 0$:

$$B_i := \left\{ (z_1, z_2) \in \mathbb{R}^2 : (z_1 - x_i)^2 + (z_2 - y_i)^2 \le r_i^2 \right\}. \tag{1}$$

**Centroid of the swarm:**

$$(x_C, y_C) := \left( \frac{1}{n} \sum_{k=1}^{n} x_k,\; \frac{1}{n} \sum_{k=1}^{n} y_k \right). \tag{2}$$

**Agent dynamics.** With $(v_i(t), w_i(t)) := (x_i'(t), y_i'(t))$ the instantaneous velocities:

$$x_i'(t) = v_i(t), \quad y_i'(t) = w_i(t), \quad x_{i0} := x_i(t_0), \quad y_{i0} := y_i(t_0). \tag{3}$$

$$\mathbf{x}_0 = \mathbf{x}(t_0) = (x_{10}, y_{10}, x_{20}, y_{20}, \dots, x_{n0}, y_{n0}) \quad (2n \text{ terms}).$$

**Closed-loop system.** With the state feedback law

$$(v_i(t), w_i(t)) = \big(-\mu_i f_i(\mathbf{x}(t)),\; -\varphi_i g_i(\mathbf{x}(t))\big), \qquad \mu_i, \varphi_i > 0,$$

and $\mathbf{g}_i(\mathbf{x}) := (-\mu_i f_i(\mathbf{x}), -\varphi_i g_i(\mathbf{x})) \in \mathbb{R}^2$, $\mathbf{G}(\mathbf{x}) := (\mathbf{g}_1(\mathbf{x}), \dots, \mathbf{g}_n(\mathbf{x})) \in \mathbb{R}^{2n}$:

$$\dot{\mathbf{x}} = \mathbf{G}(\mathbf{x}), \qquad \mathbf{x}(t_0) = \mathbf{x}_0. \tag{4}$$

**Equilibrium point:**

$$\mathbf{x}_e := (\mathbf{x}_{1e}, \dots, \mathbf{x}_{ne}) = (x_{1e}, y_{1e}, \dots, x_{ne}, y_{ne}) \quad (2n \text{ terms}).$$

---

## 2. Case 1: no obstacles (Section III)

Agents are identical: $r_i = r_a$ for all $i$.

### Lyapunov function components

**Attraction to the centroid:**

$$R_i(\mathbf{x}) := \frac{1}{2} \left[ (x_i - x_C)^2 + (y_i - y_C)^2 \right]. \tag{5}$$

**Definition 3.1 (target).** The target for the centroid is a disk with center $(a, b)$ and radius $r_\tau$:

$$\tau = \left\{ (z_1, z_2) \in \mathbb{R}^2 : (z_1 - a)^2 + (z_2 - b)^2 \le r_\tau^2 \right\}. \tag{6}$$

**Attraction to the target:**

$$T(\mathbf{x}) := \frac{1}{2} \left[ (x_C - a)^2 + (y_C - b)^2 \right]. \tag{7}$$

**Inter-agent collision avoidance** ($j \ne i$):

$$Q_{ij}(\mathbf{x}) := \frac{1}{2} \left[ (x_i - x_j)^2 + (y_i - y_j)^2 - (2 r_a)^2 \right]. \tag{8}$$

### Lyapunov function

With $\alpha > 0$, $\gamma_i > 0$, $\beta_{ij} > 0$:

$$L_1(\mathbf{x}) = \alpha T(\mathbf{x}) + \sum_{i=1}^{n} T(\mathbf{x}) \left( \gamma_i R_i(\mathbf{x}) + \sum_{\substack{j=1 \\ j \ne i}}^{n} \frac{\beta_{ij}}{Q_{ij}(\mathbf{x})} \right). \tag{9}$$

It is positive over the domain

$$D_1(L_1) := \left\{ \mathbf{x} \in \mathbb{R}^{2n} : Q_{ij}(\mathbf{x}) > 0,\; \forall\, i, j \in \{1, \dots, n\},\; i \ne j \right\}.$$

At $\mathbf{x} = \mathbf{x}_e$, $L_1(\mathbf{x}_e) = 0$, because there the centroid is $(x_C, y_C) = (a, b)$.

### Time derivative along trajectories of (4)

$$\begin{aligned}
\dot L_1(\mathbf{x}) &= \alpha \dot T(\mathbf{x}) + \sum_{i=1}^{n} \gamma_i \left( R_i(\mathbf{x}) \dot T(\mathbf{x}) + \dot R_i(\mathbf{x}) T(\mathbf{x}) \right) \\
&\quad + \sum_{i=1}^{n} \sum_{\substack{j=1 \\ j \ne i}}^{n} \beta_{ij} \frac{\dot T(\mathbf{x}) Q_{ij}(\mathbf{x}) - T(\mathbf{x}) \dot Q_{ij}(\mathbf{x})}{Q_{ij}^2(\mathbf{x})} \\
&= \sum_{i=1}^{n} \left[ f_{1_i}(\mathbf{x}) \cdot v_i + g_{1_i}(\mathbf{x}) \cdot w_i \right],
\end{aligned}$$

where (as printed; see Note 7.1 on the reused index $i$)

$$\begin{aligned}
f_{1_i}(\mathbf{x}) &= \frac{1}{n} \sum_{i=1}^{n} \left[ \frac{1}{n} \sum_{i=1}^{n} (x_i - a) \right] \left[ \frac{\alpha}{n} + \gamma_i R_i(\mathbf{x}) + \sum_{\substack{j=1 \\ j \ne i}}^{n} \frac{\beta_{ij}}{Q_{ij}(\mathbf{x})} \right] \\
&\quad + \gamma_i T(\mathbf{x}) (x_i - x_C) - 2 \sum_{\substack{j=1 \\ j \ne i}}^{n} \beta_{ij} \frac{T(\mathbf{x})}{Q_{ij}^2(\mathbf{x})} (x_i - x_j)
\end{aligned} \tag{10}$$

and

$$\begin{aligned}
g_{1_i}(\mathbf{x}) &= \frac{1}{n} \sum_{i=1}^{n} \left[ \frac{1}{n} \sum_{i=1}^{n} (y_i - b) \right] \left[ \frac{\alpha}{n} + \gamma_i R_i(\mathbf{x}) + \sum_{\substack{j=1 \\ j \ne i}}^{n} \frac{\beta_{ij}}{Q_{ij}(\mathbf{x})} \right] \\
&\quad + \gamma_i T(\mathbf{x}) (y_i - y_C) - 2 \sum_{\substack{j=1 \\ j \ne i}}^{n} \beta_{ij} \frac{T(\mathbf{x})}{Q_{ij}^2(\mathbf{x})} (y_i - y_j).
\end{aligned} \tag{11}$$

### Velocity controllers

$$v_i = -\mu_i f_{1_i}(\mathbf{x}), \qquad w_i = -\varphi_i g_{1_i}(\mathbf{x}), \tag{12}$$

so that, for all $\mathbf{x} \in D_1(L_1)$,

$$\dot L_1(\mathbf{x}) = -\sum_{i=1}^{n} \left[ \frac{v_i^2}{\mu_i} + \frac{w_i^2}{\varphi_i} \right] \le 0.$$

### Stability claim (as stated)

$L_1(\mathbf{x}_e) = 0$, $L_1(\mathbf{x}) > 0$ for all $\mathbf{x} \ne \mathbf{x}_e$, and $\dot L_1(\mathbf{x}) \le 0$, so (9) is a Lyapunov function that guarantees stability of (4). (See Note 7.4.)

---

## 3. Case 2: stationary obstacles (Section IV)

The configuration space contains $m \in \mathbb{N}$ stationary obstacles.

**Definition 4.1 (obstacle).** Obstacle $k$ is a disk with center $(o_{k1}, o_{k2})$ and radius $r_{O_k}$:

$$O_k = \left\{ (z_1, z_2) \in \mathbb{R}^2 : (z_1 - o_{k1})^2 + (z_2 - o_{k2})^2 \le r_{O_k}^2 \right\}. \tag{13}$$

**Obstacle avoidance** ($i \in \{1, \dots, n\}$, $k \in \{1, \dots, m\}$):

$$W_{ik}(\mathbf{x}) = \frac{1}{2} \left[ (x_i - o_{k1})^2 + (y_i - o_{k2})^2 - (r_{O_k} + r_a)^2 \right]. \tag{14}$$

### Lyapunov function

With $\lambda_{ik} > 0$:

$$L_2(\mathbf{x}) = \alpha T(\mathbf{x}) + \sum_{i=1}^{n} T(\mathbf{x}) \left( \gamma_i R_i(\mathbf{x}) + \sum_{\substack{j=1 \\ j \ne i}}^{n} \frac{\beta_{ij}}{Q_{ij}(\mathbf{x})} \right) + \sum_{i=1}^{n} \sum_{k=1}^{m} \lambda_{ik} \frac{T(\mathbf{x})}{W_{ik}(\mathbf{x})}. \tag{15}$$

It is positive over the domain

$$D_2(L_2) := \left\{ \mathbf{x} \in \mathbb{R}^{2n} : Q_{ij}(\mathbf{x}) > 0,\; W_{ik}(\mathbf{x}) > 0,\; \forall\, i, j \in \{1, \dots, n\},\; i \ne j,\; k \in \{1, \dots, m\} \right\}.$$

At $\mathbf{x} = \mathbf{x}_e$, $L_2(\mathbf{x}_e) = 0$, because there $(x_C, y_C) = (a, b)$.

### Gradients (as printed)

$$\begin{aligned}
f_{2_i}(\mathbf{x}) &= \frac{1}{n} \sum_{i=1}^{n} \left[ \frac{1}{n} \sum_{i=1}^{n} (x_i - a) \right] \left[ \frac{\alpha}{n} + \gamma_i R_i(\mathbf{x}) + \sum_{\substack{j=1 \\ j \ne i}}^{n} \frac{\beta_{ij}}{Q_{ij}(\mathbf{x})} + \sum_{k=1}^{m} \frac{\lambda_{ik}}{W_{ik}(\mathbf{x})} \right] \\
&\quad + \gamma_i T(\mathbf{x}) (x_i - x_C) - 2 \sum_{\substack{j=1 \\ j \ne i}}^{n} \beta_{ij} \frac{T(\mathbf{x})}{Q_{ij}^2(\mathbf{x})} (x_i - x_j) - \sum_{k=1}^{m} \lambda_{ik} \frac{T(\mathbf{x})}{W_{ik}^2(\mathbf{x})} (x_i - o_{k1})
\end{aligned} \tag{16}$$

and

$$\begin{aligned}
g_{2_i}(\mathbf{x}) &= \frac{1}{n} \sum_{i=1}^{n} \left[ \frac{1}{n} \sum_{i=1}^{n} (y_i - b) \right] \left[ \frac{\alpha}{n} + \gamma_i R_i(\mathbf{x}) + \sum_{\substack{j=1 \\ j \ne i}}^{n} \frac{\beta_{ij}}{Q_{ij}(\mathbf{x})} + \sum_{k=1}^{m} \frac{\lambda_{ik}}{W_{ik}(\mathbf{x})} \right] \\
&\quad + \gamma_i T(\mathbf{x}) (y_i - y_C) - 2 \sum_{\substack{j=1 \\ j \ne i}}^{n} \beta_{ij} \frac{T(\mathbf{x})}{Q_{ij}^2(\mathbf{x})} (y_i - y_j) - \sum_{k=1}^{m} \lambda_{ik} \frac{T(\mathbf{x})}{W_{ik}^2(\mathbf{x})} (y_i - o_{k2}).
\end{aligned} \tag{17}$$

### Velocity controllers

$$\dot L_2(\mathbf{x}) = \sum_{i=1}^{n} \left[ f_{2_i}(\mathbf{x}) \cdot v_i + g_{2_i}(\mathbf{x}) \cdot w_i \right].$$

$$v_i = -\mu_i f_{2_i}(\mathbf{x}), \qquad w_i = -\varphi_i g_{2_i}(\mathbf{x}), \tag{18}$$

so that, for all $\mathbf{x} \in D_2(L_2)$,

$$\dot L_2(\mathbf{x}) = -\sum_{i=1}^{n} \left[ \frac{v_i^2}{\mu_i} + \frac{w_i^2}{\varphi_i} \right] \le 0.$$

### Stability claim (as stated)

$L_2(\mathbf{x}_e) = 0$, $L_2(\mathbf{x}) > 0$ for all $\mathbf{x} \ne \mathbf{x}_e$, and $\dot L_2(\mathbf{x}) \le 0$, so (15) is a Lyapunov function that guarantees stability of (4).

---

## 4. Nonholonomic car-like vehicles (Section VI)

The state is extended to include heading: $\mathbf{x}_i := (x_i, y_i, \theta_i) \in \mathbb{R}^3$, $\mathbf{x} := (\mathbf{x}_1, \dots, \mathbf{x}_n) \in \mathbb{R}^{3n}$, $\mathbf{x}_0 := (\mathbf{x}_1(0), \dots, \mathbf{x}_n(0)) \in \mathbb{R}^{3n}$. Lyapunov function (15) is reused.

**Kinematics** (rear-wheel driven, front-wheel steering, steering angle $\phi_i$; Fig. 6):

$$\left.\begin{aligned}
\dot x_i &= v_i \cos\theta_i - \tfrac{\eta}{2} w_i \sin\theta_i, \\
\dot y_i &= v_i \sin\theta_i + \tfrac{\eta}{2} w_i \cos\theta_i, \qquad \dot\theta_i = w_i,
\end{aligned}\right\} \tag{19}$$

**Steering control laws**, with $\kappa_i$ "some arbitrary continuous positive function of $x_i$ and $y_i$" and $f_{2_i}, g_{2_i}$ from (16)–(17):

$$\left.\begin{aligned}
v_i &:= -\kappa_i \left( f_{2_i}(\mathbf{x}) \cos\theta_i + g_{2_i}(\mathbf{x}) \sin\theta_i \right), \\
w_i &:= \frac{2\kappa_i}{\eta} \left( f_{2_i}(\mathbf{x}) \sin\theta_i - g_{2_i}(\mathbf{x}) \cos\theta_i \right),
\end{aligned}\right\} \tag{20}$$

**Resulting closed loop** (from substituting (19) into the time derivative of (15)):

$$\left.\begin{aligned}
\dot x_i &= -\kappa_i f_{2_i}(\mathbf{x}), \qquad \dot y_i = -\kappa_i g_{2_i}(\mathbf{x}), \\
\dot\theta_i &= \frac{2\kappa_i}{\eta} \left( f_{2_i}(\mathbf{x}) \sin\theta_i - g_{2_i}(\mathbf{x}) \cos\theta_i \right)
\end{aligned}\right\} \tag{21}$$

The first two equations govern positions; the third governs orientation.

**Maximum velocities.** For any real $\chi > 0$, from (20):

$$\left.\begin{aligned}
|v_i| &\le \kappa_i \left( \chi + |f_{2_i}(\mathbf{x})| + |g_{2_i}(\mathbf{x})| \right), \\
|w_i| &\le \frac{2\kappa_i}{\eta} \left( \chi + |f_{2_i}(\mathbf{x})| + |g_{2_i}(\mathbf{x})| \right).
\end{aligned}\right\} \tag{22}$$

With $v_{\max} := \max_{i \in \mathbb{N}} |v_i|$ the maximum translational speed, the first inequality of (22) gives

$$\kappa_i := \frac{v_{\max}}{\chi + |f_{2_i}(\mathbf{x})| + |g_{2_i}(\mathbf{x})|}. \tag{23}$$

**Maximum steering angle.** Let $\phi_{\max} := \max_{i \in \mathbb{N}} |\phi_i|$, $0 < \phi_{\max} < \pi/2$. Then

$$|v_i| \le v_{\max} \quad \text{and} \quad v_i^2 \ge \rho^2 w_i^2, \tag{24}$$

where $\rho := \eta / \tan\phi_{\max}$. From (24):

$$|w_i| \le |v_i / \rho| \le v_{\max} / |\rho|. \tag{25}$$

From (22), (23) and (25): $|w_i| \le 2\kappa_i (\chi + |f_{2_i}(\mathbf{x})| + |g_{2_i}(\mathbf{x})|)/\eta$ and $|w_i| \le v_{\max} (\chi + |f_{2_i}(\mathbf{x})| + |g_{2_i}(\mathbf{x})|)/|\rho|$. Letting $|\rho| = \eta/2$ gives $\tan\phi_{\max} = 2$, so

$$\phi_{\max} = \tan^{-1} 2.$$

**Vehicle geometry (Fig. 6):** heading $\theta_i$, steering angle $\phi_i$, reference point $(x_i, y_i)$, dimensions $l$, $\eta$, $\epsilon_1$, $\epsilon_2$, and $r_v$, the radius of the circle enclosing the vehicle. Of these, only $\eta$ appears in the equations.

---

## 5. Parameters stated in the text

| Example | Agents | $\alpha$ | $\gamma_i$ | $\beta_{ij}$ | $\lambda_{ik}$ | $\mu_i,\ \varphi_i$ | Section / figure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5.1 Parallel formation | 10 point | 1 | 1 | 50 | none | $\varphi_i = \mu_i = 0.001$ | V-A, Figs. 1–2 |
| 5.2 Emergent leader | 20 point | 1 | 1 | 10 | none | "$\varphi_i = \mu_i$ are randomized between 0.001 to 0.003" | V-A, Fig. 3 |
| 5.3 Split and rejoin | 15 point | 1 | 1 | 50 | 100 | $\varphi_i = \mu_i = 0.001$ | V-B, Figs. 4–5 |
| 7.1 Tunnelling | 10 cars | 1 | 1 | 50 | 100 | not stated (cars use $\kappa_i$, eq. 23) | VII-A, Figs. 7–8 |

**Car parameters (Section VII), used for every vehicle:** $l = 1$, $\eta = 2$, $\epsilon_1 = \epsilon_2 = 0.1$, $r_v = 1.25$, $v_{\max} = w_{\max}$, $v_{\max} = 1.8$, $\chi = 1$.

**Stated in the text but without values:** "Parameters and initial configurations are randomized in our algorithms." The paper gives no numbers for $r_a$, $r_\tau$, the target $(a, b)$, obstacle positions or radii, initial positions, or simulation length.

**Times shown in the figures:** Fig. 1 shows positions at $t = 17$ and final positions. Fig. 2 plots $L_1$ for $t \in [0, 2]$ and speeds for $t \in [0, 60]$. Fig. 5 snapshots are at $t = 8, 13, 23, 33$, and Fig. 8 snapshots at $t = 42, 50, 60, 70$.

---

## 6. Positions read from the figures (ours, approximate)

These are **our measurements**, not values from the paper. Obstacle centers and radii were measured from figure pixels; targets and centroid start points were read by eye. Expect errors of about ±2 units. Axes are $z_1$ (x) and $z_2$ (y).

| Example | Target $(a, b)$ | Centroid start (where the dashed path begins) | Obstacles $(o_{k1}, o_{k2})$ | Obstacle radius $r_{O_k}$ |
| --- | --- | --- | --- | --- |
| 5.1 (Fig. 1) | $\approx (72, 120)$ | $\approx (49, 30)$ | none | none |
| 5.2 (Fig. 3) | $\approx (79, 120)$ | $\approx (57, 37)$ | none | none |
| 5.3 (Fig. 4) | $\approx (47, 120)$ | $\approx (56, 33)$ | $(19, 78)$, $(49, 79)$, $(71, 70)$, $(97, 83)$ | $\approx 4$–$5$ |
| 7.1 (Fig. 7) | $\approx (76, 117)$ | $\approx (54, 40)$ | $(23, 56)$, $(45, 59)$, $(47, 53)$, $(57, 68)$, $(74, 77)$, $(77, 71)$, $(85, 40)$, $(60, 28)$ | $\approx 4$–$5$ |

In Fig. 7, $(45, 59)$/$(47, 53)$ and $(74, 77)$/$(77, 71)$ are overlapping pairs; their centers are by-eye splits of one merged blob. Initial agent positions spread over roughly $z_1 \in [10, 100]$, $z_2 \in [5, 65]$ in all four figures.

---

## 7. Implementation notes (ours)

**7.1 Read the first term of (10), (11), (16) and (17) as a sum over all agents.** The summation index $i$ is reused inside the brackets. The intended meaning (checked numerically against finite differences of (15)) is

$$\frac{1}{n} \sum_{k=1}^{n} (x_C - a) \left[ \frac{\alpha}{n} + \gamma_k R_k + \sum_{j \ne k} \frac{\beta_{kj}}{Q_{kj}} + \sum_{l=1}^{m} \frac{\lambda_{kl}}{W_{kl}} \right] = \frac{x_C - a}{n} \left[ \alpha + \sum_{k=1}^{n} \Big( \gamma_k R_k + \sum_{j \ne k} \frac{\beta_{kj}}{Q_{kj}} + \sum_{l=1}^{m} \frac{\lambda_{kl}}{W_{kl}} \Big) \right],$$

using $\frac{1}{n}\sum_i (x_i - a) = x_C - a$. This term is the same for every agent. Holding $i$ fixed inside the bracket instead gives a gradient that is off by more than 100% in our check.

**7.2 The printed gradient is exact only for uniform $\gamma_i$ and symmetric $\beta_{ij}$.** The exact gradient of (15) with respect to $x_i$ is

$$\frac{\partial L_2}{\partial x_i} = \frac{x_C - a}{n} \Big[ \cdots \Big] + T \Big[ \gamma_i (x_i - x_C) - \frac{1}{n} \sum_{k=1}^{n} \gamma_k (x_k - x_C) \Big] - T \sum_{j \ne i} \frac{\beta_{ij} + \beta_{ji}}{Q_{ij}^2} (x_i - x_j) - T \sum_{l=1}^{m} \frac{\lambda_{il}}{W_{il}^2} (x_i - o_{l1}),$$

with $[\cdots]$ as in 7.1, and similarly for $y_i$. The extra $\gamma_k$ term vanishes when all $\gamma_k$ are equal, because $\sum_k (x_k - x_C) = 0$. The $\beta$ term reduces to the printed $2\beta_{ij}$ when $\beta_{ij} = \beta_{ji}$. In our check, the printed formula's relative error was $6 \times 10^{-9}$ for the paper's settings, $4 \times 10^{-2}$ with random $\gamma_i$, and $4 \times 10^{-4}$ with asymmetric $\beta_{ij}$. All the paper's examples use $\gamma_i = 1$ and constant $\beta_{ij}$, so they are unaffected, but $\dot L \le 0$ is only guaranteed with the exact gradient.

**7.3 Car-model details.**
- **Which radius goes into $Q_{ij}$ and $W_{ik}$ is not stated.** Equations (8) and (14) use $r_a$; $r_v = 1.25$ (the enclosing circle) is the natural choice for cars.
- **$\kappa_i$ depends on the state** through (23), although Section VI calls it a function of $x_i$ and $y_i$. Equation (21) still gives $\dot L_2 = -\sum_i \kappa_i (f_{2_i}^2 + g_{2_i}^2) \le 0$, since $\kappa_i > 0$.
- **Example 7.1 gives no $\mu_i$ or $\varphi_i$,** because they are not used for cars.
- **The heading does not enter $L_2$,** so $\theta_i$ only appears in (19)–(21).

**7.4 $L$ is not positive definite about a single point.** $T = 0$ whenever the centroid is at $(a, b)$, whatever the agents' arrangement, so $L_1 = L_2 = 0$ on that whole set, not only at $\mathbf{x}_e$. Also, $\dot L \le 0$ gives stability but not convergence on its own. LaSalle's invariance principle (Khalil §4.2) is the natural tool to tighten both claims.

**7.5 Unspecified values we must choose and report:** $r_a$, $r_\tau$, the targets, obstacle layouts, initial conditions and simulation length (see Sections 5–6). Example 5.2 is ambiguous on whether $\varphi_i$ is drawn separately from $\mu_i$ or set equal to it.
