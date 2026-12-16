# 02. Fields, commitments and masks

[Specification](../../SPEC.md)  /  Previous · [Statement and threat model](01-statement-and-threat-model.md)  /  Next · [Security accounting](03-pq-qrom-security-accounting.md)

A polynomial commitment lets a verifier check a value derived from a large table while reading only a small part of its encoding. Three different arguments are needed. First, field arithmetic must express the intended integer identities. Second, openings must bind to the registered encoding. Third, a confidential protocol must hide everything beyond the public statement.

The public [BF16 session](../verification.md) uses degree-16 challenges and public openings. Sections 5 and 6 describe the additional privacy construction, including partial results. The [formal registry](../../formal/README.md) tracks what remains to prove.

## 1. Integers and the Circle

### 1.1 When the integer check is faithful

Let $p = 2^{31}-1 = 2{,}147{,}483{,}647$. Oboro uses the centered range $[-H,H]$ with $H=2^{30}-1=1{,}073{,}741{,}823$. For an integer residual $f(w)$, bound its maximum over **enforced** witness ranges and require

$$
2\max_w |f(w)| < p \quad\Longleftrightarrow\quad \max_w |f(w)|\leq H.
$$

Call `check_integer_span` on that bound before relying on a field equality. Both the operands and the claimed result enter the bound. A test on honest inputs cannot replace a bound on all admitted witnesses.

For example, $255+256\cdot8{,}388{,}607=p$ passes a zero test in M31. The signed i16 decomposition bounds the digit to $[-256,255]$ and the quotient to $[-128,127]$, which excludes this witness. Also forbid uncoupled range checks across two primes and requantization shifts of 31 or more. In M31, $2^{31}=1$. [Constructive controls](../../crates/oboro/tests/negative_controls.rs)

### 1.2 Why use the Circle?

The multiplicative group of M31 has order $p-1$, with only one factor of two. The unit circle $x^2+y^2=1$ over the same field has order $p+1=2^{31}$. It supplies the nested power-of-two domains needed by the transforms.

Away from $(-1,0)$, use the parameterization

$$
t=\frac{y}{1+x}, \qquad
(x,y)=\left(\frac{1-t^2}{1+t^2},\frac{2t}{1+t^2}\right).
$$

Since $p$ is 3 modulo 4, $1+t^2$ never vanishes in M31. For dyadic coefficient width $C$, clearing the denominator to power $C/2$ gives degree at most $C$. On the standard odd coset of size $N>C$, the resulting distance bound is $D=N-C$. The [finite checks and tightness argument](../../formal/README.md#assumptions-behind-the-finite-results) explain why substituting the Reed-Solomon distance $N-C+1$ would overstate the guarantee.

## 2. Challenge fields

Store a base-field element in four bytes. Sample challenges and perform protocol reductions in the extension selected by the profile. The field has $p^d$ elements. To avoid understating the error, the [numerical bound](../../crates/oboro-pcs/src/udr.rs) divides by the conservative lower bound $2^{31d}(1-d\cdot 2^{-31}) \le p^d$ and rounds the result up.

| Field | Defining relation over its parent | Base limbs | Role |
| :--- | :--- | ---: | :--- |
| CM31 | $i^2=-1$ over M31 | 2 | Quadratic tower |
| QM31 | $u^2=2+i$ over CM31 | 4 | Common coefficient field |
| OM31 | $v^2=u$ over QM31 | 8 | Intermediate extension |
| 12-M31 | $w^3=u$ over QM31 | 12 | World B integer profile |
| 16-M31 | $z^4=u$ over QM31 | 16 | Separate integer profile and public BF16 opening arithmetic |

The norm of $u$ down to M31 is 5. Modulo $p$, $5^{(p-1)/3}=1{,}513{,}477{,}735$ and $5^{(p-1)/2}=-1$. These tests rule out the cube and square residues that would invalidate the extensions.

The degree-12 product evaluates quadratic polynomials over QM31 at $0,1,-1,2,\infty$. With nine base products per QM31 multiplication this uses 45 variable products, plus interpolation and constant scaling. In power order, $w^6=2+i$. The real coefficients occupy limb indices 0, 4, 8, 2, 6, 10 and the imaginary coefficients the corresponding odd indices. A high term $a+bi$ reduces to $(2a-b)+(a+2b)i$.

The [degree-16 implementation](../../crates/oboro-core/src/field/ext16.rs) evaluates cubics at seven points, including $-2$ and $1/2$, for 63 variable base products. These are arithmetic counts. They omit data movement, additions and scheduling.

## 3. Checking a committed table

### 3.1 From coefficients to one evaluation

At level $i$, reshape a table into $R_i=2^{\ell_i}$ rows and $C_i=2^{m_i}$ columns. Treat each row as Circle coefficients. Pad to length $N_i=2^{m_i+b_i}$ and run one forward transform per active row. Commit to encoded columns, so one authentication path can cover the same position in every row.

At point $P_j=(x_j,y_j)$ the public generator vector factors into a tensor product.

$$
g_j=(1,y_j)\otimes(1,v_1(x_j))\otimes\cdots\otimes(1,v_{m_i-1}(x_j)).
$$

Its multilinear extension at $r$ costs $O(m_i)$ extension operations.

$$
\widetilde g_j(r)=(1-r_0+r_0y_j)\prod_{h=1}^{m_i-1}(1-r_h+r_hv_h(x_j)).
$$

The verifier still needs a proof of the inner product with the folded vector. A simple example shows why. Reshape $(-32768,1,0,0)$ into two width-two rows. Column zero vanishes on the four-point domain, yet the eight-point encoding at index zero is 978559605. Equal indices on different domains do not establish equality. The [recursive verifier](../../crates/oboro-pcs/src/interlevel.rs) checks the reduction between levels and the terminal evaluation.

### 3.2 Policy 3 and the error terms

For each level choose $e_i=\lfloor(D_i-1)/3\rfloor$. This keeps $e_i<D_i/3$ strictly. For $C=2,N=4$, for instance, the word $y-32768$ has weight two. The [linear-code bound in Ligerito](https://angeris.github.io/papers/ligerito.pdf#page=4) applies within the specified radius.

Three terms illustrate the accounting. The first is independent of the query count. The other two bound sampling failure in the far and near cases, with $e_c$ the certification radius.

$$
\begin{aligned}
\varepsilon_{\text{prox},i}&=\frac{2\ell_i(e_i+1)}{|K|},\\
\varepsilon_{\text{far},i}&=\left(\frac{N_i-e_i-1}{N_i}\right)^{q_i},\\
\varepsilon_{\text{near},0}&=\left(\frac{N_0-D_0+e_c}{N_0}\right)^{q_0}.
\end{aligned}
$$

The matrix fixture checks a model projection and three witness projections with shared mask challenges. Its numerical accounting applies table by table. Extending an independent tensor-folding result to those coupled projections remains a separate proof obligation.

### 3.3 Why query counts alone are insufficient

The following parameter studies cover the sampling term only. They are useful for reproducing historical cost models.

| Geometry | Certification | Opening | Recursive |
| :--- | ---: | ---: | ---: |
| Fresh witness, $N_0=2^{23}$, rate 3/4 | 2,868 | 1,369 | 868 |
| Rate 1/2 comparison at 328 bits | 1,247 | 561 | 791 |
| Model, $C_0=2^{18}$, $b=1$ | 1,369 | 616 | 868 |
| Model, $C_0=2^{18}$, $b=2$ | 868 | 360 | 868 |

Under World B QROM lifting ($Q_{\text{RO}} = 2^{100}, Q_{\text{sess}} = 2^{20}, C_{\text{lift}} = 8$), the verifier requires the independent budget $\varepsilon_{\text{PCS}} \le 2^{-360}$. Taking even $\ell_0=1$, the stated proximity terms for the rate-`3/4` witness and the two model geometries are $1398102/(2^{31}-1)^{12}$, $174764/(2^{31}-1)^{12}$ and $524288/(2^{31}-1)^{12}$. Each already exceeds $2^{-360}$. Consequently those `12-M31` profiles cannot qualify under this bound by increasing the query counts. [RFC-0003, §3](../rfcs/RFC-0003-circle-ligerito-policy3-pcs.md)

The [admission policy](../../crates/oboro-pcs/src/udr.rs) excludes Johnson-radius and capacity proximity conjectures and the Q39 half-distance setting. See [Policy 3](../rfcs/RFC-0003-circle-ligerito-policy3-pcs.md) for the code-specific premises.

## 4. Authenticating columns

### 4.1 Deduplicating Merkle paths

In a depth-23 tree, 1,369 separate paths would contain 31,487 sibling hashes. Many share ancestors. The fixed [Q44 codec](../../crates/oboro-pcs/src/merkle_q44.rs) represents the frontier with a 4,096-bit bitmap plus an eight-byte count. This costs 520 bytes per segment at that geometry. The verifier regenerates the query indices from the transcript and checks the frontier. Compact variants have their own framing.

### 4.2 Salts and binding

Every salted Merkle leaf uses a fresh 64-byte cryptographic salt. Bind the source and level, then absorb the corresponding root before sampling its column indices. An authentication path proves membership under that root. It does not certify the origin of the registered coefficients.

### 4.3 `r_0` virtual zero-padding (`VZP`) and slack-packed fresh mode

Virtual zero-padding commits to the active rows, $R_{\text{act}}=R_{\text{data}}+R_{\text{mask}}$. Remaining rows through the padded height are fixed zeros. They require neither a transform nor leaf hashing. The 128-byte `OBORO-VZP1` prefix binds the source and row count.

When the gap between the data height and its next power of two fits all mask rows, use that gap. For extension dimension $d$, the planned top rank uses $k_{\text{top}}=\lceil\log_2 d\rceil+1$. Counting trailing zero bits in 12 would reserve too little.

## 5. Repeated openings and privacy

The following arguments concern a proposed hiding commitment. The public BF16 experiments disclose openings. In this section $D$ denotes extension dimension when counting random rows, distinct from code distance in section 3.

### 5.1 Row blinding and cumulative source openings

The model plan reserves $(1+P)D$ random base-field rows, with $D$ rows for registration and another $D$ per online epoch. For 12-M31, $D=12$ and the required row-combination rank after $k$ epochs is $12(1+k)$. Epoch counters charge aborted runs that may have exposed a column. Column hiding requires a separate mask in each source row. When a single row commitment serves registration and $P$ epochs, a conservative upper bound on the number of distinct opened columns is $q_{\rm cert}+Pq_{\rm open}$. The planning rule rounds this up to a positive odd capacity.

$$
u=q_{\rm cert}+Pq_{\rm open},\qquad r_{\rm rand}=u+((u+1)\bmod 2).
$$

V1 puts the message first and its odd randomizer tail directly after it. The V1 validator checks parity and capacity. A 1,500-cell message and 129 masks occupy 1,629 coefficient slots. On the 16-point odd coset over the field of order 31, the aligned-tail experiment examines 26,316 matrices at widths 2 through 7. At even widths 2, 4 and 6, respectively 8/120, 116/1,820 and 504/8,008 subsets have rank one below the width. All tested matrices at odd widths 3, 5 and 7 have full rank. The prefix proof below extends to aligned high slots when $b_{s+j}(P)=b_s(P)b_j(P)$ throughout the block and $b_s(P)\ne0$ on the domain. Other suffix offsets require their own rank argument. [Finite rank checks](../../formal/finite_checks/poles_and_circle.py)

#### Provisional mask-prefix layout

For a row of capacity $C\le N$ on a standard $N$-point Circle coset, choose a positive odd $r=2k+1$ and message length $L$ with $r+L\le C$. The physical coefficients are $(\rho_0,\ldots,\rho_{r-1},m_0,\ldots,m_{L-1},0,\ldots,0)$, where each row draws its own independent uniform $\rho\in\mathbb F_p^r$. A logical claim $\langle w,m\rangle$ uses the physical weight vector $(0^r,w,0^{C-r-L})$, including when the weights are in an extension field. A private inference format adopting this layout must bind the placement and dimensions in both registration and verification.

**Prefix rank.** For any $t\le r$ distinct coset points, evaluating the first $r$ basis functions gives a $t\times r$ matrix of rank $t$ over $\mathbb F_p$. In the coefficient order of §3.1, $b_{2n}=P_n(x)$ and $b_{2n+1}=yP_n(x)$. Each successive x-projection has twice the degree of the preceding one and nonzero leading coefficient. Starting from $v_1=x$, the product selected by the bits of $n$ therefore has degree exactly $n$. By triangular change of basis the prefix spans $A(x)+yB(x)$ with $\deg A\le k$ and $\deg B\le k-1$ (for $k=0$, only constants occur).

Over $\mathbb F_{p^2}$ put $z=x+iy$, with $i^2=-1$. Each point gives a distinct nonzero $z$ and $z^{-1}=x-iy$. For $0\le j\le k$, expanding $(x\pm iy)^j$ and replacing $y^2$ by $1-x^2$ expresses each $z^{\pm j}$ in the prefix span. Multiplication by the nonzero row factor $z^k$ thus gives columns spanning the evaluations of $1,z,\ldots,z^{2k}$. The first $t$ powers have a nonsingular Vandermonde matrix on these points. Rank is unchanged by scalar extension, so the base-field evaluation matrix has full row rank.

**Opening distribution.** Fix the message and the ordered distinct positions $Q$ disclosed from this row over its lifetime. Write the opened values as $A_Q\rho+B_Qm$, where $A_Q$ and $B_Q$ select the mask and message columns of the generator. If $|Q|=t\le r$, each value vector has exactly $p^{r-t}$ mask preimages. For a message change $\Delta m$, surjectivity gives $h$ with $A_Qh=-B_Q\Delta m$. Translation $\rho\mapsto\rho+h$ preserves every opening jointly and is a bijection on uniform tapes. Repeated positions give the same value. With fresh independent masks in separate rows the row distributions multiply. The row encoder uses rejection sampling to remove field-reduction bias. Its exact counting argument assumes independent uniform source words. The deployed OS-seeded HMAC stream expands a finite seed and requires a separate computational argument.

For adaptive queries chosen solely from earlier source openings and independent verifier coins, each previously unseen position is conditionally uniform up to the cumulative limit. This follows by conditioning the joint uniform law on the earlier distinct answers along each fixed query path. Retries, registration and all epochs using the same tape share that limit. Prior claims or commitments can condition the tape further. For linear prior observations $D\rho+Em$, the same translation must also satisfy $Dh=-E\Delta m$ for each allowed message change. Salted Merkle roots and paths, Fiat-Shamir choices based on those roots, coupled PSC folds and other masked claims need a joint simulation under the threat model before this algebraic opening result can support a confidential inference proof. [Threat model, §2.2](01-statement-and-threat-model.md#22-a-curious-or-adaptive-verifier)

#### One supplied model fold at level zero

The V2 auxiliary model-fold verifier checks a previously supplied coefficient row and sampled columns of the original registered source. Write each physical data row as `P_i = (rho_i, M_i, 0)`, in mask-prefix order. For the selected epoch, the `D` separate base-field PSC rows pack into one extension row `C_e`. Its prefix and message coordinates must be independently uniform across all limbs and positions. Its padding is zero. Every other registration and online PSC block uses independent randomness. The supplied coefficient row is `U_e = sum_i lambda_i P_i + y_e C_e`, with public high-output-bit equality weights and nonzero `y_e`. A sampled salted original leaf contains the code symbols of **every** data row and every PSC limb row, including those from other epochs. No separate unmasked projection coefficient occurs in this layout.

For fixed coins and a fixed set of lifetime query positions `Q` within the odd mask-prefix capacity, changes to the hidden data admit a tape translation. For each data row choose a prefix shift so `Enc(delta P_i)[Q]=0` using prefix rank. Hence every directly opened data symbol remains fixed. For each released epoch row translate its PSC tape by `delta C_e = -sum_i lambda_i delta P_i / y_e` at each physical coefficient, splitting the extension shift across its base-field limbs. This leaves the entire supplied `U_e` fixed. Base-linear Circle encoding commutes with packing, so every sampled PSC limb is also unchanged. Unused PSC blocks and zero-padding remain unchanged. The translation is a bijection on independent uniform tapes when each PSC block serves at most one coefficient fold. This is a joint argument for those field values at fixed coins and positions. Authenticating one salted root cannot establish the entropy or freshness of its masks. Commitment digests, Fiat-Shamir-derived observations, registration and all remaining proof messages still require a complete privacy argument.

Two releases with coefficients `y1 != y2` and the same PSC row and projection `A` give `A = (y2*U1 - y1*U2)/(y2-y1)` coefficientwise. An ordinary query counter cannot prevent this disclosure if both release windows fit the column budget. Registration and online epochs each require a distinct PSC block, a lifetime budget covering every opened column under the original model tape, and a rollback-safe one-fold-per-block release policy including partial failures and retries. The auxiliary verifier has no issuance interface or such authority. Its negative controls preserve every sampled data and PSC limb and the complete coupled row under a concrete change of hidden data, and recover the unmasked projection from a reused block. The test data are public.

#### Witness digit and OOD observations

The all-rows version authenticates a supplied model row, all supplied digit rows and the supplied Stele/OOD row at one joint level-zero barrier. Each of the `G*T` base-field digit data rows requires its own hiding prefix. Each digit also has a fresh extension-valued PSC row represented by `D` independent base-field limbs. For fixed time weights and nonzero `r_y`, the preceding translation works separately for each digit group. It preserves the entire masked digit coefficient row and all sampled original data and PSC limbs. The model epoch block has the independent single-use requirement above. Reusing the same digit PSC for two folds can similarly expose an unmasked projection. None of these tapes may be correlated across model, digit, Stele, OOD or token sources without a joint proof.

The verifier also sees sampled code symbols for all `D` limbs of each of the committed Stele row `U` and OOD row `R`, the complete masked coefficient row `U+gamma*R`, and the Section 3 scalar `delta_ood` claimed as `Psi(R)`. Here `Psi` is the linear packed evaluation at the fixed input, digit and PSC coins. The terminal checks enforce their combined equation. A proof of transcript privacy must preserve the separate scalar as well as the coupled coefficients, sampled fields and all prior sumcheck and claim messages. For example, a prefix change can keep every sampled limb fixed after increasing the `u_y1` message coefficient of `U` by one. Taking `delta R = -delta U/gamma` also keeps the entire combined row unchanged, yet changes `Psi(R)` by `-r_y/gamma`. The constructive test exercises this gap using actual Circle coordinates and nonzero extension challenges. It refutes an argument based solely on independent row hiding. A full masking simulation and rollback-protected lifetime issuance remain open. This verifier accepts only previously supplied artifacts and returns counts.

#### Fixed-coin joint algebraic view of one singleton projection

Fix external verifier coins, including the time, output and input coordinates, digit coefficient $\beta$, and nonzero PSC and OOD coefficients $y,\gamma$. Fix a set of sampled Circle points within each fresh tape's prefix budget. Consider only the ordered masked claims, quadratic sumcheck messages, three terminal PSC samples, OOD scalar, complete coupled model/digit/Stele rows and all base-field source symbols at those points. For one degree-two projection and one release of each PSC block, this algebraic view has the same distribution for any two fixed underlying digit and weight tables. The argument assumes fresh independent uniform prefix tapes, full uniform PSC limbs on their occupied coefficients, independent uniform claim and terminal masks, and independent uniform Stele-round coefficients for the Stele and OOD rows on the same homogeneous subspace. The OOD row’s remaining occupied suffix coordinates are also independently uniform. Padding is fixed to zero.

To construct the bijection, first translate each changed data row's prefix with a fixed linear right inverse of its sampled prefix matrix. All its sampled symbols stay fixed. For every digit and the model, translate the corresponding PSC row by the negative change in the full projected data row divided by $y$. This preserves every complete coupled data row and the original PSC symbols.

Let $A_g(X),W(X)$ be the resulting logical multilinear digit and weight projections before PSC masking, and let $a_g$ be the digit-claim mask. In each new tape set $`a'_g=a_g+\sum_{x\in\{0,1\}^m}(A_g(x)W(x)-A'_g(x)W'(x))`$. This preserves each claimed value. The change in $P(X)=(\sum_g\beta^g A_g(X))W(X)+(\sum_g\beta^g a_g)\prod_j X_j$ has zero Boolean sum.

In the Stele representation $S(X)=\sum_i w_i(X_i)\prod_{j>i}X_j$, each $w_i$ has degree two and all its interior constants are fixed to zero. At each round $`i`$, evaluate the difference between the old and current new Boolean-suffix sums of $P+S$ at $X_i=0,1,2$ with the prior coordinates fixed. Add the linear and quadratic coefficients of this difference to $w'_i$. The as-yet unchosen $`w'_j`$ for $`j>i`$ contribute only constants to round $`i`$. Once all pairs of coefficients have been set, adjust the final $`w'_{m-1}`$ constant to restore zero Boolean sum for $S'$. Its coefficient in this sum is the invertible $2^m$. At round zero the combined Boolean sums agree. Two quadratics with the same linear and quadratic coefficients and the same sum of values at zero and one have equal constants. Applying this fact after each fixed input challenge proves equality of all three samples at every round. No input coordinate or digit coefficient is divided out.

The terminal PSC polynomials now agree at zero. Translate the two independent $Y,Y^2$ mask coefficients by the linear and quadratic coefficients of the remaining terminal polynomial difference. All three terminal samples agree. At $Y=y$ the masked digit and weight rows agree, so the terminal equation gives $\Psi(U')=\Psi(U)$ for the packed Stele/claim/PSC row. Translate its physical prefix to keep every sampled $U$ limb fixed. Set $R'=R-(U'-U)/\gamma$ over **all** physical coefficients. Both Stele parts were homogeneous, so the new OOD row remains in its allowed subspace. Zero padding, each sampled $R$ limb, the entire row $U+\gamma R$, and the scalar $\Psi(R)$ all stay fixed.

This map is invertible. Reversing the change of data reverses each prefix translation and each PSC and claim adjustment. The round and terminal coefficient choices are uniquely determined in that order. The OOD translation then reverses as well. This gives identical counts of uniform tapes for every algebraic view. The constructive test exercises reversible changes to every logical data row with two and four groups in both extension fields. It compares all displayed field vectors and sampled base limbs, including at Boolean coordinates and $\beta=0$.

The experiment fixes its coins independently of commitments. It omits commitment roots, authentication-path hashes, earlier or later proof groups, and repeated use of a mask block. Actual Fiat-Shamir coins depend on committed tapes. Equality of this algebraic marginal alone supplies neither a simulation of that interaction nor a confidentiality verdict for any complete proof.

#### Detached client token rows

The detached-token singleton adds four complete coefficient rows `U_i = X_i + y*C_i` for the committed active flag, completion flag, checked flag and token ID. Here `X_i` is the base-field client row, including its original per-role random prefix. Each `C_i` is a **separate** extension-valued row, uniformly random on every occupied physical coefficient, including that prefix. All these blocks are independent of every digit, matrix, Stele and OOD mask. A single shared query set samples all four `X_i` and every base limb of the corresponding `C_i` from the two original trees.

In the fixed-coin experiment above, change each logical client stream to another permitted stream in the same public bucket. For each role choose a fixed right inverse of its sampled prefix matrix and translate its original prefix to make every sampled `X_i` symbol unchanged. The odd-prefix full-rank premise covers the union of disclosed indices across that tape's lifetime. Set `C'_i = C_i - (X'_i-X_i)/y` on all physical coefficients. Padding stays zero. The full row `U_i`, its masked MLE at the public time point and every sampled limb of `C_i` stay fixed. These independent translations compose with the preceding singleton bijection. The constructive test changes all four roles, checks every observed limb at three distinct Circle points including a conjugate pair, and recovers the original tapes under the inverse translation.

Every `C_i` requires a single projection over its physical lifetime. Sharing one between two roles reveals their difference. Two projections `U=X+y*C`, `V=X+z*C` of the same block for distinct `y,z` reveal `X=(z*U-y*V)/(z-y)`, even if the client source still has raw query capacity. Disjoint authenticated offsets enforce the assignment. A receiver cannot establish entropy independence, trusted operation of the issuer, or absence of reuse under another commitment. An implementation with a seeded CSPRNG has computational pseudorandomness. The fixed-coin, independent-uniform experiment excludes commitment roots, adaptive Fiat-Shamir coins and authentication-path hashes; it gives no whole-proof simulator or admission bound.

### 5.2 Rotation across epochs

The proposed schedule uses a working commitment for $P=64$ epochs, then checks that its replacement represents the same registered weights. The masked cross-commitment relation combines a row evaluation and a binding check.

```math
(1 - w_{\text{bind}})\,\widetilde{\text{eq}}(r_{\text{row}})^\top \big(W^{(k)} - W^{\text{reg}}\big) + w_{\text{bind}}\big(S_k^{(\text{bind})} - S_{\text{reg},k}\big) = 0
```

The binding weight must be sampled in the specified extension field. A toy field of size three admits constant-shift cancellation at $w_{\text{bind}}=2=1/2$. This schedule requires a separate [rollback-resistant store](13-security-engineering.md). Unlimited openings, sometimes called W-shield, remain outside the release target.

## 6. Hiding virtual evaluations

A virtual column exists as a formula over committed data. Materializing it as another table adds a commitment and changes the memory cost. Sending its raw evaluation exposes information. The confidential design masks both the sumcheck and its endpoints.

### 6.1 Stele-U round masks

Let $D_j$ be the maximum exponent in round $j$, and let $d_j=D_j+1$ be its coefficient width. The prover commits the separable polynomial

$$
U(X)=\sum_{\ell=0}^{k-1} w_\ell(X_\ell)\prod_{j>\ell}\psi_j(X_j),\qquad w_{\ell<k-1,0}=0,\quad \phi_j(\psi_j)=1.
$$

A Plain round uses $\phi(g)=g(0)+g(1)$ and $\psi=X$. Equality uses $\phi(g)=(1-z)g(0)+zg(1)$ and $\psi=1$. AtZero uses $\phi(g)=g(0)$ and $\psi=1$. Fixing the interior constants leaves $1+\sum_j(d_j-1)$ scalars. For 28 quadratic rounds this is 57 scalars, or 56 after fixing the homogeneous sum. The initial sum is computed recursively with $s_k=0$ and $s_i=\phi_i(w_i)+\phi_i(1)s_{i+1}$. Both the packed mask and its independently sampled OOD row satisfy $s_0=0$. The prover absorbs the OOD evaluation before drawing its nonzero mask combiner. Packed fold masks require `mask_log_n >= 7`. [RFC-0004 §1](../rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md)

### 6.2 PSC endpoint masks

Append an auxiliary variable $Y$ checked at zero. Use linear factors $F_j(Y)=F_{\text{mid},j}+c_jY$. For a gate $S$ the planned count is $1+\sum_j(d_j-1)+\deg(S)+S.\text{shown}$ extension scalars. Examples are nine for degree-three RMSNorm, eight for `silu_q` and six for `exp_q`. Send a virtual evaluation only as $m_v=\widetilde v(r^*)+r_{\text{psc},v}$ and reconcile it with the committed masks.

### 6.3 One coupled fold

The [mask ledger](../../crates/oboro-pcs/src/mask_ledger.rs) rejects double reads, unregistered slots, unconsumed obligations and cross-epoch reuse. A commitment seals its slots and permits one consuming read. Mask rounds require zero grinding.

A partial fold at level zero must include the PSC mask row. For two data rows, use weights $`(1-r_k^*,r_k^*,1)`$ on data, data and mask. The result is

```math
u_{1,g} = \Big((1 - r_k^*) d_g[0] + r_k^* d_g[1] + r_{\text{psc},g},\; (1 - r_k^*) rv_{g,0} + r_k^* rv_{g,1} + rv_{g,\text{psc}}\Big)
```

The column check is $\sum_r w_r c_{g,r}[q_{\text{col}}]=\mathsf{MDS}(u_{1,g})[q_{\text{col}}]$. Omitting the mask row reveals the unblinded partial evaluation. The [finite experiment](../rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md#2-coupled-ligerito-u_1--psc-folding-mf-2) concerns one column. Extending privacy to the complete adaptive view remains open.
