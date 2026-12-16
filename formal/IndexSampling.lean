import Std

/-! Counting lemmas for the public index expansion. In one table, n live
addresses each have M possible outputs, of which b are marked. The last
section counts chains of full independent tables. No quantum assumptions. -/

namespace IndexSampling

private def fall (x : Nat) : Nat → Nat
  | 0 => 1
  | r + 1 => x * fall (x - 1) r

private theorem next (x r : Nat) :
    fall (x + 1) (r + 1) = fall x (r + 1) + (r + 1) * fall x r := by
  induction r generalizing x with
  | zero => simp [fall]
  | succ r ih =>
    cases x with
    | zero => simp [fall]
    | succ y =>
      have h := ih y
      have j : fall (y + 1) (r + 1) = (y + 1) * fall y r := rfl
      change (y + 2) * fall (y + 1) (r + 1) =
        (y + 1) * fall y (r + 1) + (r + 2) * fall (y + 1) (r + 1)
      grind

/-- Sum of f(number of marked draws) with multiplicity over all table fillings. -/
def total (M b : Nat) : Nat → (Nat → Nat) → Nat
  | 0, f => f 0
  | n + 1, f => b * total M b n (fun x => f (x + 1)) + (M - b) * total M b n f

/-- Sum over every vector of n table outputs in the given alphabet, weighting a
vector with f applied to its number of marked entries. -/
def fillings {α : Type} (alphabet : List α) (marked : α → Bool) : Nat → (Nat → Nat) → Nat
  | 0, f => f 0
  | n + 1, f => (alphabet.map fun y =>
      fillings alphabet marked n (fun x => if marked y then f (x + 1) else f x)).sum

private theorem choices {α : Type} (alphabet : List α) (marked : α → Bool) (a b : Nat) :
    (alphabet.map (fun y => if marked y then a else b)).sum =
    (alphabet.filter marked).length * a + (alphabet.length - (alphabet.filter marked).length) * b := by
  induction alphabet with
  | nil => simp
  | cons y ys ih =>
    have h := List.length_filter_le marked ys
    cases mask : marked y with
    | false =>
      have rem : ys.length + 1 - (ys.filter marked).length =
          ys.length - (ys.filter marked).length + 1 := by omega
      simp [mask, ih, rem]
      grind
    | true =>
      simp [mask, ih]
      grind

/-- Grouping each draw by membership gives exactly the binomial count. -/
theorem count {α : Type} (alphabet : List α) (marked : α → Bool) (n : Nat) (f : Nat → Nat) :
    fillings alphabet marked n f = total alphabet.length (alphabet.filter marked).length n f := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    rw [fillings, total, ← choices]
    congr 1
    apply List.map_congr_left
    intro y _
    cases marked y <;> simp [ih]

private theorem linear (M b n k : Nat) (f g : Nat → Nat) :
    total M b n (fun x => f x + k * g x) = total M b n f + k * total M b n g := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    simp only [total, ih]
    grind

private theorem moment {M b : Nat} (hb : b ≤ M) (n r : Nat) :
    M ^ r * total M b n (fun x => fall x r) = M ^ n * fall n r * b ^ r := by
  induction n generalizing r with
  | zero =>
    cases r <;> simp [total, fall]
  | succ n ih =>
    have add : b + (M - b) = M := by omega
    cases r with
    | zero =>
      have p := ih 0
      simp only [Nat.pow_zero, fall, Nat.mul_one, Nat.one_mul] at p
      simp only [total, Nat.pow_zero, fall, Nat.mul_one, Nat.one_mul, Nat.pow_succ]
      rw [← Nat.add_mul, add, p, Nat.mul_comm]
    | succ r =>
      have step : total M b (n + 1) (fun x => fall x (r + 1)) =
          M * total M b n (fun x => fall x (r + 1)) +
          b * (r + 1) * total M b n (fun x => fall x r) := by
        rw [total]
        simp only [next]
        rw [linear M b n (r + 1) (fun x => fall x (r + 1)) (fun x => fall x r)]
        grind
      rw [step, Nat.mul_add, next n r]
      have h := ih (r + 1)
      have j := ih r
      rw [Nat.mul_left_comm _ M, h, Nat.pow_succ M r, Nat.pow_succ M n, Nat.pow_succ b r]
      rw [show M ^ r * M * (b * (r + 1) * total M b n (fun x => fall x r)) =
        M * b * (r + 1) * (M ^ r * total M b n (fun x => fall x r)) by ac_rfl, j]
      grind

private theorem double (k : Nat) (hk : k > 0) : 2 * k ^ k ≤ (k + 1) ^ k := by
  have grow (n : Nat) : (k + n) * k ^ n ≤ k * (k + 1) ^ n := by
    induction n with
    | zero => simp
    | succ n ih =>
      have h := Nat.mul_le_mul_right (k + 1) ih
      rw [Nat.pow_succ, Nat.pow_succ]
      grind
  apply Nat.le_of_mul_le_mul_left _ hk
  have h := grow k
  grind

private theorem upper (x r : Nat) : fall x r ≤ x ^ r := by
  induction r generalizing x with
  | zero => simp [fall]
  | succ r ih =>
    rw [fall, Nat.pow_succ, Nat.mul_comm _ x]
    exact Nat.mul_le_mul_left x (Nat.le_trans (ih (x - 1))
      (Nat.pow_le_pow_left (Nat.sub_le x 1) r))

private theorem lower (x r t : Nat) (h : t + r ≤ x) : t ^ r ≤ fall x r := by
  induction r generalizing x with
  | zero => simp [fall]
  | succ r ih =>
    rw [fall, Nat.pow_succ, Nat.mul_comm _ t]
    exact Nat.mul_le_mul (by omega) (ih (x - 1) (by omega))

private theorem scale (M b n a : Nat) (f g : Nat → Nat)
    (h : ∀ x, a * f x ≤ g x) :
    a * total M b n f ≤ total M b n g := by
  induction n generalizing f g with
  | zero => exact h 0
  | succ n ih =>
    simp only [total, Nat.mul_add a, Nat.mul_left_comm a b, Nat.mul_left_comm a (M - b)]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ (ih _ _ (fun x => h (x + 1))))
      (Nat.mul_le_mul_left _ (ih _ _ h))

private theorem power {n b M t k : Nat} (hk : k > 0) (s : Nat)
    (h : n * b * (k + 1) ≤ M * t * k) :
    (n * b) ^ (k * s) * 2 ^ s ≤ (M * t) ^ (k * s) := by
  have one : (n * b) ^ k * 2 ≤ (M * t) ^ k := by
    apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (n := k) hk)
    calc
      _ = (n * b) ^ k * (2 * k ^ k) := by ac_rfl
      _ ≤ (n * b) ^ k * (k + 1) ^ k := Nat.mul_le_mul_left _ (double k hk)
      _ = (n * b * (k + 1)) ^ k := (Nat.mul_pow _ _ _).symm
      _ ≤ (M * t * k) ^ k := Nat.pow_le_pow_left h k
      _ = _ := by rw [Nat.mul_pow, Nat.mul_comm]
  rw [Nat.pow_mul, Nat.pow_mul, ← Nat.mul_pow]
  exact Nat.pow_le_pow_left one s

/-- If t is at least (1 + 1/k) times the mean, the fraction of assignments
with at least t + k*s marks is at most 2^(-s). -/
theorem tail {n M b k t : Nat} (s : Nat) (hm : M > 0) (hb : b ≤ M)
    (hk : k > 0) (ht : t > 0) (h : n * b * (k + 1) ≤ M * t * k) :
    2 ^ s * total M b n (fun x => if t + k * s ≤ x then 1 else 0) ≤ M ^ n := by
  let r := k * s
  let event := fun x => if t + r ≤ x then 1 else 0
  have comp : t ^ r * total M b n event ≤ total M b n (fun x => fall x r) := by
    apply scale
    intro x
    unfold event
    split
    · simpa only [Nat.mul_one] using lower x r t (by assumption)
    · simp
  have est : (M * t) ^ r * total M b n event ≤ M ^ n * (n * b) ^ r := by
    rw [Nat.mul_pow, Nat.mul_assoc]
    apply Nat.le_trans (Nat.mul_le_mul_left (M ^ r) comp)
    rw [moment hb, Nat.mul_pow, ← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (upper _ _))
  apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (n := r) (Nat.mul_pos hm ht))
  calc
    _ = ((M * t) ^ r * total M b n event) * 2 ^ s := by unfold r event; ac_rfl
    _ ≤ M ^ n * (n * b) ^ r * 2 ^ s := Nat.mul_le_mul_right _ est
    _ = M ^ n * ((n * b) ^ r * 2 ^ s) := Nat.mul_assoc _ _ _
    _ ≤ M ^ n * (M * t) ^ r := Nat.mul_le_mul_left _ (power hk s h)
    _ = _ := Nat.mul_comm _ _

/-- Bound the number of child assignments when tracing one endpoint backwards. -/
theorem point {M b j L : Nat} (hL : L > 0) (hm : M > 0) (hb : b ≤ M) (hj : j > 0)
    (bound : b ≤ L * j ^ 2) :
    2 ^ L * total M b M (fun x => if L * (j + 1) ^ 2 ≤ x then 1 else 0) ≤ M ^ M := by
  let t := L * (j * (j + 1) + 1)
  have cut : L * (j + 1) ^ 2 = t + j * L := by unfold t; grind
  have ratio : M * b * (j + 1) ≤ M * t * j := by
    have h := Nat.mul_le_mul_right (j + 1) (Nat.mul_le_mul_left M bound)
    unfold t
    grind
  rw [cut]
  exact tail L hm hb hj (Nat.mul_pos hL (Nat.succ_pos _)) ratio

/-- A threshold at least (1 + 2/k) times the mean and at least k*s*(k+2)
is attained on at most a 2^(-s) fraction of assignments. -/
theorem misses {n M b T k s : Nat} (hm : M > 0) (hb : b ≤ M) (hk : k > 0) (hs : s > 0)
    (size : k * s * (k + 2) ≤ T) (mean : n * b * (k + 2) ≤ M * T * k) :
    2 ^ s * total M b n (fun x => if T ≤ x then 1 else 0) ≤ M ^ n := by
  let t := T - k * s
  have large : k * s < T := by
    have := Nat.mul_pos hk hs
    rw [Nat.mul_add, Nat.mul_two] at size
    omega
  have cut : T = t + k * s := by unfold t; omega
  have ratio : n * b * (k + 1) ≤ M * t * k := by
    have u := Nat.mul_le_mul_right (k + 1) mean
    have v := Nat.mul_le_mul_left (M * k) size
    rw [cut] at u v
    apply Nat.le_of_mul_le_mul_left _ (Nat.succ_pos (k + 1))
    grind
  rw [cut]
  exact tail s hm hb hk (by unfold t; omega) ratio

/-! Expose independent full tables from the last block to the seed.
Each address picks its answer once, even if several seeds reach it. -/

variable {α : Type} [DecidableEq α]

/-- Sum over all functions on the given rows. Keep an address if it passes
the current mask and the table maps it into the later surviving set. -/
def draw (u : List α) (mask : α → Bool) (later : List α) :
    List α → (List α → Nat) → Nat
  | [], f => f []
  | x :: xs, f => (u.map fun y =>
      draw u mask later xs (fun a =>
        if mask x && decide (y ∈ later) then f (x :: a) else f a)).sum

def hits (u later : List α) : Nat := (u.filter (fun y => decide (y ∈ later))).length

private theorem split_draw (u : List α) (mask : α → Bool) (later : List α)
    (x : α) (xs : List α) (f : List α → Nat) :
    let b := if mask x then hits u later else 0
    draw u mask later (x :: xs) f =
      b * draw u mask later xs (fun a => f (x :: a)) + (u.length - b) * draw u mask later xs f := by
  cases h : mask x with
  | false => simp [draw, h, List.map_const', List.sum_replicate_nat]
  | true =>
    simp only [draw, h, Bool.true_and, ite_true, hits]
    rw [← choices]
    congr 1
    apply List.map_congr_left
    intro y _
    by_cases hy : y ∈ later <;> simp [hy]

/-- The excluded rows also have outputs. Their choices cancel in the ratio. -/
theorem draw_count (u : List α) (mask : α → Bool) (later rows : List α) (f : Nat → Nat) :
    let n := (rows.filter mask).length
    draw u mask later rows (fun a => f a.length) =
      u.length ^ (rows.length - n) * total u.length (hits u later) n f := by
  induction rows generalizing f with
  | nil => simp [draw, total]
  | cons x xs ih =>
    rw [split_draw]
    cases h : mask x with
    | false =>
      have rem : xs.length + 1 - (xs.filter mask).length =
          xs.length - (xs.filter mask).length + 1 := by
        have := List.length_filter_le mask xs
        omega
      simp [h, ih, rem, Nat.pow_succ]
      ac_rfl
    | true =>
      simp only [h, List.filter_cons, ite_true, List.length_cons, Nat.succ_sub_succ_eq_sub]
      rw [ih (fun n => f (n + 1)), ih f, total]
      grind

private theorem draw_affine (u : List α) (mask : α → Bool) (later rows : List α)
    (a b c : Nat) (f g : List α → Nat) (h : ∀ x, a * f x ≤ b + c * g x) :
    a * draw u mask later rows f ≤
      b * u.length ^ rows.length + c * draw u mask later rows g := by
  induction rows generalizing f g with
  | nil => simpa [draw] using h []
  | cons x xs ih =>
    let m := if mask x then hits u later else 0
    have hm : m ≤ u.length := by
      unfold m hits
      split
      · exact List.length_filter_le _ _
      · omega
    have add : m + (u.length - m) = u.length := by omega
    have hl := ih (fun z => f (x :: z)) (fun z => g (x :: z)) (fun z => h (x :: z))
    have hr := ih f g h
    have sum := Nat.add_le_add (Nat.mul_le_mul_left m hl) (Nat.mul_le_mul_left (u.length - m) hr)
    rw [split_draw, split_draw, List.length_cons, Nat.pow_succ]
    rw [← show u.length ^ xs.length * (m + (u.length - m)) = u.length ^ xs.length * u.length by rw [add]]
    refine Nat.le_trans ?_ (Nat.le_trans sum ?_)
    all_goals
      apply Nat.le_of_eq
      simp only [Nat.mul_add]
      simp only [m, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm, Nat.add_assoc,
        Nat.add_left_comm, Nat.add_comm]

/-- Masks in forward order. Unfold the tables backwards, starting with
`last`, the acceptable outputs of the last block. -/
def chain (u last : List α) : List (α → Bool) → (List α → Nat) → Nat
  | [], f => f last
  | mask :: rest, f => chain u last rest (fun later => draw u mask later u f)

private theorem chain_affine (u last : List α) (masks : List (α → Bool))
    (a b c : Nat) (f g : List α → Nat) (h : ∀ x, a * f x ≤ b + c * g x) :
    a * chain u last masks f ≤
      b * (u.length ^ u.length) ^ masks.length + c * chain u last masks g := by
  induction masks generalizing b f g with
  | nil => simpa [chain] using h last
  | cons mask rest ih =>
    rw [chain, chain, List.length_cons, Nat.pow_succ, Nat.mul_comm (_ ^ rest.length), ← Nat.mul_assoc]
    exact ih _ _ _ (fun later => draw_affine u mask later u a b c f g h)

/-- Indicator for a count at or above the first forbidden value. -/
def exceeds (t : Nat) (x : List α) : Nat := if t ≤ x.length then 1 else 0

/-- An upper threshold for each stage, in forward order. -/
inductive Bounds (u : List α) (s : Nat) : List (α → Bool) → Nat → Nat → Prop
  | done {t} : Bounds u s [] t t
  | step {mask rest t mid last}
      (bound : ∀ b, b ≤ u.length → b < mid →
        2 ^ s * total u.length b (u.filter mask).length (fun x => if t ≤ x then 1 else 0) ≤
          u.length ^ (u.filter mask).length)
      (next : Bounds u s rest mid last) :
      Bounds u s (mask :: rest) t last

/-- Count all tuples of independent maps, including those with merging
trajectories. The fraction crossing the threshold is at most B / 2^s. -/
theorem backward {u last : List α} {s t z : Nat} {masks : List (α → Bool)}
    (unique : u.Nodup) (hz : last.length < z) (ok : Bounds u s masks t z) :
    2 ^ s * chain u last masks (exceeds t) ≤
      masks.length * (u.length ^ u.length) ^ masks.length := by
  induction ok with
  | done => simp [chain, exceeds, Nat.not_le.mpr hz]
  | @step mask rest t mid z bound next ih =>
    have prev := ih hz
    let m := u.length ^ u.length
    have single (ys : List α) : 2 ^ s * draw u mask ys u (exceeds t) ≤
        m + (m * 2 ^ s) * exceeds mid ys := by
      by_cases good : ys.length < mid
      · have hb : hits u ys ≤ ys.length := by
          apply (List.filter_sublist.nodup unique).length_le_of_subset
          intro y hy
          exact of_decide_eq_true (List.mem_filter.mp hy).2
        have h := bound (hits u ys) (List.length_filter_le _ _) (Nat.lt_of_le_of_lt hb good)
        apply Nat.le_trans _ (Nat.le_add_right _ _)
        unfold exceeds m
        rw [draw_count u mask ys u (fun n => if t ≤ n then 1 else 0)]
        rw [Nat.mul_left_comm]
        apply Nat.le_trans (Nat.mul_le_mul_left _ h)
        rw [← Nat.pow_add, Nat.sub_add_cancel (List.length_filter_le mask u)]
        exact Nat.le_refl _
      · have h := draw_affine u mask ys u 1 1 0 (exceeds t) (fun _ => 0)
          (by intro a; unfold exceeds; split <;> simp)
        simp only [Nat.one_mul, Nat.zero_mul, Nat.add_zero] at h
        rw [show exceeds mid ys = 1 by simp [exceeds, Nat.le_of_not_gt good], Nat.mul_one,
          Nat.mul_comm m (2 ^ s)]
        exact Nat.le_trans (Nat.mul_le_mul_left _ h) (Nat.le_add_left _ _)
    rw [chain]
    refine Nat.le_trans (chain_affine u last rest _ _ _ _ _ single) ?_
    rw [Nat.mul_assoc m, List.length_cons, Nat.pow_succ]
    refine Nat.le_trans (Nat.add_le_add_left (Nat.mul_le_mul_left m prev) _) ?_
    apply Nat.le_of_eq
    rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
    simp only [m, Nat.mul_comm, Nat.mul_left_comm]
omit [DecidableEq α] in
/-- Add one mask with threshold t. A later count below mid is at
most mid - 1, which suffices for the one-table mean condition. -/
theorem Bounds.miss_step {u : List α} {mask : α → Bool} {rest : List (α → Bool)}
    {t mid z k s : Nat} (ok : Bounds u s rest mid z) (hu : 0 < u.length)
    (hk : 0 < k) (hs : 0 < s) (size : k * s * (k + 2) ≤ t)
    (mean : (u.filter mask).length * (mid - 1) * (k + 2) ≤ u.length * t * k) :
    Bounds u s (mask :: rest) t z := by
  refine .step (mid := mid) ?_ ok
  intro b hb h
  exact misses hu hb hk hs size (Nat.le_trans
    (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (show b ≤ mid - 1 by omega))) mean)

/-- For one fixed final value, fewer than L*(B+1)^2 seeds lead to it
except on a B/2^L fraction of all tuples of B full function tables. -/
theorem point_chain (u : List α) (y : α) (B : Nat) {L : Nat}
    (unique : u.Nodup) (hu : 0 < u.length) (hL : 1 < L) :
    2 ^ L * chain u [y] (List.replicate B (fun _ => true)) (exceeds (L * (B + 1) ^ 2)) ≤
      B * (u.length ^ u.length) ^ B := by
  have ok : Bounds u L (List.replicate B (fun _ => true)) (L * (B + 1) ^ 2) L := by
    induction B with
    | zero => simpa using (Bounds.done (u := u) (s := L) (t := L))
    | succ B ih =>
      rw [List.replicate_succ]
      refine .step (mid := L * (B + 1) ^ 2) ?_ ih
      intro b hb h
      rw [show (u.filter (fun _ => true)) = u from List.filter_eq_self.mpr (by simp)]
      exact (point (j := B + 1) (show 0 < L by omega) hu hb (Nat.succ_pos B) (Nat.le_of_lt h))
  simpa using (backward (last := [y]) unique hL ok)

/-- Round down each allowed count before deriving the preceding threshold. -/
def cutoff (M k s final : Nat) : List Nat → Nat
  | [] => final + 1
  | n :: ns =>
    let t := cutoff M k s final ns
    max (k * s * (k + 2)) (n * (t - 1) * (k + 2) / (M * k) + 1)

theorem miss_chain {u : List α} (last : List α) (masks : List (α → Bool))
    {k s : Nat} (unique : u.Nodup) (hu : 0 < u.length) (hk : 0 < k) (hs : 0 < s) :
    let sizes := masks.map (fun d => (u.filter d).length)
    let t := cutoff u.length k s last.length sizes
    2 ^ s * chain u last masks (exceeds t) ≤
      masks.length * (u.length ^ u.length) ^ masks.length := by
  apply backward unique (Nat.lt_succ_self _)
  induction masks with
  | nil => exact .done
  | cons mask masks ih =>
    rw [List.map_cons, cutoff]
    apply ih.miss_step hu hk hs (Nat.le_max_left _ _)
    rw [Nat.mul_comm u.length, Nat.mul_assoc _ u.length k]
    have div (n : Nat) : n ≤ (n / (u.length * k) + 1) * (u.length * k) :=
      Nat.le_of_lt ((Nat.div_lt_iff_lt_mul (Nat.mul_pos hu hk)).mp (Nat.lt_succ_self _))
    exact Nat.le_trans (div _) (Nat.mul_le_mul_right _ (Nat.le_max_right _ _))

/-- The mask sizes for a power-of-two domain with e+1 errors.
The first mask applies to seeds and the final one to the last output. -/
def publicCutoff (N C blocks tailDigits : Nat) : Nat :=
  let M := 2 ^ 512
  let e := (N - C - 1) / 3
  let good := fun d : Nat => M * (N - e - 1) ^ d / N ^ d
  cutoff M (2 ^ 33) (2 ^ 21) (good tailDigits)
    (M :: List.replicate (blocks - 1) (good 8))

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
theorem public_counts :
    publicCutoff 524288 262144 188 4 ≤ 2 ^ (512 - 394) ∧
    publicCutoff 65536 16384 125 8 ≤ 2 ^ (512 - 415) ∧
    publicCutoff 4096 1024 125 8 ≤ 2 ^ (512 - 415) ∧
    publicCutoff 256 64 125 8 ≤ 2 ^ (512 - 415) := by
  decide +kernel

end IndexSampling
