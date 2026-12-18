import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Data.Fintype.Pi
import Mathlib.Algebra.CharP.Defs
import Mathlib.Tactic.Ring

open Polynomial Finset

/-! Indexed public BF16 claims. Work over an arbitrary field until the integer
span lemma. Cells with no group starting at the indicated digit have zero
discrepancy. Position zero and group zero select the constant function. -/

namespace IndexedClaims

variable {K I T : Type} [Field K]

/-- Row bits use the equality basis. Independent weights use the monomial basis. -/
def factor (row selected : Bool) (x : K) : K :=
  if selected then x else if row then 1 - x else 1

private def dual (row selected b : Bool) : K :=
  if selected then (if b then 1 else if row then 0 else -1)
  else if b then 0 else 1

private theorem recover (r u v : Bool) :
    (∑ b : Bool, (dual r u b : K) * factor r v (if b then 1 else 0)) =
    if u = v then (1 : K) else 0 := by
  cases r <;> cases u <;> cases v <;> simp [factor, dual]

variable [Fintype I] [DecidableEq I] [Fintype T]

def weight (row : I → Bool) (bits : I → Bool) (x : I → K) : K :=
  ∏ i, factor (row i) (bits i) (x i)

def mix (row : I → Bool) (bits : T → I → Bool) (d : T → K) (x : I → K) : K :=
  ∑ t, d t * weight row (bits t) x

private theorem orthogonal (row a b : I → Bool) :
    (∑ y : I → Bool, (∏ i, (dual (row i) (a i) (y i) : K)) *
      weight row b (fun i => if y i then 1 else 0)) = if a = b then (1 : K) else 0 := by
  unfold weight
  simp_rw [← prod_mul_distrib]
  rw [← Fintype.prod_sum (κ := fun _ => Bool) (fun i v =>
    (dual (row i) (a i) v : K) * factor (row i) (b i) (if v then 1 else 0))]
  simp_rw [recover]
  rw [Fintype.prod_boole]
  simp [funext_iff]

/-- A false entry implies a nonzero residual function even before any draws. -/
theorem separates (row : I → Bool) {bits : T → I → Bool} (inj : Function.Injective bits)
    {d : T → K} {t : T} (wrong : d t ≠ 0) : ∃ x, mix row bits d x ≠ 0 := by
  classical
  by_contra! h
  apply wrong
  have zero : (∑ y : I → Bool, (∏ i, dual (row i) (bits t i) (y i)) *
      mix row bits d (fun i => if y i then 1 else 0)) = (0 : K) := by simp [h]
  unfold mix at zero
  simp_rw [mul_sum] at zero
  rw [sum_comm] at zero
  simp_rw [mul_left_comm (∏ i, (dual _ _ _ : K)), ← mul_sum, orthogonal,
    inj.eq_iff] at zero
  simpa using zero

private theorem interpolate (row bits : I → Bool) (x : I → K) (i : I) (r s : K) :
    weight row bits x * (r - s) =
      weight row bits (Function.update x i r) * (x i - s) +
      weight row bits (Function.update x i s) * (r - x i) := by
  let f (z : I → K) (j : I) := factor (row j) (bits j) (z j)
  have update (u : K) : weight row bits (Function.update x i u) =
      factor (row i) (bits i) u * ∏ j ∈ univ.erase i, f x j := by
    change (∏ j, f (Function.update x i u) j) = _
    rw [← mul_prod_erase _ _ (mem_univ i)]
    congr 1
    · simp [f]
    · exact prod_congr rfl fun j hj => by simp [f, (mem_erase.mp hj).1]
  rw [update, update, show weight row bits x = _ from
    (mul_prod_erase univ (f x) (mem_univ i)).symm]
  unfold f
  cases row i <;> cases bits i <;> simp [factor] <;> ring

/-- Two distinct values cannot both kill every completion of a live prefix. -/
theorem one_exception (row : I → Bool) (bits : T → I → Bool) (d : T → K)
    {x : I → K} (live : mix row bits d x ≠ 0) (i : I) {r s : K}
    (hr : mix row bits d (Function.update x i r) = 0)
    (hs : mix row bits d (Function.update x i s) = 0) : r = s := by
  have h : mix row bits d x * (r - s) =
      mix row bits d (Function.update x i r) * (x i - s) +
      mix row bits d (Function.update x i s) * (r - x i) := by
    unfold mix
    simp_rw [sum_mul, mul_assoc, interpolate row _ x i r s, mul_add, sum_add_distrib]
  rw [hr, hs, zero_mul, zero_mul, zero_add] at h
  exact sub_eq_zero.mp ((mul_eq_zero.mp h).resolve_left live)

section Layout

variable {R P G : Type} [DecidableEq P] [DecidableEq G]

/-- Rows, independent global positions and independent group starts. -/
def cell (c : (R → Bool) × Option P × Option G) : R ⊕ P ⊕ G → Bool
  | .inl i => c.1 i
  | .inr (.inl j) => decide (some j = c.2.1)
  | .inr (.inr j) => decide (some j = c.2.2)

omit [DecidableEq P] in
private theorem selector {a b : Option P} (h : ∀ i, some i = a ↔ some i = b) : a = b := by
  cases a with
  | some i => exact (h i).mp rfl
  | none =>
    cases b with
    | none => rfl
    | some i => exact ((h i).mpr rfl).symm

theorem distinct : Function.Injective (cell (R := R) (P := P) (G := G)) := by
  intro a b h
  refine Prod.ext (funext fun i => congrFun h (.inl i)) (Prod.ext (selector ?_) (selector ?_))
  · intro j
    simpa [cell] using congrFun h (.inr (.inl j))
  · intro j
    simpa [cell] using congrFun h (.inr (.inr j))

private theorem scalar [Fintype P] (x : P → K) (j : Option P) :
    (∏ i, factor false (decide (some i = j)) (x i)) = (j.map x).getD 1 := by
  cases j <;> simp [factor]

theorem cell_weight [Fintype R] [Fintype P] [Fintype G]
    (x : R ⊕ P ⊕ G → K) (r : R → Bool) (p : Option P) (g : Option G) :
    weight Sum.isLeft (cell (r,p,g)) x =
      (∏ i, factor true (r i) (x (.inl i))) *
      ((p.map fun i => x (.inr (.inl i))).getD 1 *
       (g.map fun j => x (.inr (.inr j))).getD 1) := by
  unfold weight
  rw [Fintype.prod_sum_type, Fintype.prod_sum_type]
  exact congrArg (_ * ·) (congrArg₂ (· * ·)
    (scalar (fun i => x (.inr (.inl i))) p) (scalar (fun i => x (.inr (.inr i))) g))

/-- The verifier checks the sum of magnitudes against HALF_M31. -/
theorem faithful [CharP K 2147483647] {a b : ℤ}
    (span : a.natAbs + b.natAbs ≤ 1073741823) (wrong : a ≠ b) : (a : K) - (b : K) ≠ 0 := by
  rw [← Int.cast_sub, Ne, CharP.intCast_eq_zero_iff K 2147483647]
  intro dvd
  exact wrong (sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs dvd (by omega)))

end Layout

/-- Exceptional points for comparing two sums by polynomial evaluation. -/
private theorem escape {a b : K[X]} {n : ℕ} (ha : a.natDegree ≤ n)
    (hb : b.natDegree ≤ n) (diff : a ≠ b) :
    ∃ roots : Finset K, roots.card ≤ n ∧ ∀ z, a.eval z = b.eval z → z ∈ roots := by
  classical
  refine ⟨(a-b).roots.toFinset, (Multiset.toFinset_card_le _).trans
    ((card_roots' _).trans ((natDegree_sub_le a b).trans (max_le ha hb))), ?_⟩
  intro z hz
  rw [Multiset.mem_toFinset, mem_roots (sub_ne_zero.mpr diff), IsRoot.def, eval_sub, hz, sub_self]

/-- Use one reversed mask per group. Zero its coefficients outside the group.
Their sum weighted by the group starts is the combined mask. -/
def groupSum (w m : K[X]) : K :=
  ∑ j ∈ range 15, w.coeff j * m.coeff (14 - j)

private theorem middle (w m : K[X]) : (w * m).coeff 14 = groupSum w m := by
  rw [coeff_mul]
  exact Nat.sum_antidiagonal_eq_sum_range_succ (fun i j => w.coeff i * m.coeff j) 14

noncomputable def honestQ (row : I → Bool) (bits : T → I → Bool) (x : I → K) (w m : T → K[X]) : K[X] :=
  ∑ t, C (weight row (bits t) x) * (w t * m t)

omit [DecidableEq I] in
/-- The difference at the checked coefficient is exactly the mixed discrepancy.
Absorb all 29 coefficients before sampling z. -/
theorem point (row : I → Bool) (bits : T → I → Bool) (x : I → K)
    (w m : T → K[X]) (reported : T → K) (q : K[X])
    (degree : ∀ t, (w t).natDegree ≤ 14 ∧ (m t).natDegree ≤ 14)
    (bound : q.natDegree ≤ 28) (check : q.coeff 14 = mix row bits reported x)
    (live : mix row bits (fun t => reported t - groupSum (w t) (m t)) x ≠ 0) :
    ∃ roots : Finset K, roots.card ≤ 28 ∧
      ∀ z, q.eval z = (honestQ row bits x w m).eval z → z ∈ roots := by
  apply escape bound
  · apply natDegree_sum_le_of_forall_le
    intro t _
    exact (natDegree_C_mul_le _ _).trans (natDegree_mul_le.trans
      (Nat.add_le_add (degree t).1 (degree t).2))
  · intro equality
    apply live
    rw [equality, honestQ, finsetSum_coeff] at check
    simp_rw [coeff_C_mul, middle, mul_comm (weight _ _ _)] at check
    unfold mix at *
    simp_rw [sub_mul, sum_sub_distrib]
    exact sub_eq_zero.mpr check.symm

/-- Each pair of round words defines a degree-at-most-two polynomial whose
values at zero and one must add to the previous sum. -/
theorem coordinate {a b : K[X]} (ha : a.natDegree ≤ 2) (hb : b.natDegree ≤ 2)
    (wrong : a.eval 0 + a.eval 1 ≠ b.eval 0 + b.eval 1) :
    ∃ roots : Finset K, roots.card ≤ 2 ∧ ∀ r, a.eval r = b.eval r → r ∈ roots :=
  escape ha hb (by intro eq; exact wrong (eq ▸ rfl))

/-- The terminal equality forces a false opening without dividing by the factor. -/
theorem terminal {s v u actual : K} (wrong : s ≠ v * actual)
    (check : s = v * u) : u ≠ actual := by
  rintro rfl
  exact wrong check

/-- Only indices in done have been assigned. -/
def Live (f : (I → K) → K) (x : I → K) (done : List I) : Prop :=
  ∃ y, (∀ j ∈ done, y j = x j) ∧ f y ≠ 0

def Kills (f : (I → K) → K) (x : I → K) (done : List I) (i : I) (v : K) : Prop :=
  ∀ y, (∀ j ∈ done, y j = x j) → f (Function.update y i v) = 0

omit [Fintype I] in
private theorem crossing {f : (I → K) → K} {x : I → K} (done rest : List I)
    (start : Live f x done) (finish : ¬ Live f x (done ++ rest)) :
    ∃ l i r, rest = l ++ i :: r ∧ Live f x (done ++ l) ∧
      Kills f x (done ++ l) i (x i) := by
  induction rest generalizing done with
  | nil => exact False.elim (finish (by simpa using start))
  | cons i rest ih =>
    by_cases next : Live f x (done ++ [i])
    · obtain ⟨l,j,r,eq,h,k⟩ := ih (done ++ [i]) next (by simpa)
      exact ⟨i :: l, j, r, by simp [eq], by simpa using h, by simpa using k⟩
    · refine ⟨[], i, rest, rfl, by simpa, ?_⟩
      rw [List.append_nil]
      intro y hy
      by_contra bad
      apply next
      refine ⟨_, ?_, bad⟩
      intro j hj
      by_cases ji : j = i
      · simp [ji]
      · simp [ji, hy j (by simpa [ji] using hj)]

/-- If the final mixed value vanishes, at the first dead prefix the actual
answer is the only killing value, determined by the earlier assignments. -/
theorem first_loss (row : I → Bool) {bits : T → I → Bool} (inj : Function.Injective bits)
    {d : T → K} {t : T} (wrong : d t ≠ 0) (order : List I) (all : ∀ i, i ∈ order)
    (x : I → K) (lost : mix row bits d x = 0) :
    ∃ l i r, order = l ++ i :: r ∧ Live (mix row bits d) x l ∧
      ∀ v, Kills (mix row bits d) x l i v ↔ v = x i := by
  obtain ⟨w, hw⟩ := separates row inj wrong
  have none : ¬ Live (mix row bits d) x ([] ++ order) := by
    rintro ⟨y, hy, nz⟩
    exact nz (by rw [show y = x from funext fun i => hy i (all i), lost])
  obtain ⟨l, i, r, eq, live, killed⟩ := crossing [] order ⟨w, by simp, hw⟩ none
  refine ⟨l, i, r, eq, live, ?_⟩
  obtain ⟨y, hy, nz⟩ := live
  intro v
  constructor
  · intro kill
    exact one_exception row bits d nz i (kill y hy) (killed y hy)
  · rintro rfl
    exact killed

end IndexedClaims
