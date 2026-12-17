import PlaneBounds

/-! The integer envelope for an indexed BF16 row. The same schedule
determines both the enclosure and the reversed mask polynomial. -/
namespace GroupEnvelope
open Finset PlaneBounds
open GroupedPoint (Schedule Start offset)
noncomputable section
set_option maxHeartbeats 600000

def weight (s : Schedule) (g : Start) (j : Fin 15) :=
  if s j = some g then 128 ^ (j.val - offset g) else 0

def group (s : Schedule) (d : Fin 15 → ℤ) (g : Start) :=
  ∑ j, d j * weight s g j

def boundAt (s : Schedule) (b : Fin 15 → ℕ) (g : Start) :=
  ∑ j, b j * weight s g j

def center (c : Start → ℤ) := ∑ g, c g * 128 ^ offset g

def dropped (s : Schedule) (d : Fin 15 → ℤ) :=
  ∑ j, if s j = none then d j * 128 ^ j.val else 0

def radius (s : Schedule) (b : Fin 15 → ℕ) :=
  ∑ j, if s j = none then b j * 128 ^ j.val else 0

def Valid (s : Schedule) := ∀ j g, s j = some g → offset g ≤ j.val

variable {s : Schedule} {d : Fin 15 → ℤ} {b : Fin 15 → ℕ} {c : Start → ℤ}

theorem group_le (h : ∀ j, (d j).natAbs ≤ b j) (g : Start) :
    (group s d g).natAbs ≤ boundAt s b g := by
  refine (Int.natAbs_sum_le _ _).trans (sum_le_sum fun j _ => ?_)
  rw [Int.natAbs_mul,Int.natAbs_natCast]
  exact Nat.mul_le_mul_right _ (h j)

theorem dropped_le (h : ∀ j, (d j).natAbs ≤ b j) :
    (dropped s d).natAbs ≤ radius s b := by
  refine (Int.natAbs_sum_le _ _).trans (sum_le_sum fun j _ => ?_)
  split
  · rw [Int.natAbs_mul,Int.natAbs_pow]
    exact Nat.mul_le_mul_right _ (h j)
  · simp

theorem reconstruct (ok : Valid s) (d : Fin 15 → ℤ) :
    center (group s d) + dropped s d = ∑ j, d j * 128 ^ j.val := by
  simp only [center,group,dropped,sum_mul]
  rw [sum_comm,← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  cases eq : s j with
  | none => simp [weight,eq]
  | some g =>
    rw [sum_eq_single g]
    · simp [weight,eq,mul_assoc,← pow_add,Nat.sub_add_cancel (ok j g eq)]
    · intro u _ ne
      simp [weight,eq,Ne.symm ne]
    · simp

theorem mass (ok : Valid s) (b : Fin 15 → ℕ) :
    (∑ g, boundAt s b g * 128 ^ offset g) + radius s b =
      ∑ j, b j * 128 ^ j.val := by
  have eq := reconstruct ok (fun j => (b j : ℤ))
  apply Nat.cast_injective (R := ℤ)
  simp only [boundAt,radius,Nat.cast_add,Nat.cast_sum,Nat.cast_mul,Nat.cast_pow,
    Nat.cast_ofNat,Nat.cast_ite,Nat.cast_zero]
  exact eq

/-- The arithmetic checks on a decoded row, with zero elsewhere. -/
structure Checked (s : Schedule) (b : Fin 15 → ℕ) (c : Start → ℤ) : Prop where
  valid : Valid s
  magnitude : ∀ g, (c g).natAbs ≤ boundAt s b g
  span : ∀ g, boundAt s b g + (c g).natAbs ≤ 1073741823

theorem endpoints (check : Checked s b c) :
    (center c).natAbs + radius s b ≤ ∑ j, b j * 128 ^ j.val := by
  rw [← mass check.valid]
  refine Nat.add_le_add_right ((Int.natAbs_sum_le _ _).trans (sum_le_sum fun g _ => ?_)) _
  rw [Int.natAbs_mul,Int.natAbs_pow]
  exact Nat.mul_le_mul_right _ (check.magnitude g)

def Convex {W : Type} (out : ℤ → W) :=
  ∀ x y z, x ≤ y → y ≤ z → out x = out z → out x = out y

theorem wrong {W : Type} {out : ℤ → W} (convex : Convex out)
    (check : Checked s b c) (bounds : ∀ j, (d j).natAbs ≤ b j)
    (agrees : out (center c - radius s b) = out (center c + radius s b))
    (different : out (center c - radius s b) ≠ out (∑ j, d j * 128 ^ j.val)) :
    ∃ g, (c g).natAbs + (group s d g).natAbs ≤ 1073741823 ∧ c g ≠ group s d g := by
  have ne : c ≠ group s d := by
    rintro rfl
    apply different
    rw [← reconstruct check.valid]
    have := dropped_le (s := s) bounds
    exact convex _ _ _ (by omega) (by omega) agrees
  obtain ⟨g,bad⟩ := Function.ne_iff.mp ne
  exact ⟨g,by have := check.span g; have := group_le (s := s) bounds g; omega,bad⟩

variable {K I : Type} [Field K] [Fintype I]

def lift (v : Plane I) (a : Fin 8) (i : I) : K := (v a i : K)

theorem diagonal_cast (w x : Plane I) (j : Fin 15) :
    (GroupedPoint.raw (lift (K := K) w) (lift x)).coeff j.val =
      (diagonal w x j : K) := by
  rw [GroupedPoint.coefficient_raw]
  simp only [diagonal,IndexedSteps.dot,lift,Int.cast_sum,Int.cast_ite,Int.cast_mul,Int.cast_zero]

theorem group_cast (w x : Plane I) (g : Start) :
    IndexedClaims.groupSum (GroupedPoint.raw (lift (K := K) w) (lift x))
      (GroupedPoint.reversed s g) = (group s (diagonal w x) g : K) := by
  rw [GroupedPoint.middle]
  rw [group,Int.cast_sum]
  apply sum_congr rfl
  intro i _
  by_cases h : s i = some g <;> simp [diagonal_cast,weight,GroupedPoint.coefficient,h]

theorem unequal [CharP K 2147483647] {W : Type} {out : ℤ → W}
    (convex : Convex out) {w x : I → Pair} {p q : Fin 8 → Norm} {used : Finset I}
    (pw : ∀ a, Covers (p a) (planes w a)) (qx : ∀ b, Covers (q b) (planes x b))
    (padding : ∀ i ∉ used, ∀ b, planes x b i = 0)
    (check : Checked s (bound #used p q) c)
    (agrees : out (center c - radius s (bound #used p q)) =
      out (center c + radius s (bound #used p q)))
    (different : out (center c - radius s (bound #used p q)) ≠
      out (∑ i, numerator (w i) * numerator (x i))) :
    ∃ g, (c g : K) ≠ IndexedClaims.groupSum
      (GroupedPoint.raw (lift (planes w)) (lift (planes x))) (GroupedPoint.reversed s g) := by
  rw [← convolution] at different
  obtain ⟨g,span,ne⟩ := wrong convex check (exactDot pw qx padding) agrees different
  refine ⟨g,?_⟩
  rw [group_cast]
  exact sub_ne_zero.mp (IndexedClaims.faithful span ne)

end
end GroupEnvelope
