import GroupEnvelope

/-! Round-to-nearest-even on the common BF16 product grid of 2^-266.
The signed encoding is unbounded here. A finite result has magnitude
below 0x7f80. Equal endpoints then certify every integer in between. -/
namespace BinaryRounding
noncomputable section
set_option maxHeartbeats 600000

def bump (q r step : ℕ) :=
  if step < 2*r ∨ 2*r = step ∧ q%2 = 1 then 1 else 0

def nearest (m step : ℕ) := m / step + bump (m / step) (m % step) step

def unit (m : ℕ) := max 133 (m.log2 - 7)

def rank (m : ℕ) := (unit m - 133)*128 + nearest m (2^unit m)

def bits (shift : ℕ) (x : ℤ) := (decide (x < 0), rank (x.natAbs * 2^shift))

theorem nearest_order {x y d : ℕ} (xy : x ≤ y) : nearest x d ≤ nearest y d := by
  have h : x/d ≤ y/d := Nat.div_le_div_right xy
  unfold nearest bump
  rcases h.eq_or_lt with he|hl
  · have m : x % d ≤ y % d := by
      have hx := Nat.mod_add_div x d
      have hy := Nat.mod_add_div y d
      rw [he] at hx
      omega
    rw [he]
    split_ifs <;> omega
  · split_ifs <;> omega

theorem unit_order {x y : ℕ} (xy : x ≤ y) : unit x ≤ unit y := by
  by_cases z : x = 0
  · simp [unit,z]
  have ny : y ≠ 0 := by omega
  have h := (Nat.le_log2 ny).mpr ((Nat.log2_self_le z).trans xy)
  unfold unit
  omega

theorem upper (m : ℕ) : nearest m (2^unit m) ≤ 256 := by
  have h : m / 2^unit m < 256 := by
    rw [Nat.div_lt_iff_lt_mul (by positivity),show 256 = (2:ℕ)^8 by decide, ← pow_add]
    exact lt_of_lt_of_le Nat.lt_log2_self (Nat.pow_le_pow_right (by decide)
      (by unfold unit; omega))
  unfold nearest bump
  split <;> omega

theorem lower {m : ℕ} (n : 133 < unit m) : 128 ≤ nearest m (2^unit m) := by
  have nz : m ≠ 0 := by rintro rfl; simp [unit] at n
  apply le_trans _ (Nat.le_add_right _ _)
  rw [Nat.le_div_iff_mul_le (by positivity),show 128 = (2:ℕ)^7 by decide, ← pow_add]
  exact ((Nat.pow_le_pow_right (by decide) (by unfold unit at *; omega))).trans
    (Nat.log2_self_le nz)

theorem order {m n : ℕ} (mn : m ≤ n) : rank m ≤ rank n := by
  unfold rank
  rcases (unit_order mn).eq_or_lt with h|h
  · rw [h]
    exact Nat.add_le_add_left (nearest_order mn) _
  · have base : 133 ≤ unit m := le_max_left _ _
    have := lower (m := n) (by omega)
    have := upper m
    omega

theorem convex (shift : ℕ) : GroupEnvelope.Convex (bits shift) := by
  intro x y z xy yz same
  simp only [bits,Prod.mk.injEq,decide_eq_decide] at same ⊢
  have h := same.1
  refine ⟨by omega,?_⟩
  have up {u v : ℤ} (le : u.natAbs ≤ v.natAbs) :=
    order (Nat.mul_le_mul_right (2^shift) le)
  by_cases neg : x < 0
  · exact le_antisymm (same.2.trans_le (up (u := z) (v := y) (by omega)))
      (up (by omega))
  · exact le_antisymm (up (by omega)) ((up (u := y) (v := z) (by omega)).trans_eq same.2.symm)

theorem scale (m d : ℕ) {z : ℕ} (p : 0 < z) :
    nearest (m*z) (d*z) = nearest m d := by
  simp only [nearest,Nat.mul_div_mul_right _ _ p,Nat.mul_mod_mul_right,bump,
    ← mul_assoc,Nat.mul_lt_mul_right p,mul_left_inj' (show z ≠ 0 by omega)]

theorem log_shift {m : ℕ} (p : m ≠ 0) (e : ℕ) :
    (m*2^e).log2 = m.log2 + e := by
  have pos : m * 2^e ≠ 0 := by positivity
  apply Nat.le_antisymm
  · rw [← Nat.lt_succ_iff,Nat.log2_lt pos,show (m.log2+e).succ = m.log2+1+e by omega,pow_add]
    exact Nat.mul_lt_mul_of_pos_right Nat.lt_log2_self (by positivity)
  · rw [Nat.le_log2 pos,pow_add]
    exact Nat.mul_le_mul_right _ (Nat.log2_self_le p)

/-- The three branches in round_dyadic. Both exponents are
offset by 266, so their difference is the actual signed shift. -/
def kept (m e u : ℕ) :=
  if u ≤ e then m * 2^(e-u)
  else if e+128 ≤ u then 0
  else
    let high := m / 2^(u-e)
    let half := 2^(u-e-1)
    let tail := m % (2*half)
    high + if half < tail ∨ tail = half ∧ high%2 = 1 then 1 else 0

theorem dyadic {m : ℕ} (small : m ≤ 2^127) (e u : ℕ) :
    kept m e u = nearest (m*2^e) (2^u) := by
  unfold kept
  split
  next le =>
    conv_rhs => rw [show e = (e-u)+u by omega,pow_add,← mul_assoc]
    have eq := scale (m*2^(e-u)) 1 (z := 2^u) (by positivity)
    rw [one_mul] at eq
    rw [eq]
    simp [nearest,bump]
    omega
  next gt =>
    conv_rhs => rw [show u = (u-e)+e by omega,pow_add,scale _ _ (by positivity)]
    split
    next large =>
      have cap : 2*m ≤ 2^(u-e) := by
        apply le_trans (Nat.mul_le_mul_left 2 small)
        rw [← pow_succ']
        exact Nat.pow_le_pow_right (by decide) (by omega)
      have lo : m < 2^(u-e) := by
        have : 0 < 2^(u-e) := by positivity
        omega
      simp [nearest,Nat.div_eq_of_lt lo,Nat.mod_eq_of_lt lo,bump,not_lt.mpr cap]
    next =>
      have eq : 2^(u-e) = 2*2^(u-e-1) := by
        rw [← pow_succ',Nat.sub_add_cancel (by omega)]
      simp only [nearest,bump,eq]
      split_ifs <;> omega

def sign (neg : Bool) : ℕ := if neg then 32768 else 0

def finite (b : Bool × ℕ) :=
  if b.2 < 32640 then some (sign b.1 + b.2) else none

/-- Biased field and fraction occupy disjoint bit ranges. -/
def pack (neg : Bool) (k u : ℕ) :=
  if k < 128 then some (sign neg + k)
  else
    let v := if k = 256 then 128 else k
    let biased := u - 132 + if k = 256 then 1 else 0
    if 255 ≤ biased then none else some (sign neg + (biased*128 + (v-128)))

theorem packed (neg : Bool) (m : ℕ) :
    pack neg (nearest m (2^unit m)) (unit m) = finite (neg,rank m) := by
  have base : 133 ≤ unit m := le_max_left _ _
  have small := upper m
  have big := lower (m := m)
  change pack _ _ _ = if (unit m - 133)*128 + nearest m (2^unit m) < 32640
    then some (sign neg + ((unit m - 133)*128 + nearest m (2^unit m))) else none
  generalize nearest m (2^unit m) = k at *
  generalize unit m = u at *
  unfold pack
  dsimp only
  split_ifs <;> try simp only [Option.some.injEq]
  all_goals omega

def round (e : ℕ) (x : ℤ) :=
  if x = 0 then some 0
  else
    let u := max 133 (x.natAbs.log2 + e - 7)
    pack (decide (x < 0)) (kept x.natAbs e u) u

theorem packed_zero : finite (false, rank 0) = some 0 := by decide

theorem actual (e : ℕ) {x : ℤ} (small : x.natAbs ≤ 2^127) :
    round e x = finite (bits e x) := by
  unfold round
  split
  next h => subst x; simp [bits,packed_zero]
  next h =>
    have nz : x.natAbs ≠ 0 := by omega
    have eq : max 133 (x.natAbs.log2+e-7) = unit (x.natAbs*2^e) := by
      rw [unit,log_shift nz]
    dsimp only
    rw [eq,dyadic small,packed]
    rfl

theorem injective {a b : Bool × ℕ} {u : ℕ}
    (ax : finite a = some u) (bx : finite b = some u) : a = b := by
  obtain ⟨neg,x⟩ := a
  obtain ⟨sgn,y⟩ := b
  simp only [finite,sign] at ax bx
  cases neg <;> cases sgn <;> simp at ax bx ⊢ <;> omega

open Finset GroupEnvelope PlaneBounds

variable {K I : Type} [Field K] [CharP K 2147483647] [Fintype I]

/-- Endpoints and the true dot lie in the signed i128 range. -/
theorem range {w x : I → Pair} {p q : Fin 8 → Norm} {used : Finset I}
    {s : GroupedPoint.Schedule} {c : GroupedPoint.Start → ℤ}
    (pw : ∀ a, Covers (p a) (planes w a)) (qx : ∀ b, Covers (q b) (planes x b))
    (padding : ∀ i ∉ used, ∀ b, planes x b i = 0)
    (size : #used ≤ 16384) (check : Checked s (bound #used p q) c) :
    (center c).natAbs + radius s (bound #used p q) < 2^127 ∧
    (∑ i, numerator (w i)*numerator (x i)).natAbs < 2^127 := by
  have cap := totals size p q
  refine ⟨lt_of_le_of_lt (endpoints check) cap,?_⟩
  rw [← convolution]
  refine lt_of_le_of_lt ((Int.natAbs_sum_le _ _).trans (sum_le_sum fun j _ => ?_)) cap
  rw [Int.natAbs_mul,Int.natAbs_pow]
  exact Nat.mul_le_mul_right _ (exactDot pw qx padding j)

theorem discrepancy {w x : I → Pair} {p q : Fin 8 → Norm} {used : Finset I}
    {s : GroupedPoint.Schedule} {c : GroupedPoint.Start → ℤ} {u : ℕ} (e : ℕ)
    (pw : ∀ a, Covers (p a) (planes w a)) (qx : ∀ b, Covers (q b) (planes x b))
    (padding : ∀ i ∉ used, ∀ b, planes x b i = 0)
    (size : #used ≤ 16384) (check : Checked s (bound #used p q) c)
    (lo : round e (center c - radius s (bound #used p q)) = some u)
    (hi : round e (center c + radius s (bound #used p q)) = some u)
    (bad : round e (∑ i, numerator (w i) * numerator (x i)) ≠ some u) :
    ∃ g, (c g : K) ≠ IndexedClaims.groupSum
      (GroupedPoint.raw (lift (planes w)) (lift (planes x))) (GroupedPoint.reversed s g) := by
  obtain ⟨ends,dot⟩ := range pw qx padding size check
  rw [actual e (by omega)] at lo hi bad
  refine unequal (convex e) pw qx padding check (injective lo hi) ?_
  intro eq
  exact bad ((congrArg finite eq).symm.trans lo)

end
end BinaryRounding
