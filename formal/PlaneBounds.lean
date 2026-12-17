import GroupedPoint

/-! Conservative integer envelopes for the radix-128 digit planes.
A norm bound on every plane pair and the sparse diagonal bound
are valid simultaneously. -/
namespace PlaneBounds
open Finset
noncomputable section
set_option maxHeartbeats 600000

variable {I : Type} [Fintype I]

structure Norm where
  top : ℕ
  one : ℕ
  squared : ℕ

/-- Registration may use maxima over different rows for the three bounds. -/
structure Covers (p : Norm) (w : I → ℤ) : Prop where
  top : ∀ i, (w i).natAbs ≤ p.top
  one : ∑ i, (w i).natAbs ≤ p.one
  squared : ∑ i, (w i).natAbs^2 ≤ p.squared

def estimate (p q : Norm) :=
  min (p.top*q.one) (min (p.one*q.top) (Nat.sqrt (p.squared*q.squared)))

theorem pair {w x : I → ℤ} {p q : Norm} (pw : Covers p w) (qx : Covers q x) :
    (∑ i, w i * x i).natAbs ≤ estimate p q := by
  refine (Int.natAbs_sum_le _ _).trans ?_
  simp only [Int.natAbs_mul,estimate]
  refine le_min ?_ (le_min ?_ ?_)
  · refine le_trans ?_ (Nat.mul_le_mul_left p.top qx.one)
    rw [mul_sum]
    exact sum_le_sum fun i _ => Nat.mul_le_mul_right _ (pw.top i)
  · refine le_trans ?_ (Nat.mul_le_mul_right q.top pw.one)
    rw [sum_mul]
    exact sum_le_sum fun i _ => Nat.mul_le_mul_left _ (qx.top i)
  · rw [Nat.le_sqrt,← pow_two]
    exact (sum_mul_sq_le_sq_mul_sq univ (fun i => (w i).natAbs) (fun i => (x i).natAbs)).trans
      (Nat.mul_le_mul pw.squared qx.squared)

abbrev Plane (I : Type) := Fin 8 → I → ℤ

def diagonal (w x : Plane I) (j : Fin 15) :=
  ∑ a : Fin 8, ∑ b : Fin 8, if a.val+b.val = j.val then ∑ i, w a i * x b i else 0

def budget (p q : Fin 8 → Norm) (j : Fin 15) :=
  ∑ a : Fin 8, ∑ b : Fin 8, if a.val+b.val = j.val then estimate (p a) (q b) else 0

theorem bounded {p q : Fin 8 → Norm} {w x : Plane I}
    (pw : ∀ a, Covers (p a) (w a)) (qx : ∀ b, Covers (q b) (x b)) (j : Fin 15) :
    (diagonal w x j).natAbs ≤ budget p q j := by
  unfold diagonal budget
  refine (Int.natAbs_sum_le _ _).trans (sum_le_sum fun a _ => ?_)
  refine (Int.natAbs_sum_le _ _).trans (sum_le_sum fun b _ => ?_)
  split
  · exact pair (pw a) (qx b)
  · simp

def live (w : Plane I) (i : I) := univ.filter fun a => w a i ≠ 0

def term (w x : Plane I) (j : Fin 15) (i : I) (a : Fin 8) :=
  ∑ b : Fin 8, if a.val+b.val = j.val then w a i * x b i else 0

omit [Fintype I] in
theorem single {w x : Plane I} (j : Fin 15) (i : I) (a : Fin 8)
    (hw : (w a i).natAbs ≤ 127) (hx : ∀ b, (x b i).natAbs ≤ 127) :
    (term w x j i a).natAbs ≤ 127*127 := by
  by_cases h : ∃ b : Fin 8, a.val+b.val = j.val
  · obtain ⟨b,eq⟩ := h
    rw [term,sum_eq_single b]
    · rw [ite_eq_left eq,Int.natAbs_mul]
      exact Nat.mul_le_mul hw (hx b)
    · intro c _ ne
      exact ite_eq_right (fun same => ne (Fin.ext (Nat.add_left_cancel (same.trans eq.symm))))
    · simp
  · push Not at h
    simp [term,h]

theorem regroup (w x : Plane I) (j : Fin 15) :
    diagonal w x j = ∑ i, ∑ a ∈ live w i, term w x j i a := by
  unfold diagonal
  have move (a b : Fin 8) :
      (if a.val+b.val = j.val then ∑ i, w a i*x b i else 0) =
      ∑ i, if a.val+b.val = j.val then w a i*x b i else 0 := by split <;> simp_all
  simp_rw [move]
  conv_lhs =>
    arg 2
    ext a
    rw [sum_comm]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  unfold term live
  symm
  exact sum_subset (filter_subset _ _) fun a _ h => by
    have hz : w a i = 0 := by simpa using h
    simp [hz]

def cap (k : ℕ) := 2*k*127*127

theorem sparse {w x : Plane I} {used : Finset I}
    (hw : ∀ a i, (w a i).natAbs ≤ 127) (hx : ∀ b i, (x b i).natAbs ≤ 127)
    (two : ∀ i, #(live w i) ≤ 2) (padding : ∀ i ∉ used, ∀ b, x b i = 0) (j : Fin 15) :
    (diagonal w x j).natAbs ≤ cap #used := by
  rw [regroup,← sum_subset (subset_univ used) (fun i _ h => by simp [term,padding i h])]
  refine (Int.natAbs_sum_le _ _).trans ?_
  have step (i : I) (_ : i ∈ used) :
      (∑ a ∈ live w i, term w x j i a).natAbs ≤ 2*(127*127) := by
    refine (Int.natAbs_sum_le _ _).trans ?_
    have h := sum_le_card_nsmul (live w i) (fun a => (term w x j i a).natAbs) (127*127)
      (fun a _ => single j i a (hw a i) (fun b => hx b i))
    rw [smul_eq_mul] at h
    exact h.trans (Nat.mul_le_mul_right _ (two i))
  refine (sum_le_card_nsmul _ _ _ step).trans ?_
  rw [smul_eq_mul,cap]
  exact le_of_eq (by ring)

def bound (k : ℕ) (p q : Fin 8 → Norm) (j : Fin 15) := min (budget p q j) (cap k)

theorem both {p q : Fin 8 → Norm} {w x : Plane I} {used : Finset I}
    (pw : ∀ a, Covers (p a) (w a)) (qx : ∀ b, Covers (q b) (x b))
    (hw : ∀ a i, (w a i).natAbs ≤ 127) (hx : ∀ b i, (x b i).natAbs ≤ 127)
    (two : ∀ i, #(live w i) ≤ 2) (padding : ∀ i ∉ used, ∀ b, x b i = 0) (j : Fin 15) :
    (diagonal w x j).natAbs ≤ bound #used p q j :=
  le_min (bounded pw qx j) (sparse hw hx two padding j)

theorem width {k : ℕ} (size : k ≤ 16384) :
    2 * cap k ≤ 1073741823 ∧ cap k < 2^31 := by
  unfold cap
  omega

/-- The aligned unsigned mantissa spans at most two base-128
digits, including the zero and high-only cases. -/
structure Pair where
  neg : Bool
  start : Fin 8
  bits : ℕ
  small : bits < 128*128
  fits : start.val + 1 < 8 ∨ bits / 128 = 0

def sign (p : Pair) : ℤ := if p.neg then -1 else 1

def digit (p : Pair) (a : Fin 8) :=
  (if a.val = p.start.val then sign p * (p.bits%128 : ℕ) else 0) +
  (if a.val = p.start.val+1 then sign p * (p.bits/128 : ℕ) else 0)

def planes (v : I → Pair) : Plane I := fun a i => digit (v i) a

theorem small (p : Pair) (a : Fin 8) : (digit p a).natAbs ≤ 127 := by
  have k := p.small
  unfold digit
  split_ifs <;> first | omega | (simp only [zero_add,add_zero,Int.natAbs_mul,
    show (sign p).natAbs = 1 by unfold sign; split <;> rfl,one_mul,Int.natAbs_natCast]; omega)

omit [Fintype I] in
theorem two (v : I → Pair) (i : I) : #(live (planes v) i) ≤ 2 := by
  have loc {a : Fin 8} (h : a ∈ live (planes v) i) :
      a.val = (v i).start.val ∨ a.val = (v i).start.val + 1 := by
    obtain ⟨_,mem⟩ := mem_filter.mp h
    by_contra! diff
    simp [planes,digit,diff.1,diff.2] at mem
  apply le_trans (b := #(range 2)) _ (by simp)
  apply card_le_card_of_injOn (fun a => a.val - (v i).start.val)
  · intro a ha
    rw [mem_coe,mem_range]
    have := loc ha
    dsimp
    omega
  · intro a ha b hb eq
    have := loc ha
    have := loc hb
    dsimp at eq
    exact Fin.ext (by omega)

private theorem oneDigit (n : ℕ) (u : ℤ) (fits : n < 8 ∨ u = 0) :
    (∑ a : Fin 8, (if a.val = n then u else 0) * (128:ℤ)^a.val) = u*128^n := by
  rcases fits with h|rfl
  · rw [sum_eq_single (⟨n,h⟩ : Fin 8)]
    · simp
    · intro a _ ne
      rw [ite_eq_right (fun he => ne (Fin.ext he)),zero_mul]
    · simp
  · simp

def numerator (p : Pair) : ℤ := sign p * p.bits * 128^p.start.val

theorem reconstruct (p : Pair) :
    ∑ a : Fin 8, digit p a * 128^a.val = numerator p := by
  have fit : p.start.val+1 < 8 ∨ sign p * (p.bits/128 : ℕ) = 0 := by
    rcases p.fits with h|h
    · exact .inl h
    · simp [h]
  simp only [digit,add_mul,sum_add_distrib]
  rw [oneDigit _ _ (.inl p.start.isLt),oneDigit _ _ fit,pow_succ]
  have size : (↑(p.bits%128) : ℤ) + 128 * ↑(p.bits/128) = p.bits :=
    by exact_mod_cast Nat.mod_add_div p.bits 128
  unfold numerator
  conv_rhs => rw [← size]
  ring

/-- Both the general trailing-zero path and the fast normal path
align an at most eight-bit unsigned integer by at most six bits. -/
theorem aligned {m offset : ℕ} (size : m < 256) :
    m * 2^(offset%7) < 128*128 := by
  have shift : 2^(offset%7) ≤ 2^6 :=
    Nat.pow_le_pow_right (by decide) (by omega)
  exact lt_of_le_of_lt (Nat.mul_le_mul (Nat.le_of_lt_succ size) shift) (by decide)

theorem scale {p : Pair} {m shift : ℕ} (bits : p.bits = m*2^(shift%7))
    (index : p.start.val = shift/7) :
    numerator p = sign p * m * 2^shift := by
  have e : shift%7 + 7*(shift/7) = shift := Nat.mod_add_div shift 7
  rw [numerator,bits,index,Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat]
  conv_rhs => rw [← e,pow_add,pow_mul]
  ring

private theorem weighted (a b : Fin 8) (v : ℤ) :
    (∑ j : Fin 15, (if a.val+b.val = j.val then v else 0) * (128:ℤ)^j.val) =
      v * 128^a.val * 128^b.val := by
  let k : Fin 15 := ⟨a.val+b.val,by omega⟩
  rw [sum_eq_single k]
  · simp [k,pow_add,mul_assoc]
  · intro j _ ne
    rw [ite_eq_right (fun h => ne (Fin.ext h.symm)),zero_mul]
  · simp

theorem convolution (w x : I → Pair) :
    ∑ j : Fin 15, diagonal (planes w) (planes x) j * 128^j.val =
      ∑ i, numerator (w i) * numerator (x i) := by
  unfold diagonal planes
  simp only [sum_mul]
  rw [sum_comm]
  have block (a : Fin 8) :
      ∑ j : Fin 15, ∑ b : Fin 8,
        (if a.val+b.val = j.val then ∑ i, digit (w i) a * digit (x i) b else 0) * 128^j.val =
      ∑ i, digit (w i) a * 128^a.val * numerator (x i) := by
    rw [sum_comm]
    simp_rw [weighted]
    simp only [sum_mul]
    rw [sum_comm]
    apply sum_congr rfl
    intro i _
    rw [← reconstruct (x i),mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  simp_rw [block]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [← sum_mul,reconstruct]

theorem exactDot {p q : Fin 8 → Norm} {w x : I → Pair} {used : Finset I}
    (pw : ∀ a, Covers (p a) (planes w a)) (qx : ∀ b, Covers (q b) (planes x b))
    (padding : ∀ i ∉ used, ∀ b, planes x b i = 0) (j : Fin 15) :
    (diagonal (planes w) (planes x) j).natAbs ≤ bound #used p q j :=
  both pw qx (fun a i => small (w i) a) (fun b i => small (x i) b) (two w) padding j

/-- The worst aligned sum also dominates the absolute value of
every prefix and both endpoints of a low-digit enclosure. -/
theorem signedWidth {k : ℕ} (size : k ≤ 16384) {B : Fin 15 → ℕ}
    (bounds : ∀ j, B j ≤ cap k) :
    ∑ j : Fin 15, B j * 128^j.val < 2^127 := by
  have monotone : cap k ≤ cap 16384 := by unfold cap; omega
  refine lt_of_le_of_lt (b := ∑ j : Fin 15, cap 16384 * 128^j.val)
    (sum_le_sum fun j _ => Nat.mul_le_mul_right _ ((bounds j).trans monotone)) ?_
  norm_num [Fin.sum_univ_succ,cap]

theorem totals {k : ℕ} (size : k ≤ 16384) (p q : Fin 8 → Norm) :
    ∑ j : Fin 15, bound k p q j * 128^j.val < 2^127 :=
  signedWidth size (fun _ => min_le_right _ _)

end
end PlaneBounds
