import Bf16Grid

/-! Digit uniqueness and width for finite BF16 aligned at powers of two. -/
namespace DigitSupport
open Bf16Grid PlaneBounds
noncomputable section

set_option maxHeartbeats 650000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {p q : Pair} {v : Word} {g t r d : ℕ}

def unsigned (p : Pair) : ℕ := p.bits * 128^p.start.val

theorem absolute (p : Pair) : (numerator p).natAbs = unsigned p := by
  simp only [numerator,Int.natAbs_mul,Int.natAbs_pow,
    show (sign p).natAbs = 1 by unfold sign; split <;> rfl,one_mul,Int.natAbs_natCast]
  rfl

theorem extract (p : Pair) (a : Fin 8) :
    digit p a = sign p * (↑(unsigned p / 128^a.val % 128) : ℤ) := by
  have small := p.small
  have pos : 0 < (128:ℕ)^p.start.val := by positivity
  unfold digit unsigned
  by_cases eq : a.val = p.start.val
  · rw [ite_eq_left eq,ite_eq_right (by omega),eq,Nat.mul_div_cancel _ pos,add_zero]
  by_cases next : a.val = p.start.val+1
  · rw [ite_eq_right eq,ite_eq_left next,next,pow_succ',Nat.mul_div_mul_right _ _ pos,
      Nat.mod_eq_of_lt (by omega),zero_add]
  rw [ite_eq_right eq,ite_eq_right next,zero_add]
  rcases lt_or_ge a.val p.start.val with left|right
  · obtain ⟨k,h⟩ := Nat.exists_eq_add_of_le (show a.val+1 ≤ p.start.val by omega)
    rw [h,pow_add,pow_succ',mul_assoc,← mul_assoc (128:ℕ),mul_right_comm 128,
      ← mul_assoc, Nat.mul_div_cancel _ (by positivity)]
    simp [← mul_assoc]
    exact .inr (dvd_mul_of_dvd_left (dvd_mul_left _ _) _)
  · have h : p.bits * 128^p.start.val < 128^a.val := by
      apply lt_of_lt_of_le _ (Nat.pow_le_pow_right (by decide)
        (show 2+p.start.val ≤ a.val by omega))
      rw [pow_add]
      exact Nat.mul_lt_mul_of_pos_right small pos
    simp [Nat.div_eq_of_lt h]

theorem determines (eq : numerator p = numerator q) : digit p = digit q := by
  have same : unsigned p = unsigned q := by rw [← absolute,← absolute,eq]
  have val (r : Pair) : numerator r = sign r * (unsigned r : ℤ) := by
    simp [numerator,unsigned,mul_assoc]
  funext a
  rw [extract,extract,same]
  rw [val,val,same] at eq
  by_cases h : unsigned q = 0
  · simp [h]
  · rw [mul_right_cancel₀ (Int.ofNat_ne_zero.mpr h) eq]

/-- The order of aligning and stripping trailing zero bits can
change the stored start of a pair, but never its active planes. -/
theorem same (x : Bf16Grid.decode v g t = some p) (y : Bf16Grid.decode v g r = some q) :
    digit p = digit q := by
  exact determines (mul_right_cancel₀ (show (2:ℤ)^g ≠ 0 by positivity)
    ((exact_value x).2.trans (exact_value y).2.symm))

theorem supported (a : Fin 8) (range : unsigned p < 128^d) (late : d ≤ a.val) :
    digit p a = 0 := by
  have lt := lt_of_lt_of_le range (Nat.pow_le_pow_right (by decide) late)
  simp [extract,Nat.div_eq_of_lt lt]

def within (v : Word) (g d : ℕ) := magnitude v * 2^shift v < 2^(g+7*d)

private theorem alignedWidth (nz : magnitude v ≠ 0) (lo : g ≤ shift v+t)
    (div : 2^t ∣ magnitude v) (hi : within v g d) :
    (shift v+t-g) / 7 < d ∧
    ((shift v+t-g) / 7+1 < d ∨ (magnitude v / 2^t * 2^((shift v+t-g)%7)) / 128 = 0) := by
  let m := magnitude v / 2^t
  let j := shift v+t-g
  have eq : m * 2^t = magnitude v := Nat.div_mul_cancel div
  have mn : m ≠ 0 := fun h => nz (by rw [← eq,h,zero_mul])
  have hx : m * 2^j < 128^d := by
    apply Nat.lt_of_mul_lt_mul_right (a := 2^g)
    rw [mul_assoc,← pow_add,show j + g = t + shift v by unfold j; omega,
      pow_add,← mul_assoc,eq,show (128:ℕ) = 2^7 by rfl,← pow_mul,
      ← pow_add,add_comm (7*d)]
    exact hi
  have live : j/7 < d := by
    have le : 2^j ≤ m * 2^j := Nat.le_mul_of_pos_left _ (Nat.pos_of_ne_zero mn)
    rw [show (128:ℕ) = 2^7 by rfl,← pow_mul] at hx
    have lt := (Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp (le.trans_lt hx)
    omega
  refine ⟨live,?_⟩
  change j / 7 + 1 < d ∨ m * 2^(j%7) / 128 = 0
  by_cases ne : j/7+1 < d
  · exact .inl ne
  have hiEq : d = j/7+1 := by omega
  right
  apply Nat.div_eq_of_lt
  apply Nat.lt_of_mul_lt_mul_right (a := 128^(j/7))
  rw [← pow_succ',← hiEq,mul_assoc,show (128:ℕ) = 2^7 by rfl,← pow_mul,
    ← pow_add,Nat.mod_add_div]
  rw [show (128:ℕ) = 2^7 by rfl] at hx
  exact hx

theorem decoded (finite : exponent v ≠ 255) (cap : d ≤ 8) (hi : within v g d)
    (good : magnitude v ≠ 0 → g ≤ shift v+t ∧ 2^t ∣ magnitude v) :
    ∃ p, Bf16Grid.decode v g t = some p := by
  rw [Bf16Grid.decode,ite_eq_right finite]
  split
  · exact ⟨_,rfl⟩
  · next nz =>
    obtain ⟨lo,div⟩ := good nz
    obtain ⟨len,top⟩ := alignedWidth nz lo div hi
    have e := Nat.div_mul_cancel div
    dsimp only
    rw [ite_eq_right (not_or.mpr ⟨not_not.mpr e,not_lt.mpr lo⟩)]
    split
    · exact ⟨_,rfl⟩
    · exfalso; omega

theorem scale (read : Bf16Grid.decode v g t = some p) :
    unsigned p * 2^g = magnitude v * 2^shift v := by
  have eq := congrArg Int.natAbs (exact_value read).2
  rw [Int.natAbs_mul,absolute,value,Int.natAbs_mul,Int.natAbs_mul] at eq
  have s : (if negative v then (-1:ℤ) else 1).natAbs = 1 := by split <;> rfl
  simp only [Int.natAbs_pow,Int.natAbs_natCast,s,one_mul] at eq
  exact eq

theorem inactive (read : Bf16Grid.decode v g t = some p) (hi : within v g d)
    (a : Fin 8) (late : d ≤ a.val) : digit p a = 0 := by
  refine supported a ?_ late
  apply Nat.lt_of_mul_lt_mul_right (a := 2^g)
  rw [scale read,show (128:ℕ) = 2^7 by rfl,← pow_mul,← pow_add,add_comm]
  exact hi

theorem align (finite : exponent v ≠ 255) (cap : d ≤ 8) (hi : within v g d)
    (good : magnitude v ≠ 0 → g ≤ shift v+t ∧ 2^t ∣ magnitude v) :
    ∃ p q, Bf16Grid.decode v g t = some p ∧
      Bf16Grid.decode v g (g-shift v) = some q ∧ digit p = digit q ∧
      ∀ a : Fin 8, d ≤ a.val → digit q a = 0 := by
  obtain ⟨p,h⟩ := decoded finite cap hi good
  have min : magnitude v ≠ 0 → g ≤ shift v+(g-shift v) ∧ 2^(g-shift v) ∣ magnitude v := by
    intro nz
    obtain ⟨le,div⟩ := good nz
    exact ⟨by omega,dvd_trans (pow_dvd_pow _ (by omega : g-shift v ≤ t)) div⟩
  obtain ⟨q,k⟩ := decoded finite cap hi min
  exact ⟨p,q,h,k,same h k,inactive k hi⟩

end
end DigitSupport
