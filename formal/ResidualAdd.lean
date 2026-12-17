import DirectBF16

/-! No double-rounding change for addition of two finite BF16
words through binary64. Magnitudes use the product grid. -/
namespace ResidualAdd
open BinaryRounding (rank nearest unit finite order)
open DirectBF16 (convert Fits fits)
open Bf16Grid (Word magnitude shift value negative)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

variable {m v k : ℕ}

def power (m : ℕ) := m.log2-52
def double (m : ℕ) := nearest m (2^power m) * 2^power m

theorem fixed (h : Fits m) : double m = m := by
  have eq : m % 2^power m = 0 := Nat.mod_eq_zero_of_dvd h
  have nz : 0 < 2^power m := by positivity
  simp [double,nearest,BinaryRounding.bump,eq,show 0 ≠ 2^power m by omega,
    Nat.div_mul_cancel (show 2^power m ∣ m from h)]

theorem error (m : ℕ) :
    m ≤ double m + 2^power m ∧ double m ≤ m + 2^power m := by
  have pos : 0 < 2^power m := by positivity
  have h := Nat.mod_add_div m (2^power m)
  have := Nat.mod_lt m pos
  unfold double nearest BinaryRounding.bump
  split <;> rw [add_mul] <;> simp only [one_mul,zero_mul,mul_comm (m / _)] <;> omega

theorem represented (m : ℕ) : Fits (double m) := by
  have lt : m/2^power m < 2^53 := by
    rw [Nat.div_lt_iff_lt_mul (by positivity),← pow_add]
    apply lt_of_lt_of_le Nat.lt_log2_self
    exact Nat.pow_le_pow_right (by decide) (by unfold power; omega)
  have top : nearest m (2^power m) ≤ 2^53 := by
    unfold nearest BinaryRounding.bump
    split <;> omega
  rcases top.eq_or_lt with eq | small
  · rw [double,eq,← pow_add]
    simpa using fits (v := 1) (by decide) (53+power m)
  · exact fits small _

theorem bin {v u : ℕ} (a : 2^u ≤ v) (b : v < 2^(u+1)) :
    v.log2 = u := by
  have nz : v ≠ 0 := by
    have : 0 < 2^u := by positivity
    omega
  have := (Nat.log2_lt nz).mpr b
  have := (Nat.le_log2 nz).mpr a
  omega

theorem boundaries (lo : 128 ≤ v) (hi : v < 256) (step : 134 ≤ k) :
    rank ((8*v-1)*2^(k-3)) = (k-133)*128+v ∧
    rank ((8*v+1)*2^(k-3)) = (k-133)*128+v := by
  have scaled {a : ℕ} (n : 2^10 ≤ a) (l : a < 2^11) :
      rank (a*2^(k-3)) = (k-133)*128 + nearest a 8 := by
    have e : unit (a*2^(k-3)) = k := by
      unfold unit
      rw [BinaryRounding.log_shift (by omega),bin n l]
      omega
    rw [rank,e]
    have eq : 2^k = 8 * 2^(k-3) := by
      rw [show (8:ℕ) = 2^3 by decide,← pow_add,show 3+(k-3) = k by omega]
    rw [eq,BinaryRounding.scale _ _ (by positivity)]
  constructor
  · by_cases s : v = 128
    · subst v
      have e : unit ((8*128-1)*2^(k-3)) = k-1 := by
        unfold unit
        rw [BinaryRounding.log_shift (by decide),show (8*128-1:ℕ).log2 = 9 by decide]
        omega
      have eq : 2^(k-1) = 4 * 2^(k-3) := by
        rw [show (4:ℕ) = 2^2 by decide,← pow_add,show 2+(k-3) = k-1 by omega]
      rw [rank,e,eq,BinaryRounding.scale _ _ (by positivity),
        show nearest (8*128-1) 4 = 256 by decide]
      omega
    · rw [scaled (by omega) (by omega)]
      unfold nearest BinaryRounding.bump
      split <;> omega
  · rw [scaled (by omega) (by omega)]
    unfold nearest BinaryRounding.bump
    split <;> omega

theorem stable (lo : 128 ≤ v) (hi : v < 256) (step : 134 ≤ k)
    (left : v*2^k ≤ m + 2^(k-4)) (right : m ≤ v*2^k + 2^(k-4)) :
    rank (double m) = rank m := by
  have p : 0 < 2^(k-4) := by positivity
  have z : 2^k = 16*2^(k-4) := by
    rw [show (16:ℕ) = 2^4 by decide,← pow_add,show 4+(k-4) = k by omega]
  have low := Nat.mul_le_mul_right (2^k) lo
  have high := Nat.mul_lt_mul_of_pos_right hi (by positivity : 0 < 2^k)
  have nz : m ≠ 0 := by omega
  have range : m < 2^(9+k) := by rw [pow_add]; omega
  have lt := (Nat.log2_lt nz).mpr range
  have small : 2^power m ≤ 2^(k-4) := Nat.pow_le_pow_right (by decide) (by unfold power; omega)
  obtain ⟨le,ge⟩ := error m
  have e : 2^(k-3) = 2*2^(k-4) := by rw [← pow_succ',show k-4+1 = k-3 by omega]
  have base : 8*(v*2^(k-3)) = v*2^k := by rw [e,z]; ring
  have bot : (8*v-1)*2^(k-3) ≤ min (double m) m := by
    rw [Nat.sub_mul,one_mul,mul_assoc,base]
    omega
  have top : max (double m) m ≤ (8*v+1)*2^(k-3) := by
    rw [add_mul,one_mul,mul_assoc,base]
    omega
  obtain ⟨a,b⟩ := boundaries lo hi step
  have := order (bot.trans (min_le_left _ _))
  have := order (bot.trans (min_le_right _ _))
  have := order ((le_max_left _ _).trans top)
  have := order ((le_max_right _ _).trans top)
  omega

def signed (x : Word) : ℤ := if negative x then -(magnitude x : ℤ) else magnitude x

def level (x : Word) := shift x + 133

def term (x : Word) : ℤ := signed x * 2^level x

theorem actual (x : Word) : term x = value x * 2^133 := by
  simp only [term,level,signed,value,pow_add]
  split <;> ring

theorem size (x : Word) : (signed x).natAbs = magnitude x := by
  unfold signed
  split <;> simp

theorem extent (x : Word) : (term x).natAbs = magnitude x * 2^level x := by
  simp [term,Int.natAbs_mul,Int.natAbs_pow,size]

theorem close {x y : Word} (le : level y ≤ level x) (near : level x ≤ level y + 44) :
    Fits (term x + term y).natAbs := by
  have eq : term x + term y =
      (signed x * 2^(level x-level y) + signed y) * 2^level y := by
    rw [add_mul,mul_assoc,← pow_add,Nat.sub_add_cancel le]
    rfl
  rw [eq,Int.natAbs_mul,Int.natAbs_pow,show (2:ℤ).natAbs = 2 by decide]
  apply fits
  have bound := Int.natAbs_add_le (signed x * 2^(level x-level y)) (signed y)
  simp only [Int.natAbs_mul,Int.natAbs_pow,show (2:ℤ).natAbs = 2 by decide,size] at bound
  have px : magnitude x * 2^(level x-level y) ≤ 255*2^44 :=
    Nat.mul_le_mul (by have := Bf16Grid.finite_width x; omega)
      (Nat.pow_le_pow_right (by decide) (by omega))
  have := Bf16Grid.finite_width y
  omega

theorem ordered {x y : Word} (le : level y ≤ level x) :
    rank (double (term x + term y).natAbs) = rank (term x + term y).natAbs := by
  by_cases near : level x ≤ level y + 44
  · rw [fixed (close le near)]
  have lo : 128 ≤ magnitude x := by
    unfold magnitude
    split
    next h =>
      have : level x = 133 := by simp [level,shift,h]
      have : 133 ≤ level y := by unfold level; omega
      omega
    next => omega
  have small : (term y).natAbs ≤ 2^(level x-4) := by
    rw [extent]
    apply le_trans (Nat.mul_le_mul_right _ (show magnitude y ≤ 2^8 by
      have := Bf16Grid.finite_width y
      omega))
    rw [← pow_add]
    exact Nat.pow_le_pow_right (by decide) (by omega)
  have base : 133 ≤ level y := by unfold level; omega
  apply stable (k := level x) lo (Bf16Grid.finite_width x) (by omega)
  · have h := Int.natAbs_add_le (term x + term y) (-(term y))
    rw [add_neg_cancel_right,Int.natAbs_neg,extent x] at h
    omega
  · have h := Int.natAbs_add_le (term x) (term y)
    rw [extent x] at h
    omega

def sign (x y : Word) :=
  decide (value x + value y < 0) || (negative x && negative y)

theorem residual (x y : Word) :
    convert (sign x y) (double (term x + term y).natAbs) =
      finite (sign x y, rank ((value x + value y).natAbs * 2^133)) := by
  have same : rank (double (term x + term y).natAbs) = rank (term x + term y).natAbs := by
    rcases le_total (level y) (level x) with le|le
    · exact ordered le
    · rw [add_comm]; exact ordered le
  rw [DirectBF16.correct _ (represented _),same,actual,actual,← add_mul,Int.natAbs_mul,
    Int.natAbs_pow]
  rfl

private theorem negativePart {x : Word} (h : negative x = true) :
    value x ≤ 0 ∧ (value x = 0 ↔ x.val = 32768) := by
  have neg := h
  simp only [negative,decide_eq_true_eq] at neg
  have zero : magnitude x = 0 ↔ x.val = 32768 := by
    unfold magnitude Bf16Grid.exponent
    split <;> omega
  simp only [value,h,ite_true,neg_one_mul]
  have pos : (0:ℤ) < 2 ^ shift x := by positivity
  rw [mul_eq_zero]
  constructor
  · exact mul_nonpos_of_nonpos_of_nonneg (by simp) pos.le
  · simp [ne_of_gt pos,zero]

theorem signedZero (x y : Word) :
    sign x y = (decide (value x+value y < 0) || (x.val == 32768 && y.val == 32768)) := by
  unfold sign
  by_cases lt : value x + value y < 0
  · simp [lt]
  rw [decide_eq_false lt,Bool.false_or,Bool.false_or,Bool.eq_iff_iff]
  simp only [Bool.and_eq_true,beq_iff_eq]
  constructor
  · rintro ⟨a,b⟩
    obtain ⟨ax,hx⟩ := negativePart a
    obtain ⟨ay,hy⟩ := negativePart b
    exact ⟨hx.mp (by omega),hy.mp (by omega)⟩
  · rintro ⟨a,b⟩
    simp [negative,a,b]

end
end ResidualAdd
