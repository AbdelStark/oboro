import Bf16Grid

/-! Direct binary64 to BF16 rounding on the exact product grid.
The magnitude is measured in units of 2^-266. Zero signs are
passed separately, including for a product of negative zero. -/
namespace DirectBF16
open BinaryRounding (rank nearest unit finite order sign)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

variable {m : ℕ}

def evenRound (q r half : ℕ) :=
  q + if half < r ∨ r = half ∧ q%2 = 1 then 1 else 0

/-- A magnitude smaller than the first BF16 normal is provisionally
rounded to binary32 before the top bits are taken. -/
def slow (neg : Bool) (x : ℕ) :=
  let coarse := nearest x (2^117) / 65536
  let lo := if coarse * 2^133 > x then coarse - 1 else coarse
  let mid := lo*2^133 + 2^132
  let up := if x > mid ∨ x = mid ∧ lo%2 = 1 then 1 else 0
  some (sign neg + (lo + up))

theorem correctFloor (x : ℕ) :
    let coarse := nearest x (2^117) / 65536
    (if coarse * 2^133 > x then coarse - 1 else coarse) = x / 2^133 := by
  dsimp only [nearest,BinaryRounding.bump]
  split_ifs <;> omega

theorem subnormal (neg : Bool) (small : m < 2^140) :
    slow neg m = finite (neg,rank m) := by
  have sm : unit m = 133 := by
    by_cases zero : m = 0
    · subst m; decide
    have := (Nat.log2_lt zero).mpr small
    unfold unit
    omega
  have size : rank m < 32640 := by
    simp only [rank,sm,nearest,BinaryRounding.bump]
    split <;> omega
  change slow neg m = if rank m < 32640 then some (sign neg + rank m) else none
  rw [ite_eq_left size]
  unfold slow
  dsimp only
  rw [correctFloor m]
  simp only [rank,sm,nearest,BinaryRounding.bump,Option.some.injEq]
  split_ifs <;> omega

/-- The unclipped binary64 normal path. The significand includes
the implicit leading one. -/
def fast (neg : Bool) (biased sig : ℕ) :=
  let lo := (biased - 896)*128 + sig/2^45%128
  let rounded := evenRound lo (sig%2^45) (2^44)
  if rounded = 32640 then none else some (sign neg + rounded)

theorem normal (neg : Bool) {sig : ℕ} (a : 140 ≤ m.log2) (b : m.log2 ≤ 393)
    (lo : 2^52 ≤ sig) (hi : sig < 2^53) (exactly : m = sig * 2^(m.log2-52)) :
    fast neg (m.log2+757) sig = finite (neg,rank m) := by
  have sm : unit m = 45 + (m.log2-52) := by unfold unit; omega
  have eq : nearest m (2^unit m) = nearest sig (2^45) := by
    conv_lhs =>
      arg 1
      rw [exactly]
    rw [sm,pow_add,BinaryRounding.scale _ _ (by positivity)]
  have total : rank m = evenRound ((m.log2+757-896)*128+sig/2^45%128)
      (sig%2^45) (2^44) := by
    rw [rank,eq,sm]
    simp only [evenRound,nearest,BinaryRounding.bump]
    split_ifs <;> omega
  have top := BinaryRounding.upper m
  have cap : rank m ≤ 32640 := by unfold rank; omega
  simp only [fast,finite,← total]
  split_ifs <;> first | rfl | omega

theorem overflow (neg : Bool) (high : 2^394 ≤ m) :
    finite (neg,rank m) = none := by
  have u : rank (2^394) = 32640 := by decide +kernel
  have h := order high
  simp only [finite,ite_eq_right (show ¬ rank m < 32640 by omega)]

def convert (neg : Bool) (x : ℕ) :=
  if x < 2^140 then slow neg x
  else if x < 2^394 then fast neg (x.log2+757) (x/2^(x.log2-52))
  else none

def Fits (x : ℕ) := 2^(x.log2-52) ∣ x

theorem correct (neg : Bool) (h : Fits m) :
    convert neg m = finite (neg,rank m) := by
  unfold convert
  split
  next small => exact subnormal neg small
  next big =>
    split
    next finite =>
      have nz : m ≠ 0 := by omega
      have low := (Nat.le_log2 nz).mpr (le_of_not_gt big)
      refine normal neg low (by have := (Nat.log2_lt nz).mpr finite; omega) ?_ ?_
        (Nat.div_mul_cancel h).symm
      · rw [Nat.le_div_iff_mul_le (by positivity),← pow_add,
            show 52+(m.log2-52) = m.log2 by omega]
        exact Nat.log2_self_le nz
      · rw [Nat.div_lt_iff_lt_mul (by positivity),← pow_add,
            show 53+(m.log2-52) = m.log2+1 by omega]
        exact Nat.lt_log2_self
    next large => exact (overflow neg (le_of_not_gt large)).symm

theorem fits {v : ℕ} (size : v < 2^53) (e : ℕ) : Fits (v*2^e) := by
  by_cases zero : v = 0
  · simp [zero,Fits]
  have := (Nat.log2_lt zero).mpr size
  unfold Fits
  rw [BinaryRounding.log_shift zero]
  exact dvd_mul_of_dvd_right (pow_dvd_pow 2 (show v.log2+e-52 ≤ e by omega)) v

open Bf16Grid (Word magnitude shift value negative)

theorem product (x y : Word) :
    convert (xor (negative x) (negative y)) (magnitude x * magnitude y * 2^(shift x+shift y)) =
      finite (xor (negative x) (negative y),rank (value x * value y).natAbs) := by
  have mag := Nat.mul_lt_mul_of_lt_of_lt (Bf16Grid.finite_width x) (Bf16Grid.finite_width y)
  rw [correct _ (fits (by omega : magnitude x * magnitude y < 2^53) _)]
  have ab (v : Word) : (value v).natAbs = magnitude v * 2^shift v := by
    unfold value
    split <;> simp [Int.natAbs_mul,Int.natAbs_pow]
  rw [Int.natAbs_mul,ab,ab,pow_add]
  congr 3
  ring

end
end DirectBF16
