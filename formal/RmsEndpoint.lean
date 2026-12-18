import RmsGrid

/-! Compare the signed endpoints of the served BF16 bin to the
exact RMS result, without computing its square root in the check. -/
namespace RmsEndpoint
open RmsGrid
open Bf16Grid (Word value exponent shift)
open ResidualAdd (signed)
open SparseOrder (order)
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 1500
set_option maxRecDepth 8192

variable {d n : ℕ} {u : FloatBits} {xs : List Word} {x g y : Word} {r : List ℕ}

def realOrder (x y : ℝ) : Ordering := if x < y then .lt else if y < x then .gt else .eq
def target (d n : ℕ) (x g : Word) : ℝ :=
  (↑(value x * value g) : ℝ) * Real.sqrt ((d : ℝ)/n)

theorem signs (j k : ℤ) (p q : ℝ) (a : 0 < p) (b : 0 < q) :
    (if j.sign < k.sign then Ordering.lt
     else if k.sign < j.sign then .gt
     else if j = 0 then .eq
     else if j < 0 then (realOrder |(j:ℝ)*p| |(k:ℝ)*q|).swap
     else realOrder |(j:ℝ)*p| |(k:ℝ)*q|) =
    realOrder ((j:ℝ)*p) ((k:ℝ)*q) := by
  rcases lt_trichotomy j 0 with jn|rfl|jp <;>
    rcases lt_trichotomy k 0 with kn|rfl|kp
  · have l : (j:ℝ)*p < 0 := mul_neg_of_neg_of_pos (by exact_mod_cast jn) a
    have m : (k:ℝ)*q < 0 := mul_neg_of_neg_of_pos (by exact_mod_cast kn) b
    simp [Int.sign_eq_neg_one_of_neg jn,Int.sign_eq_neg_one_of_neg kn,jn.ne,jn,
      abs_of_neg l,abs_of_neg m,realOrder]
    split_ifs <;> first | rfl | linarith
  · have l : (j:ℝ)*p < 0 := mul_neg_of_neg_of_pos (by exact_mod_cast jn) a
    simp [Int.sign_eq_neg_one_of_neg jn,realOrder,l]
  · have l : (j:ℝ)*p < 0 := mul_neg_of_neg_of_pos (by exact_mod_cast jn) a
    have m : 0 < (k:ℝ)*q := mul_pos (by exact_mod_cast kp) b
    simp [Int.sign_eq_neg_one_of_neg jn,Int.sign_eq_one_of_pos kp,realOrder,l.trans m]
  · have m : (k:ℝ)*q < 0 := mul_neg_of_neg_of_pos (by exact_mod_cast kn) b
    simp [Int.sign_eq_neg_one_of_neg kn,realOrder,m,not_lt.mpr m.le]
  · simp [realOrder]
  · have m : 0 < (k:ℝ)*q := mul_pos (by exact_mod_cast kp) b
    simp [Int.sign_eq_one_of_pos kp,realOrder,m]
  · have l : 0 < (j:ℝ)*p := mul_pos (by exact_mod_cast jp) a
    have m : (k:ℝ)*q < 0 := mul_neg_of_neg_of_pos (by exact_mod_cast kn) b
    simp [Int.sign_eq_one_of_pos jp,Int.sign_eq_neg_one_of_neg kn,realOrder,
      m.trans l,not_lt.mpr (m.trans l).le]
  · have l : 0 < (j:ℝ)*p := mul_pos (by exact_mod_cast jp) a
    simp [Int.sign_eq_one_of_pos jp,realOrder,l,not_lt.mpr l.le]
  · have l : 0 < (j:ℝ)*p := mul_pos (by exact_mod_cast jp) a
    have m : 0 < (k:ℝ)*q := mul_pos (by exact_mod_cast kp) b
    simp [Int.sign_eq_one_of_pos jp,Int.sign_eq_one_of_pos kp,jp.ne',not_lt.mpr jp.le,
      abs_of_pos l,abs_of_pos m]

theorem compareSquare (pos : 0 < n) (x g y : Word) (d : ℕ) (j : ℤ) :
    order (lhs n y j) (rhs d x g) =
      realOrder |(endpoint y j : ℝ)| |target d n x g| := by
  have p : 0 < (n : ℝ) := by exact_mod_cast pos
  have den : (target d n x g)^2 = (↑(value x * value g) : ℝ)^2 * d / n := by
    rw [target,mul_pow,Real.sq_sqrt (by positivity),mul_div_assoc]
  have l : (lhs n y j : ℝ) = (endpoint y j : ℝ)^2 * n := by
    simp only [lhs,Nat.cast_mul,Nat.cast_pow,Nat.cast_natAbs,Int.cast_abs,sq_abs,mul_comm]
  have b : (rhs d x g : ℝ) = (↑(value x * value g) : ℝ)^2 * d := by
    simp only [rhs,Nat.cast_mul,Nat.cast_pow,Nat.cast_natAbs,Int.cast_abs,sq_abs]
  have low : |(endpoint y j : ℝ)| < |target d n x g| ↔ lhs n y j < rhs d x g := by
    rw [← sq_lt_sq,den,lt_div_iff₀ p,← l,← b,Nat.cast_lt]
  have high : |target d n x g| < |(endpoint y j : ℝ)| ↔ rhs d x g < lhs n y j := by
    rw [← sq_lt_sq,den,div_lt_iff₀ p,← l,← b,Nat.cast_lt]
  simp only [order,realOrder,low,high]

def check (r : List ℕ) (x g y : Word) (d : ℕ) (j : ℤ) :=
  let m := factors x g
  if j.sign < m.sign then Ordering.lt
  else if m.sign < j.sign then .gt
  else if j = 0 then .eq
  else
    let o := SparseOrder.cmp r (j.natAbs^2) (m.natAbs^2*d) (offset x g y)
    if j < 0 then o.swap else o

theorem compared (ok : MagnitudeWords.valid r)
    (read : MagnitudeWords.read r = n*2^50) (pos : 0 < n) (len : 0 < d) (cap : d ≤ 16384)
    (j : ℤ) (ex : exponent x ≠ 255) (eg : exponent g ≠ 255) (ey : exponent y ≠ 255)
    (range : signed y-1 ≤ j ∧ j ≤ signed y+1) :
    check r x g y d j = realOrder (endpoint y j) (target d n x g) := by
  have s := signs j (factors x g) (2^shift y)
    (2^(shift x+shift g) * Real.sqrt ((d : ℝ)/n)) (by positivity) (by positivity)
  have e : (endpoint y j : ℝ) = j * (2:ℝ)^shift y := by simp [endpoint]
  have z : target d n x g =
      (factors x g : ℝ) * (2^(shift x+shift g) * Real.sqrt ((d : ℝ)/n)) := by
    simp only [target,factors,unpack,Int.cast_mul,Int.cast_pow,Int.cast_ofNat,pow_add]
    ring
  rw [← e,← z] at s
  simp only [check,exactCmp r ok n read x g y d cap j ex eg ey range,compareSquare pos]
  exact s

def verdict (r : List ℕ) (d : ℕ) (x g y : Word) : Bool :=
  check r x g y d (signed y - 1) != Ordering.gt &&
  check r x g y d (signed y + 1) != Ordering.lt

def ulp (y : Word) := (2 : ℝ)^shift y
def accepts (n d : ℕ) (x g y : Word) :=
  |(value y : ℝ) - target d n x g| ≤ ulp y

theorem le (u v : ℝ) : realOrder u v ≠ .gt ↔ u ≤ v := by
  unfold realOrder
  split_ifs <;> simp_all
  linarith

theorem ge (u v : ℝ) : realOrder u v ≠ .lt ↔ v ≤ u := by
  unfold realOrder
  split_ifs <;> simp_all

theorem test (ok : MagnitudeWords.valid r)
    (read : MagnitudeWords.read r = n*2^50) (pos : 0 < n) (len : 0 < d) (cap : d ≤ 16384)
    (ex : exponent x ≠ 255) (eg : exponent g ≠ 255) (ey : exponent y ≠ 255) :
    verdict r d x g y = true ↔ accepts n d x g y := by
  have cmp := fun j => compared ok read pos len cap j ex eg ey
  have l : (endpoint y (signed y - 1) : ℝ) = value y - ulp y := by
    rw [endpoint,unpack,ulp];push_cast;ring
  have h : (endpoint y (signed y + 1) : ℝ) = value y + ulp y := by
    rw [endpoint,unpack,ulp];push_cast;ring
  simp only [verdict,Bool.and_eq_true,bne_iff_ne,cmp _ (by omega : signed y-1 ≤ signed y-1 ∧ signed y-1 ≤ signed y+1),
    cmp _ (by omega : signed y-1 ≤ signed y+1 ∧ signed y+1 ≤ signed y+1),le,ge,l,h,accepts,abs_le]
  constructor <;> rintro ⟨a,b⟩ <;> constructor <;> linarith

theorem exact (a : allowed u) (h : within xs) :
    ∃ r, build u xs = some (r,MagnitudeWords.zeros 10) ∧ r.length = 10 ∧
    ∀ x ∈ xs, ∀ g y : Word, exponent g ≠ 255 → exponent y ≠ 255 →
    (verdict r xs.length x g y = true ↔ accepts (denom u xs) xs.length x g y) := by
  obtain ⟨p,v,ok,b,e⟩ := stored a h
  exact ⟨p,v,b,fun _ m _ _ eg ey => test ok e (size a h).1 h.1 h.2.1 (h.2.2 _ m) eg ey⟩

end
end RmsEndpoint
