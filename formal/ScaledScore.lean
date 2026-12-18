import DirectBF16

/-! BF16 attention score scaling. All comparisons use squares of
nonnegative magnitudes on the common grid of 2^-268. -/
namespace ScaledScore
open DirectBF16 (Fits fits)
open Bf16Grid (Word magnitude shift value negative exponent)
noncomputable section

set_option maxHeartbeats 650000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

variable {i j d r : ℕ}

def power (i : ℕ) := i/128 - 1
def mant (i : ℕ) := i%128 + if i < 128 then 0 else 128
def mag (i : ℕ) := mant i * 2^power i
def middle (i : ℕ) := mag i + mag (i+1)

theorem code (x : Word) (ok : exponent x ≠ 255) :
    x.val%32768 < 32640 ∧ mag (x.val%32768) = (value x).natAbs := by
  have div : x.val%32768 / 128 = exponent x := by unfold exponent; omega
  have low : x.val%32768 < 128 ↔ exponent x = 0 := by omega
  have frac : x.val%32768%128 = x.val%128 := by omega
  have bound : exponent x < 256 := by unfold exponent; omega
  refine ⟨by omega,?_⟩
  simp only [mag,mant,power,div,low,frac,value,magnitude,shift,Int.natAbs_mul,
    Int.natAbs_pow,Int.natAbs_natCast]
  split_ifs <;> simp

theorem limit (i : ℕ) : mant i < 256 := by
  unfold mant
  split <;> omega

theorem next (i : ℕ) : mag (i+1) = (mant i + 1)*2^power i := by
  by_cases same : power (i+1) = power i
  · have eq : mant (i+1) = mant i + 1 := by
      unfold power at same
      unfold mant
      split_ifs <;> omega
    rw [mag,same,eq]
  · have step : power (i+1) = power i + 1 := by unfold power at *; omega
    have pair : mant i = 255 ∧ mant (i+1) = 128 := by
      unfold power at step
      unfold mant
      split_ifs <;> omega
    rw [mag,step,pow_succ,pair.1,pair.2]
    ring

theorem increasing : StrictMono mag := by
  apply strictMono_nat_of_lt_succ
  intro i
  rw [next,mag]
  exact Nat.mul_lt_mul_of_pos_right (by omega) (by positivity)

theorem increasingMid : StrictMono middle := by
  intro i j h
  exact Nat.add_lt_add (increasing h) (increasing (Nat.succ_lt_succ h))

theorem significand (i : ℕ) : middle i = (2*mant i + 1)*2^power i := by
  rw [middle,next,mag]
  ring

def square (r : ℕ) := 4 * mag r ^ 2
def threshold (d i : ℕ) := d * middle i ^ 2

/-- Apart from the scale, the intermediate addition has at most nine
bits, the square at most eighteen and the width product at most 32. -/
theorem exact (cap : i < 32640) (width : d ≤ 16384) :
    Fits (mag i) ∧ Fits (middle i) ∧ Fits (square i) ∧
    Fits (middle i ^ 2) ∧ Fits (threshold d i) ∧
    middle i < 2^262 ∧ threshold d i < 2^538 ∧ square i < 2^524 := by
  have b := limit i
  have e : power i ≤ 253 := by unfold power; omega
  have c : 2*mant i + 1 < 512 := by omega
  have h : (2*mant i + 1)^2 < 2^18 :=
    Nat.pow_lt_pow_left c (by decide)
  have f : d*(2*mant i + 1)^2 < 2^32 :=
    lt_of_le_of_lt (Nat.mul_le_mul_right _ width) (Nat.mul_lt_mul_of_pos_left h (by decide))
  have g : 4*mant i^2 < 2^18 :=
    Nat.mul_lt_mul_of_pos_left (Nat.pow_lt_pow_left b (by decide)) (by decide)
  have bound : 2^power i ≤ 2^253 := Nat.pow_le_pow_right (by decide) e
  have magBound : middle i < 2^262 := by
    rw [significand]
    exact lt_of_le_of_lt (Nat.mul_le_mul_left _ bound)
      (Nat.mul_lt_mul_of_pos_right c (by decide))
  have limit2 := Nat.pow_lt_pow_left magBound (show 2 ≠ 0 by decide)
  have t : threshold d i < 2^538 :=
    lt_of_le_of_lt (Nat.mul_le_mul_right _ width) (Nat.mul_lt_mul_of_pos_left limit2 (by decide))
  have s : square i < 2^524 := by
    rw [square,mag,mul_pow,← mul_assoc]
    exact lt_of_le_of_lt (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left bound 2))
      (Nat.mul_lt_mul_of_pos_right g (by decide))
  refine ⟨fits (v := mant i) (by omega) _,?_,?_,?_,?_,magBound,t,s⟩
  · rw [significand]
    exact fits (by omega) _
  · rw [square,mag,mul_pow,← mul_assoc,← pow_mul]
    exact fits (by omega) _
  · rw [significand,mul_pow,← pow_mul]
    exact fits (by omega) _
  · rw [threshold,significand,mul_pow,← mul_assoc,← pow_mul]
    exact fits (by omega) _

abbrev up (d r i : ℕ) :=
  square r > threshold d i ∨ square r = threshold d i ∧ i % 2 = 1

theorem ordered (pos : 0 < d) {i j : ℕ} (lt : i < j) :
    threshold d i < threshold d j :=
  Nat.mul_lt_mul_of_pos_left (Nat.pow_lt_pow_left (increasingMid lt) (by decide)) pos

theorem stops (pos : 0 < d) (r : ℕ) : ¬up d r r := by
  have lt : 2*mag r < middle r := by
    have := increasing (show r < r+1 by omega)
    unfold middle
    omega
  have h : square r < threshold d r := by
    have s : square r = (2*mag r)^2 := by rw [square,mul_pow]; rfl
    rw [s]
    exact lt_of_lt_of_le (Nat.pow_lt_pow_left lt (by decide))
      (Nat.le_mul_of_pos_left _ pos)
  unfold up
  omega

theorem below (pos : 0 < d) (h : up d r j) (le : i ≤ j) : up d r i := by
  rcases le.eq_or_lt with eq | lt
  · exact eq ▸ h
  · have := ordered pos lt
    unfold up at *
    omega

def search (d r : ℕ) : ℕ → ℕ → ℕ → ℕ
  | 0,lo,_ => lo
  | n+1,lo,hi =>
    if lo < hi then
      let mid := lo+(hi-lo)/2
      if up d r mid then search d r n (mid+1) hi else search d r n lo mid
    else lo

/-- At every finite cut the larger candidate wins precisely on
the high side of the midpoint, with ties going to even. -/
def Rounds (d r z : ℕ) := ∀ i, i < z ↔ up d r i

theorem loop (pos : 0 < d) {n lo hi : ℕ} (le : lo ≤ hi)
    (fuel : hi-lo < 2^n) (left : ∀ i < lo, up d r i) (right : ¬up d r hi) :
    Rounds d r (search d r n lo hi) := by
  have endCase {l h : ℕ} (eq : l = h) (a : ∀ i < l, up d r i)
      (b : ¬up d r h) : Rounds d r l := by
    intro i
    exact ⟨a i,fun t => lt_of_not_ge (fun ge => b (below pos t (by omega)))⟩
  induction n generalizing lo hi with
  | zero =>
    rw [search]
    rw [pow_zero] at fuel
    exact endCase (by omega) left right
  | succ n ih =>
    rw [pow_succ] at fuel
    rw [search]
    split
    · dsimp only
      split
      next move =>
        exact ih (by omega) (by omega) (fun _ lt => below pos move (by omega)) right
      next stay =>
        exact ih (by omega) (by omega) left stay
    · exact endCase (by omega) left right

def scaled (x : Word) (d : ℕ) :=
  (negative x,search d (x.val%32768) 15 0 (x.val%32768))

theorem rounds (x : Word) (ok : exponent x ≠ 255) (pos : 0 < d) :
    (scaled x d).1 = negative x ∧ Rounds d (x.val%32768) (scaled x d).2 ∧
    (scaled x d).2 ≤ x.val%32768 ∧ (scaled x d).2 < 32640 := by
  have cap := (code x ok).1
  have h : Rounds d (x.val%32768) (scaled x d).2 :=
    loop (n := 15) (lo := 0) pos (by omega) (by omega) (by simp) (stops pos _)
  have bound : (scaled x d).2 ≤ x.val%32768 :=
    le_of_not_gt (fun lt => stops pos _ ((h _).mp lt))
  exact ⟨rfl,h,bound,by omega⟩

theorem unique {a b : ℕ} (ha : Rounds d r a) (hb : Rounds d r b) : a = b := by
  have := (ha a).trans (hb a).symm
  have := (ha b).trans (hb b).symm
  omega

/-- True input to the final rounding, in units of 2^-133. -/
def target (d r : ℕ) : ℝ := mag r / Real.sqrt d

theorem midpoint (pos : 0 < d) (r i : ℕ) :
    up d r i ↔ (middle i : ℝ) / 2 < target d r ∨
      target d r = (middle i : ℝ) / 2 ∧ i % 2 = 1 := by
  have p : 0 < (d : ℝ) := by exact_mod_cast pos
  have s := Real.sqrt_pos_of_pos p
  have t : 0 ≤ target d r := by unfold target; positivity
  have a : 0 ≤ (middle i : ℝ)/2 := by positivity
  have eq : target d r ^ 2 = (mag r : ℝ)^2 / d := by
    rw [target,div_pow,Real.sq_sqrt p.le]
  have lt : (middle i : ℝ)/2 < target d r ↔ threshold d i < square r := by
    rw [← sq_lt_sq₀ a t,eq,div_pow,lt_div_iff₀ p]
    have sym : (middle i : ℝ)^2 / 2^2 * d = d * middle i ^ 2 / 4 := by ring
    rw [sym,div_lt_iff₀ (by norm_num : (0:ℝ) < 4),mul_comm _ (4:ℝ)]
    unfold threshold square
    norm_cast
  have same : target d r = (middle i : ℝ)/2 ↔ square r = threshold d i := by
    rw [← sq_eq_sq₀ t a,eq,div_pow,div_eq_div_iff p.ne' (by norm_num),
      mul_comm _ (d:ℝ),show (2:ℝ)^2 = 4 by norm_num,mul_comm _ (4:ℝ)]
    unfold threshold square
    norm_cast
  rw [lt,same]

theorem correct (x : Word) (ok : exponent x ≠ 255) (pos : 0 < d) (i : ℕ) :
    i < (scaled x d).2 ↔
      (middle i : ℝ)/2 < (value x).natAbs / Real.sqrt d ∨
      ((value x).natAbs : ℝ) / Real.sqrt d = (middle i : ℝ)/2 ∧ i % 2 = 1 := by
  rw [(rounds x ok pos).2.1 i,midpoint pos,← (code x ok).2]
  rfl

theorem table (x : Word) :
    scaled x 128 =
      (negative x,(scaled ⟨x.val%32768,by omega⟩ 128).2) := by
  simp only [scaled,Nat.mod_mod]

end
end ScaledScore
