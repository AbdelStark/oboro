import SoftmaxSum

/-! A complete midpoint comparison after truncating the denominator.
The provisional significand can cross one integer by a tiny amount. -/
namespace SoftmaxRatio
open SoftmaxSum (Fits Ratio Format num approx)
open ScaledScore (mant power mag middle)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

variable {i d h r m u p n q : ℕ} {b : Ratio}

def base (b : Ratio) := 128*b.scale + b.lower

theorem packed (a : Format h r b) :
    power (base b) = b.scale ∧ mant (base b) = b.lower ∧
    base b % 2 = b.lower%2 := by
  have cap := a.small
  have norm := a.normal
  unfold base power mant
  by_cases z : b.scale = 0
  · split <;> omega
  · have := norm z; split <;> omega

theorem previous (a : Format h r b) (lt : i < base b) :
    2*middle i + 2^b.scale ≤ 4*(b.lower*2^b.scale) := by
  obtain ⟨step,val,_⟩ := packed a
  have eq : mag (base b) = b.lower*2^b.scale := by rw [mag,step,val]
  generalize he : base b = j at eq step lt
  cases j with
  | zero => omega
  | succ k =>
    have inc : power (k+1) ≤ power k + 1 := by unfold power; omega
    have cap := Nat.pow_le_pow_right (n := 2) (by decide) inc
    rw [step,pow_succ] at cap
    rw [← eq,ScaledScore.next]
    have m := ScaledScore.increasingMid.monotone (show i ≤ k by omega)
    rw [ScaledScore.significand k] at m
    nlinarith

theorem fractional (a : Fits d) (eq : h = d/2^101) (fmt : Format h r b) :
    4*b.lower*d < 4*b.numerator*2^101 + d ∧
    b.numerator*2^101 < (b.lower+1)*d := by
  have hi := (SoftmaxSum.head a).1
  have pos : 0 < h := by omega
  have le : b.lower*h ≤ b.numerator := by
    rw [fmt.floor]; exact Nat.div_mul_le_self _ _
  have lt : b.numerator < (b.lower+1)*h := by
    rw [← Nat.div_lt_iff_lt_mul pos,fmt.floor]; exact Nat.lt_succ_self _
  have tail : 4*b.lower*(d%2^101) < d :=
    calc
      _ ≤ 4*255*2^101 := Nat.mul_le_mul (by have := fmt.small; omega)
        (Nat.mod_lt _ (by decide : 0 < 2^101)).le
      _ < d := lt_of_lt_of_le (by decide) a.1
  have expand : d = h*2^101 + d%2^101 := by omega
  constructor
  · calc
      _ = 4*(b.lower*h)*2^101 + 4*b.lower*(d%2^101) := by
        conv => lhs; rhs; rw [expand]
        ring
      _ < _ := Nat.add_lt_add_of_le_of_lt (by omega) tail
  · calc
      _ < (b.lower+1)*h*2^101 := by omega
      _ ≤ _ := by
        rw [mul_assoc]
        exact Nat.mul_le_mul_left _ (by omega)

def twice (r : ℕ) := 2 * mag r * 2^133

def Up (d r i : ℕ) := middle i * d < twice r ∨
    middle i * d = twice r ∧ i%2 = 1

instance (d r i : ℕ) : Decidable (Up d r i) := by unfold Up; infer_instance

theorem grid (a : Format h r b) :
    twice r = 2 * b.numerator * 2^101 * 2^b.scale := by
  rw [twice,a.numerator,mul_assoc 2 (mag r),← SoftmaxSum.grid a.offset]
  ring

theorem earlier (a : Fits d) (eq : h = d/2^101) (fmt : Format h r b) (lt : i < base b) :
    middle i * d < twice r := by
  have one := Nat.mul_le_mul_right d (previous fmt lt)
  have two := Nat.mul_lt_mul_of_pos_right (fractional a eq fmt).1
    (by positivity : 0 < 2^b.scale)
  rw [grid fmt]
  linarith

theorem later (a : Fits d) (eq : h = d/2^101) (fmt : Format h r b) (lt : base b < i) :
    twice r < middle i * d := by
  have bound := Nat.mul_lt_mul_of_pos_right (fractional a eq fmt).2
    (by positivity : 0 < 2^b.scale)
  have ord : mag (base b+1) ≤ mag i := ScaledScore.increasing.monotone lt
  have next := ScaledScore.increasing (Nat.lt_succ_self i)
  rw [grid fmt,middle]
  rw [ScaledScore.next,(packed fmt).1,(packed fmt).2.1] at ord
  have scaled := Nat.mul_le_mul_right d ord
  have grow := Nat.mul_le_mul_right d next.le
  linarith

def factor (b : Ratio) := 2*b.lower + 1

theorem center (a : Format h r b) :
    Up d r (base b) ↔ factor b * d < 2*b.numerator*2^101 ∨
      factor b * d = 2*b.numerator*2^101 ∧ b.lower%2 = 1 := by
  obtain ⟨step,val,bit⟩ := packed a
  rw [Up,ScaledScore.significand,step,val,grid a,bit,factor,mul_right_comm _ (2^b.scale) d]
  have pos : 0 < 2^b.scale := by positivity
  rw [mul_lt_mul_iff_left₀ pos,mul_left_inj' pos.ne']

def top (d : ℕ) (b : Ratio) :=
  factor b * (d / 2^101) + factor b * (d%2^101) / 2^101

def bottom (d : ℕ) (b : Ratio) := factor b * (d%2^101) % 2^101

def above (d : ℕ) (b : Ratio) :=
  top d b < 2*b.numerator ∨
    top d b = 2*b.numerator ∧ bottom d b = 0 ∧ b.lower%2 = 1

instance (d : ℕ) (b : Ratio) : Decidable (above d b) := by unfold above; infer_instance

theorem packedProduct (d : ℕ) (b : Ratio) :
    factor b * d = top d b * 2^101 + bottom d b ∧ bottom d b < 2^101 := by
  refine ⟨?_,Nat.mod_lt _ (by decide)⟩
  have t := Nat.div_add_mod d (2^101)
  have f := Nat.div_add_mod (factor b * (d%2^101)) (2^101)
  calc
    _ = factor b * (2^101 * (d/2^101) + d%2^101) := congrArg (factor b * ·) t.symm
    _ = factor b*(d/2^101)*2^101 + factor b*(d%2^101) := by ring
    _ = _ := by unfold top bottom; rw [add_mul]; omega

theorem room (a : Fits d) (fmt : Format h r b) :
    factor b * (d%2^101) < 2^110 ∧ top d b < 2^52 ∧ 2*b.numerator < 2^52 := by
  have cap : factor b ≤ 511 := by have := fmt.small; unfold factor; omega
  have frac : factor b * (d%2^101) ≤ 511*2^101 := Nat.mul_le_mul cap (by omega)
  have high : factor b * (d/2^101) ≤ 511*2^42 := Nat.mul_le_mul cap (SoftmaxSum.head a).2.1
  have := fmt.room
  unfold top
  omega

theorem tie (a : Format h r b) : Up d r (base b) ↔ above d b := by
  rw [center a,above]
  obtain ⟨e,lt⟩ := packedProduct d b
  omega

def normalized (d r : ℕ) :=
  let b := approx (d/2^101) r
  base b + if above d b then 1 else 0

theorem rounds (a : Fits d) (r i : ℕ) : i < normalized d r ↔ Up d r i := by
  have fmt := SoftmaxSum.digits a rfl r
  let b := approx (d/2^101) r
  change i < base b + (if above d b then 1 else 0) ↔ _
  rcases lt_trichotomy i (base b) with h|h|h
  · exact iff_of_true (by omega) (.inl (earlier a rfl fmt h))
  · rw [h,tie fmt]
    change base b < base b + (if above d b then 1 else 0) ↔ above d b
    by_cases cond : above d b <;> simp [cond]
  · have z := later a rfl fmt h
    unfold Up
    split <;> omega

theorem cap (a : Fits d) (r : ℕ) : normalized d r ≤ r := by
  have le : mag r * 2^133 ≤ mag r * d := Nat.mul_le_mul_left _ a.1
  have gt := Nat.mul_lt_mul_of_pos_right (ScaledScore.increasing (Nat.lt_succ_self r))
    (show 0 < d by have := a.1; omega)
  have more : twice r < middle r * d := by unfold twice middle; linarith
  by_contra! h
  have p := (rounds a r r).mp h
  unfold Up at p
  omega

theorem zero (a : Fits d) : normalized d 0 = 0 := Nat.eq_zero_of_le_zero (cap a 0)

theorem unique (a : Fits d) (e : ∀ i, i < q ↔ Up d r i) : q = normalized d r := by
  have x := (e q).trans (rounds a r q).symm
  have y := (e (normalized d r)).trans (rounds a r _).symm
  omega

def words (xs : List ℕ) := xs.map (normalized (SoftmaxSum.sum xs))

theorem all {xs : List ℕ} (a : SoftmaxSum.Valid xs) :
    (words xs).length = xs.length ∧
    ∀ (i : ℕ) (hin : i < xs.length) (hout : i < (words xs).length),
      (words xs)[i] ≤ 16256 ∧ ∀ j, j < (words xs)[i] ↔ Up (SoftmaxSum.sum xs) xs[i] j := by
  refine ⟨List.length_map _,fun i hin hout => ?_⟩
  have fit := SoftmaxSum.size a
  simp only [words,List.getElem_map]
  exact ⟨(cap fit xs[i]).trans (a.2.2 _ (List.getElem_mem hin)),rounds fit xs[i]⟩

end
end SoftmaxRatio
