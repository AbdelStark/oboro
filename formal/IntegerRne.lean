import RmsOperations

/-! Scale a quotient or square root to an integer grid fine enough
for its binary64 significand. Compare exact half steps on that grid. -/
namespace IntegerRne
open ResidualAdd (double power)
open BinaryRounding (bump nearest)
open DirectBF16 (Fits fits)
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 1600
set_option maxRecDepth 8192

variable {m d n k w q r : ℕ}

def step (m : ℕ) := 2^power m

def inc (u v q : ℕ) := if v < u ∨ u = v ∧ q%2 = 1 then 1 else 0

def ratio (m d : ℕ) :=
  let z := step (m/d)
  nearest m (d*z) * z

def root (m : ℕ) :=
  let z := step m.sqrt
  let q := m.sqrt / z
  (q + inc (4*m) (((2*q+1)*z)^2) q) * z

/-- RNE for the positive real x satisfying d x^k = m. Test the
midpoint after clearing powers of two. Allow a carry into bit 54. -/
def Rounded (k m d r : ℕ) : Prop :=
  ∃ e q : ℕ,
    2^52 ≤ q ∧ q < 2^53 ∧
    d*(q*2^e)^k ≤ m ∧ m < d*((q+1)*2^e)^k ∧
    r = (q + inc (2^k*m) (d*((2*q+1)*2^e)^k) q) * 2^e

theorem scale (h : 2^52 ≤ m) :
    2^52 ≤ m / step m ∧ m / step m < 2^53 := by
  have p := (Nat.le_log2 (by omega : m ≠ 0)).mpr h
  have small := Nat.log2_self_le (by omega : m ≠ 0)
  have large : m < 2^(m.log2+1) := Nat.lt_log2_self
  unfold step power
  rw [Nat.le_div_iff_mul_le (by positivity),Nat.div_lt_iff_lt_mul (by positivity),
    ←pow_add,←pow_add,show 52+(m.log2-52) = m.log2 by omega,
    show 53+(m.log2-52) = m.log2+1 by omega]
  exact ⟨small,large⟩

theorem represent {j : ℕ} (h : Rounded k m d r)
    (floor : ∀ a : ℕ, a ≤ j ↔ d*a^k ≤ m) :
    Fits r ∧ 0 < r ∧ j < 2*r ∧ r ≤ 2*j := by
  obtain ⟨e,q,l,t,a,b,c⟩ := h
  rw [←floor] at a
  have next : j < (q+1)*2^e := lt_of_not_ge (fun bad => (not_le_of_gt b) ((floor _).mp bad))
  let v := inc (2^k*m) (d*((2*q+1)*2^e)^k) q
  have bound : v ≤ 1 := by unfold v inc;split <;> decide
  have prev := Nat.mul_le_mul_right (2^e) (show q ≤ q+v by omega)
  have after := Nat.mul_le_mul_right (2^e) (show q+v ≤ q+1 by omega)
  have nz : 0 < q*2^e := Nat.mul_pos (by omega) (by positivity)
  have guard := Nat.mul_le_mul_right (2^e) (show q+1 ≤ 2*q by omega)
  rw [mul_assoc] at guard
  rw [show r = (q+v)*2^e from c]
  refine ⟨?_,by omega,by omega,by omega⟩
  rcases Nat.eq_or_lt_of_le (show q+v ≤ 2^53 by omega) with carry | normal
  · rw [carry,show 2^53*2^e = 2^52*2^(e+1) by rw [pow_succ];ring]
    exact fits (by decide) _
  exact fits normal _

theorem compare (m d z : ℕ) :
    let q := m/(d*z)
    bump q (m%(d*z)) (d*z) = inc (2*m) (d*((2*q+1)*z)) q := by
  dsimp only
  have t := Nat.div_add_mod m (d*z)
  have e : d*((2*(m/(d*z))+1)*z) = 2*((d*z)*(m/(d*z))) + d*z := by ring
  rw [e]
  unfold bump inc
  split_ifs <;> omega

theorem division (p : 0 < d) (big : 2^52 ≤ m/d) :
    Rounded 1 m d (ratio m d) := by
  let z := step (m/d)
  have zp : 0 < z := by unfold z step;positivity
  obtain ⟨l,t⟩ := scale big
  rw [Nat.div_div_eq_div_mul] at l t
  refine ⟨power (m/d),m/(d*z),l,t,?_,?_,?_⟩
  · rw [pow_one]
    rw [show d*(m/(d*z)*2^power (m/d)) = m/(d*z)*(d*z) by change d*(_*z) = _;ring]
    exact Nat.div_mul_le_self m (d*z)
  · rw [pow_one]
    rw [show d*((m/(d*z)+1)*2^power (m/d)) = (m/(d*z)+1)*(d*z) by change d*(_*z) = _;ring]
    exact (Nat.div_lt_iff_lt_mul (Nat.mul_pos p zp)).mp (Nat.lt_succ_self _)
  · simp only [ratio,nearest,pow_one,compare]
    rfl

theorem radical (big : 2^52 ≤ m.sqrt) : Rounded 2 m 1 (root m) := by
  obtain ⟨l,t⟩ := scale big
  let z := step m.sqrt
  let q := m.sqrt / z
  have zp : 0 < z := by unfold z step;positivity
  refine ⟨power m.sqrt,q,l,t,?_,?_,?_⟩
  · rw [one_mul,sq]
    exact Nat.le_sqrt.mp (Nat.div_mul_le_self m.sqrt z)
  · rw [one_mul,sq]
    exact Nat.sqrt_lt.mp ((Nat.div_lt_iff_lt_mul zp).mp (Nat.lt_succ_self q))
  · rw [one_mul]
    rfl

theorem ratioBounds (p : 0 < d) (big : 2^52 ≤ m/d) :
    Fits (ratio m d) ∧ 0 < ratio m d ∧ m/d < 2*ratio m d ∧ ratio m d ≤ 2*(m/d) := by
  refine represent (division p big) ?_
  intro a
  rw [pow_one,Nat.le_div_iff_mul_le p,mul_comm]

theorem rootBounds (big : 2^52 ≤ m.sqrt) :
    Fits (root m) ∧ 0 < root m ∧ m.sqrt < 2*root m ∧ root m ≤ 2*m.sqrt := by
  refine represent (radical big) ?_
  intro a
  rw [one_mul,sq,Nat.le_sqrt]

end
end IntegerRne
