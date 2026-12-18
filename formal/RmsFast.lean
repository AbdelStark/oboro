import RmsSum

/-! The guard of the public RMS fast path. Relative errors are
independent bounds for individual binary64 operations. -/
namespace RmsFast
open RmsGrid RmsSum RmsEndpoint
open Bf16Grid (Word value exponent shift)
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 1500
set_option maxRecDepth 8192

def margin : ℝ := 1/2^36
def down : ℝ := 1-1/2^53
def up : ℝ := 1+1/2^53

structure Factor where
  c : ℝ
  lo : down ≤ c
  hi : c ≤ up

theorem pos (x : Factor) : 0 < x.c := lt_of_lt_of_le (by norm_num [down]) x.lo

structure Errors where
  scaled : Factor
  div : Factor
  root : Factor
  expand : Factor
  final : Factor

def lowerA (s : ℝ) (a : Factor) := s*(1-margin)*a.c
def upperA (s : ℝ) (a : Factor) := s*(1+margin)*a.c

variable {s n d : ℝ}

theorem denomBounds (p : 0 < n) (l : (1-1/2^38)*n ≤ s) (h : s ≤ (1+1/2^38)*n)
    (a b : Factor) :
    n/2 ≤ lowerA s a ∧ lowerA s a ≤ n*b.c ∧ n*b.c ≤ upperA s a ∧ upperA s a ≤ n*2 := by
  have k : 0 < s := by linarith
  have u := mul_le_mul_of_nonneg_left a.hi k.le
  have w := mul_le_mul_of_nonneg_left a.lo k.le
  have f := mul_le_mul_of_nonneg_left b.hi p.le
  have g := mul_le_mul_of_nonneg_left b.lo p.le
  unfold lowerA upperA
  unfold up at u f
  unfold down at w g
  unfold margin at *
  constructor
  · linarith
  constructor
  · linarith
  exact ⟨by linarith, by linarith⟩

theorem quotient (p : 0 < n) (q : 0 < d)
    (l : (1-1/2^38)*n ≤ s) (h : s ≤ (1+1/2^38)*n) (a b : Factor) :
    Real.sqrt (d / upperA s a * b.c) ≤ Real.sqrt (d/n) ∧
    Real.sqrt (d/n) ≤ Real.sqrt (d / lowerA s a * b.c) := by
  obtain ⟨r,t,u,_⟩ := denomBounds p l h a b
  have x : 0 < lowerA s a := lt_of_lt_of_le (by positivity) r
  have y : 0 < upperA s a := x.trans_le (t.trans u)
  constructor
  · apply Real.sqrt_le_sqrt
    rw [div_mul_eq_mul_div, div_le_div_iff₀ y p]
    linarith only [mul_le_mul_of_nonneg_left u q.le]
  · apply Real.sqrt_le_sqrt
    rw [div_mul_eq_mul_div, div_le_div_iff₀ p x]
    linarith only [mul_le_mul_of_nonneg_left t q.le]

def scaled (e : Errors) (f m : ℝ) :=
  f*e.root.c*m*e.expand.c*e.final.c

theorem sides (e : Errors) :
    e.root.c*(1-margin)*e.expand.c*e.final.c ≤ 1 ∧
    1 ≤ e.root.c*(1+margin)*e.expand.c*e.final.c := by
  have p := pos e.root
  have q := pos e.expand
  have r := pos e.final
  have w : 0 < up := by norm_num [up]
  have t : 0 < down := by norm_num [down]
  have v : 0 < 1-margin := by norm_num [margin]
  have u : 0 < 1+margin := by norm_num [margin]
  constructor
  · calc
      _ ≤ up * (1-margin) * up * up := by
        gcongr
        · exact e.root.hi
        · exact e.expand.hi
        · exact e.final.hi
      _ ≤ 1 := by norm_num [up,margin]
  · calc
      1 ≤ down * (1+margin) * down * down := by norm_num [down,margin]
      _ ≤ _ := by
        gcongr
        · exact e.root.lo
        · exact e.expand.lo
        · exact e.final.lo

def low (d s : ℝ) (e : Errors) :=
  scaled e (Real.sqrt (d / upperA s e.scaled * e.div.c)) (1-margin)
def high (d s : ℝ) (e : Errors) :=
  scaled e (Real.sqrt (d / lowerA s e.scaled * e.div.c)) (1+margin)

theorem bracket (p : 0 < n) (q : 0 < d) (l : (1-1/2^38)*n ≤ s)
    (h : s ≤ (1+1/2^38)*n) (a b : Errors) :
    low d s a ≤ Real.sqrt (d/n) ∧ Real.sqrt (d/n) ≤ high d s b := by
  constructor
  · refine le_trans ?_ (quotient p q l h a.scaled a.div).1
    unfold low scaled
    linarith only [mul_le_mul_of_nonneg_left (sides a).1
      (Real.sqrt_nonneg (d / upperA s a.scaled * a.div.c))]
  · refine le_trans (quotient p q l h b.scaled b.div).2 ?_
    unfold high scaled
    linarith only [mul_le_mul_of_nonneg_left (sides b).2
      (Real.sqrt_nonneg (d / lowerA s b.scaled * b.div.c))]

theorem signedBounds {x y z : ℝ} (m : ℝ) (l : x ≤ y) (h : y ≤ z) :
    min (m*x) (m*z) ≤ m*y ∧ m*y ≤ max (m*x) (m*z) := by
  rcases le_total 0 m with p | p
  · exact ⟨min_le_of_left_le (mul_le_mul_of_nonneg_left l p),
      le_max_of_le_right (mul_le_mul_of_nonneg_left h p)⟩
  · exact ⟨min_le_of_right_le (mul_le_mul_of_nonpos_left h p),
      le_max_of_le_left (mul_le_mul_of_nonpos_left l p)⟩

def quick (s d : ℝ) (a b : Errors) (x g y : Word) : Prop :=
  let m := (↑(value x * value g) : ℝ)
  let r := m*low d s a
  let t := m*high d s b
  value y - ulp y ≤ min r t ∧ max r t ≤ value y + ulp y

variable {xs : List Word} {u : FloatBits} {x g y : Word}

theorem fast (a : allowed u) (h : within xs) (c f : Errors)
    (pass : quick (estimate u xs) xs.length c f x g y) :
    accepts (denom u xs) xs.length x g y := by
  obtain ⟨lo,hi,p⟩ := estimateBounds a h
  have q : 0 < (xs.length : ℝ) := by exact_mod_cast h.1
  obtain ⟨l,r⟩ := bracket p q lo hi c f
  obtain ⟨i,j⟩ := signedBounds (↑(value x * value g) : ℝ) l r
  have ll := pass.1.trans i
  have rr := j.trans pass.2
  rw [accepts,target,abs_le]
  exact ⟨by linarith only [rr],by linarith only [ll]⟩

theorem verified (a : allowed u) (h : within xs) :
    ∃ r, build u xs = some (r,MagnitudeWords.zeros 10) ∧ r.length = 10 ∧
    ∀ x ∈ xs, ∀ g y : Word, exponent g ≠ 255 → exponent y ≠ 255 → ∀ c f : Errors,
      ((quick (estimate u xs) xs.length c f x g y ∨
        verdict r xs.length x g y = true) ↔ accepts (denom u xs) xs.length x g y) := by
  obtain ⟨r,s,l,t⟩ := RmsEndpoint.exact a h
  refine ⟨r,s,l,?_⟩
  intro x m g y eg ey c f
  rw [t x m g y eg ey]
  exact ⟨fun e => e.elim (fast a h c f) id, Or.inr⟩

end
end RmsFast
