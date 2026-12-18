import RmsFast

/-! Scale back to hardware units at each operation. Only require the
binary64 relative error bound away from overflow and underflow. -/
namespace RmsOperations
open RmsGrid RmsSum RmsEndpoint RmsFast
open Bf16Grid (Word value exponent shift)
noncomputable section
set_option maxHeartbeats 1300000
set_option exponentiation.threshold 1500
set_option maxRecDepth 8192

def Normal (x : ℝ) := x = 0 ∨ 1/2^700 ≤ |x| ∧ |x| ≤ 2^700
def Accurate (f : ℝ → ℝ) := ∀ x, Normal x → |f x - x| * 2^53 ≤ |x|

variable {s d x y a b : ℝ} {f : ℝ → ℝ} {i : ℤ}

theorem factor (ok : Accurate f) (h : Normal x) :
    ∃ c : Factor, f x = x*c.c := by
  have t := ok x h
  by_cases z : x = 0
  · subst x
    refine ⟨⟨1,by norm_num [down],by norm_num [up]⟩,?_⟩
    rw [sub_zero,abs_zero] at t
    rw [zero_mul]
    exact abs_eq_zero.mp (le_antisymm (by linarith) (abs_nonneg _))
  have ab : |f x / x - 1| * 2^53 ≤ 1 := by
    rw [div_sub_one z,abs_div,div_mul_eq_mul_div,div_le_iff₀ (abs_pos.mpr z),one_mul]
    exact t
  have c := le_abs_self (f x / x - 1)
  have e := neg_le_abs (f x / x - 1)
  refine ⟨⟨f x/x,by unfold down; linarith, by unfold up; linarith⟩,?_⟩
  exact (mul_div_cancel₀ _ z).symm

theorem size (c : Factor) : 1/2 ≤ c.c ∧ c.c ≤ 2 :=
  ⟨le_trans (by norm_num [down]) c.lo,c.hi.trans (by norm_num [up])⟩

def Span (l h x : ℝ) := l ≤ x ∧ x ≤ h

theorem prod {l h j k : ℝ} (p : 0 ≤ l) (q : 0 ≤ j)
    (r : Span l h x) (t : Span j k y) :
    Span (l*j) (h*k) (x*y) :=
  ⟨mul_le_mul r.1 t.1 q (p.trans r.1),
    mul_le_mul r.2 t.2 (q.trans t.1) ((p.trans r.1).trans r.2)⟩

theorem extend {l h j k : ℝ} (r : Span l h x) (v : j ≤ l) (w : h ≤ k) :
    Span j k x := ⟨v.trans r.1,r.2.trans w⟩

theorem normal {l h : ℝ} (r : Span l h x) (v : 1/2^700 ≤ l) (w : h ≤ 2^700) :
    Normal x := by
  right
  have p := v.trans r.1
  rw [abs_of_nonneg (le_trans (by positivity) p)]
  exact ⟨p,r.2.trans w⟩

def side (f : ℝ → ℝ) (s d : ℝ) (i : ℤ) (a b : ℝ) : ℝ :=
  let v := f (s/2^266*a)
  let r := f (Real.sqrt (f (d/v)))
  2^133 * f (i/2^266 * f (r*b))

theorem signedProduct (bnd : |i| < 2^522) (r : Span (1/2^148) (2^98) x) :
    Normal (i/2^266 * x) := by
  by_cases z : i = 0
  · exact Or.inl (by simp [z])
  have pi := abs_pos.mpr z
  have b : 1 ≤ |(i:ℝ)| := by exact_mod_cast (show 1 ≤ |i| by omega)
  have c : |(i:ℝ)| < 2^522 := by exact_mod_cast bnd
  have v : Span (1/2^266) (2^256) (|(i:ℝ)| / 2^266) := by
    constructor <;> linarith
  have t := prod (by positivity) (by positivity) v r
  right
  rw [abs_mul,abs_div,abs_of_pos (by positivity : (0:ℝ) < 2^266),
    abs_of_pos (lt_of_lt_of_le (by positivity) r.1)]
  exact extend t (by norm_num) (by norm_num)

theorem sqroot (q : Span (1/2^280) (2^180) x) :
    Span (1/2^140) (2^90) (Real.sqrt x) := by
  constructor
  · calc
      _ = Real.sqrt ((1 / 2^140)^2) := (Real.sqrt_sq (by positivity)).symm
      _ ≤ _ := Real.sqrt_le_sqrt (le_trans (by norm_num) q.1)
  · calc
      _ ≤ Real.sqrt ((2^90)^2) := Real.sqrt_le_sqrt (q.2.trans (by norm_num))
      _ = _ := Real.sqrt_sq (by positivity)

theorem denom (s0 : Span (2^116) (2^538) s) (a0 : Span (1/2) 2 a) :
    Span (1/2^151) (2^273) (s/2^266 * a) := by
  have u : Span (1/2^150) (2^272) (s/2^266) := by
    have := s0.1
    have := s0.2
    constructor <;> linarith
  exact extend (prod (by positivity) (by positivity) u a0) (by norm_num) (by norm_num)

theorem ratio (d0 : Span 1 16384 d) (r : Span (1/2^152) (2^274) x) :
    Span (1/2^274) (2^166) (d / x) := by
  have p := lt_of_lt_of_le (by positivity) r.1
  constructor
  · rw [le_div_iff₀ p]
    linarith only [r.2,d0.1]
  · rw [div_le_iff₀ p]
    linarith only [r.1,d0.2]

theorem normalize (s d a b : ℝ) (i : ℤ) (e : Errors) :
    2^133 * (i/2^266 * (Real.sqrt (d / (s/2^266*a*e.scaled.c) * e.div.c) * e.root.c *
      b*e.expand.c)*e.final.c) =
    i * scaled e (Real.sqrt (d / (s*a*e.scaled.c)*e.div.c)) b := by
  have t : d / (s/2^266*a*e.scaled.c) * e.div.c =
      (2^133)^2 * (d / (s*a*e.scaled.c)*e.div.c) := by
    rw [div_mul_eq_mul_div,div_mul_eq_mul_div,div_mul_eq_mul_div,div_div_eq_mul_div]
    ring
  rw [t,Real.sqrt_mul (by positivity),Real.sqrt_sq (by positivity),scaled]
  ring

theorem operations (ok : Accurate f) (s0 : Span (2^116) (2^538) s)
    (d0 : Span 1 16384 d) (a0 : Span (1/2) 2 a) (b0 : Span (1/2) 2 b)
    (bnd : |i| < 2^522) :
    ∃ e : Errors, side f s d i a b =
    i * scaled e (Real.sqrt (d / (s*a*e.scaled.c)*e.div.c)) b := by
  have m := denom s0 a0
  obtain ⟨j,eq⟩ := factor ok (normal m (by norm_num) (by norm_num))
  have v := prod (by positivity) (by positivity) m (size j)
  have va : Span (1/2^152) (2^274) (f (s/2^266*a)) := by
    rw [eq]
    exact extend v (by norm_num) (by norm_num)
  have div := ratio d0 va
  obtain ⟨k,de⟩ := factor ok (normal div (by norm_num) (by norm_num))
  have q : Span (1/2^280) (2^180) (f (d / f (s/2^266*a))) := by
    rw [de]
    exact extend (prod (by positivity) (by positivity) div (size k))
      (by norm_num) (by norm_num)
  have w := sqroot q
  obtain ⟨l,we⟩ := factor ok (normal w (by norm_num) (by norm_num))
  have r : Span (1/2^142) (2^92) (f (Real.sqrt (f (d / f (s/2^266*a)))) * b) := by
    rw [we]
    have z := prod (by positivity) (by positivity) w (size l)
    exact extend (prod (by positivity) (by positivity) z b0) (by norm_num) (by norm_num)
  obtain ⟨o,oe⟩ := factor ok (normal r (by norm_num) (by norm_num))
  have h : Span (1/2^148) (2^98) (f (f (Real.sqrt (f (d / f (s/2^266*a)))) * b)) := by
    rw [oe]
    exact extend (prod (by positivity) (by positivity) r (size o)) (by norm_num) (by norm_num)
  obtain ⟨p,pe⟩ := factor ok (signedProduct bnd h)
  refine ⟨⟨j,k,l,o,p⟩,?_⟩
  dsimp only [side]
  rw [pe,oe,we,de,eq]
  exact normalize s d a b i ⟨j,k,l,o,p⟩

def guard (f : ℝ → ℝ) (s d : ℝ) (x g y : Word) : Prop :=
  let m := value x * value g
  let r := side f s d m (1+margin) (1-margin)
  let t := side f s d m (1-margin) (1+margin)
  value y - ulp y ≤ min r t ∧ max r t ≤ value y + ulp y

variable {xs : List Word} {u : FloatBits}

theorem verified (ok : Accurate f) (a : allowed u) (h : within xs) :
    ∃ r, build u xs = some (r,MagnitudeWords.zeros 10) ∧ r.length = 10 ∧
    ∀ x ∈ xs, ∀ g y : Word, exponent g ≠ 255 → exponent y ≠ 255 →
      ((guard f (estimate u xs) xs.length x g y ∨
        verdict r xs.length x g y = true) ↔ accepts (RmsGrid.denom u xs) xs.length x g y) := by
  obtain ⟨r,s,l,t⟩ := RmsFast.verified a h
  refine ⟨r,s,l,?_⟩
  intro x m g y eg ey
  have length : Span 1 16384 (xs.length : ℝ) := by
    exact ⟨by exact_mod_cast h.1,by exact_mod_cast h.2.1⟩
  have e : Span (2^116) (2^538) (estimate u xs) := by
    obtain ⟨b,c⟩ := partialSum a h.1 h.2.1 le_rfl h.2.2
    unfold estimate tree
    exact ⟨by exact_mod_cast b, by exact_mod_cast c.le⟩
  have p := (RoundedTree.product x g (h.2.2 x m) eg).2
  have up : Span (1/2) 2 (1+margin) := by norm_num [Span,margin]
  have down : Span (1/2) 2 (1-margin) := by norm_num [Span,margin]
  obtain ⟨c,i⟩ := operations ok e length up down p
  obtain ⟨v,j⟩ := operations ok e length down up p
  dsimp only [guard]
  rw [i,j]
  exact t x m g y eg ey c v

end
end RmsOperations
