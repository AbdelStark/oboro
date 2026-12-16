import Policy3

/-! Distance for the dyadic Circle coefficient basis on a paired domain.
The scalars can belong to the extension field. The hypotheses on the
domain are explicit, independently of any FFT implementation. -/

namespace CircleDistance

open Lean.Grind
variable {K : Type} [Field K]

-- Track degree bounds syntactically, so a root can be removed by induction.
private inductive Degree : Nat → (K → K) → Prop
  | const (b : K) : Degree 0 (fun _ => b)
  | var : Degree 1 (fun t => t)
  | add {n f g} : Degree n f → Degree n g → Degree n (fun t => f t + g t)
  | mul {n m f g} : Degree n f → Degree m g → Degree (n+m) (fun t => f t * g t)
  | raise {n m f} : Degree n f → n ≤ m → Degree m f

private theorem factor {n : Nat} {f : K → K} (h : Degree n f) (r : K) :
    ∃ g, Degree (n-1) g ∧ (n = 0 → ∀ t, g t = 0) ∧
      ∀ t, f t - f r = (t-r) * g t := by
  induction h with
  | const b => exact ⟨_, .const 0, by simp, by intro t; grind⟩
  | var => exact ⟨_, .const 1, by simp, by intro t; grind⟩
  | raise p le ih =>
    obtain ⟨g, d, z, eq⟩ := ih
    exact ⟨g, d.raise (by omega), fun h => z (by omega), eq⟩
  | add a b i j =>
    obtain ⟨u, du, zu, hu⟩ := i
    obtain ⟨v, dv, zv, hv⟩ := j
    refine ⟨_, du.add dv, ?_, ?_⟩
    · intro h t
      rw [zu h t, zv h t]
      grind
    · intro t
      have := hu t
      have := hv t
      grind
  | @mul n m f g a b i j =>
    obtain ⟨u, du, zu, hu⟩ := i
    obtain ⟨v, dv, zv, hv⟩ := j
    have left : Degree (n+m-1) (fun t => u t * g t) := by
      by_cases h : n = 0
      · simp only [zu h, Semiring.zero_mul]
        exact (Degree.const 0).raise (Nat.zero_le _)
      · exact (du.mul b).raise (by omega)
    have right := ((Degree.const (f r)).mul dv).raise (m := n+m-1) (by omega)
    refine ⟨_, left.add right, ?_, ?_⟩
    · intro h t
      rw [zu (by omega) t, zv (by omega) t]
      grind
    · intro t
      have := hu t
      have := hv t
      grind

private theorem roots {n : Nat} {f : K → K} (p : Degree n f)
    {z : K} (nz : f z ≠ 0) {xs : List K} (uniq : xs.Nodup)
    (all : ∀ t ∈ xs, f t = 0) : xs.length ≤ n := by
  induction xs generalizing n f with
  | nil => simp
  | cons r xs ih =>
    obtain ⟨g, d, zero, eq⟩ := factor p r
    have root := all r (by simp)
    have live : g z ≠ 0 := by
      have := eq z
      intro h
      grind
    have pos : n ≠ 0 := fun h => live (zero h z)
    obtain ⟨out, rest⟩ := List.nodup_cons.mp uniq
    have tail : xs.length ≤ n-1 := by
      apply ih d live rest
      intro t ht
      have h := eq t
      rw [root, all t (by simp [ht])] at h
      have ne : t ≠ r := fun e => out (e ▸ ht)
      rcases Field.of_mul_eq_zero (a := t-r) (b := g t) (by grind) with e|e <;> grind
    rw [List.length_cons]
    omega


def den (t : K) := 1 + t*t
def X (t : K) := (1 + (-1)*(t*t)) / den t
def Y (t : K) := (t+t) / den t
def dbl (x : K) := x*x + x*x + (-1)

-- A unit of weight pays one power of the denominator and degree two.
private def Clears (n : Nat) (f : K → K) :=
  ∃ p, Degree (2*n) p ∧ ∀ t, den t ≠ 0 → den t ^ n * f t = p t

private theorem quadratic (p : K → K) (hp : Degree 2 p) :
    Clears 1 (fun t => p t / den t) :=
  ⟨p, hp, fun t h => by
    rw [Semiring.pow_one, CommSemiring.mul_comm, Field.div_mul_cancel h]⟩

private theorem clearX : Clears 1 (X (K := K)) :=
  quadratic _ (((Degree.const 1).raise (by decide : 0 ≤ 2)).add
    ((Degree.const (-1)).mul (Degree.var.mul Degree.var)))

private theorem clearY : Clears 1 (Y (K := K)) :=
  quadratic _ ((Degree.var.add Degree.var).raise (by decide))

private theorem Clears.const (n : Nat) (a : K) : Clears n (fun _ => a) := by
  have d : Degree 2 (den (K := K)) :=
    ((Degree.const 1).raise (by decide : 0 ≤ 2)).add (Degree.var.mul Degree.var)
  induction n with
  | zero => exact ⟨_, .const a, fun t _ => by rw [Semiring.pow_zero, Semiring.one_mul]⟩
  | succ n ih =>
    obtain ⟨p, hp, ep⟩ := ih
    refine ⟨_, (hp.mul d).raise (by omega), fun t h => ?_⟩
    rw [Semiring.pow_succ, ← ep t h]
    grind

variable {n m : Nat} {f g : K → K}

private theorem Clears.add (p : Clears n f) (q : Clears n g) :
    Clears n (fun t => f t + g t) := by
  obtain ⟨a, da, ha⟩ := p
  obtain ⟨b, db, hb⟩ := q
  exact ⟨_, da.add db, fun t h => by rw [← ha t h, ← hb t h]; grind⟩

private theorem Clears.mul (p : Clears n f) (q : Clears m g) :
    Clears (n+m) (fun t => f t * g t) := by
  obtain ⟨a, da, ha⟩ := p
  obtain ⟨b, db, hb⟩ := q
  refine ⟨_, (da.mul db).raise (by omega), fun t h => ?_⟩
  rw [Semiring.pow_add, ← ha t h, ← hb t h]
  grind

/-- Leaves are coefficients. Each pair splits on the lowest remaining bit. -/
def Row (K : Type) : Nat → Type
  | 0 => K
  | d+1 => Row K d × Row K d

def rest : (d : Nat) → Row K d → K → K
  | 0, c, _ => c
  | d+1, (a,b), x => rest d a (dbl x) + x * rest d b (dbl x)

def eval (d : Nat) (c : Row K d × Row K d) (t : K) :=
  rest d c.1 (X t) + Y t * rest d c.2 (X t)

private theorem clearRest (d : Nat) (c : Row K d) (base : Clears n f) :
    Clears (n * (2^d - 1)) (fun t => rest d c (f t)) := by
  induction d generalizing n f with
  | zero =>
    exact Clears.const _ (show K from c)
  | succ d ih =>
    obtain ⟨a,b⟩ := c
    have tw : Clears (n+n) (fun t => dbl (f t)) :=
      ((base.mul base).add (base.mul base)).add (.const _ (-1))
    have ea := ih a tw
    have eb := ih b tw
    have one := Clears.const n (1 : K)
    have h := (one.mul ea).add (base.mul eb)
    have ar : n * (2^(d+1)-1) = n + (n+n)*(2^d-1) := by
      have pos : 0 < 2^d := Nat.pow_pos (by decide)
      rw [Nat.pow_succ, Nat.add_mul, show 2^d*2-1 = 1 + ((2^d-1)+(2^d-1)) by omega,
          Nat.mul_add, Nat.mul_one, Nat.mul_add]
    rw [ar]
    simpa only [rest, Semiring.one_mul] using h

private theorem clearEval (d : Nat) (c : Row K d × Row K d) :
    Clears (2^d) (eval d c) := by
  have h := ((Clears.const 1 (1 : K)).mul (clearRest d c.1 clearX)).add
    (clearY.mul (clearRest d c.2 clearX))
  have pos : 0 < 2^d := Nat.pow_pos (by decide)
  rw [Nat.one_mul, show 1 + (2^d-1) = 2^d by omega] at h
  unfold eval
  simpa only [Semiring.one_mul] using h

-- At each x-bit there must be two distinct opposite twiddles giving
-- the same next twiddle. The predicate only needs a subset of the domain.
def Paired : Nat → (K → Prop) → Prop
  | 0, q => ∃ x, q x
  | d+1, q => Paired d (fun u => ∃ x, x ≠ -x ∧ q x ∧ q (-x) ∧ dbl x = u)

def YPair (xs : List K) (x : K) :=
  ∃ t ∈ xs, ∃ u ∈ xs, X t = x ∧ X u = x ∧ Y t ≠ Y u

private theorem splitPair {r s a b c e : K} (ne : r ≠ s)
    (h : a+r*b = c+r*e) (j : a+s*b = c+s*e) : a = c ∧ b = e := by
  have t : (r-s)*(b-e) = 0 := by grind
  rcases Field.of_mul_eq_zero t with z|z <;> grind

private theorem injectRest (d : Nat) (q : K → Prop) (pairs : Paired d q)
    (a b : Row K d) (eq : ∀ x, q x → rest d a x = rest d b x) : a = b := by
  induction d generalizing q with
  | zero =>
    obtain ⟨x, h⟩ := pairs
    exact eq x h
  | succ d ih =>
    obtain ⟨a,c⟩ := a
    obtain ⟨b,e⟩ := b
    rw [Paired] at pairs
    have both : ∀ u, (∃ x, x ≠ -x ∧ q x ∧ q (-x) ∧ dbl x = u) →
        rest d a u = rest d b u ∧ rest d c u = rest d e u := by
      rintro u ⟨x, ne, p, m, rfl⟩
      have h := eq x p
      have j := eq (-x) m
      have neg : dbl (-x) = dbl x := by unfold dbl; grind
      simp only [rest, neg] at h j
      exact splitPair ne h j
    exact Prod.ext (ih _ pairs a b (fun x hx => (both x hx).1))
      (ih _ pairs c e (fun x hx => (both x hx).2))

theorem injective (d : Nat) (xs : List K) (pairs : Paired d (YPair xs))
    {a b : Row K d × Row K d} (eq : ∀ t ∈ xs, eval d a t = eval d b t) : a = b := by
  have both : ∀ x, YPair xs x →
      rest d a.1 x = rest d b.1 x ∧ rest d a.2 x = rest d b.2 x := by
    rintro x ⟨t, ht, u, hu, p, m, ne⟩
    have h := eq t ht
    have j := eq u hu
    simp only [eval, p, m] at h j
    exact splitPair ne h j
  exact Prod.ext (injectRest d _ pairs _ _ (fun x hx => (both x hx).1))
    (injectRest d _ pairs _ _ (fun x hx => (both x hx).2))

omit [Field K] in
private theorem partition (xs : List K) (p : K → Prop) [DecidablePred p] :
    xs.length = (xs.filter fun t => decide (p t)).length +
      (xs.filter fun t => decide (¬p t)).length := by
  induction xs with
  | nil => simp
  | cons t xs ih =>
    by_cases h : p t <;> simp [h, ih] <;> omega

/-- Two distinct width 2^(d+1) rows disagree at N - 2^(d+1) or more columns. -/
theorem distance [DecidableEq K] (d : Nat) (xs : List K) (uniq : xs.Nodup)
    (regular : ∀ t ∈ xs, den t ≠ 0) (pairs : Paired d (YPair xs))
    {a b : Row K d × Row K d} (ne : a ≠ b) :
    xs.length - 2^(d+1) ≤ (xs.filter fun t => decide (eval d a t ≠ eval d b t)).length := by
  obtain ⟨p, dp, hp⟩ := clearEval d a
  obtain ⟨q, dq, hq⟩ := clearEval d b
  let f := fun t => p t + (-1) * q t
  have df : Degree (2 * 2^d) f :=
    dp.add (((Degree.const (-1)).mul dq).raise (by omega))
  have witness : ∃ t ∈ xs, eval d a t ≠ eval d b t := by
    apply Classical.byContradiction
    intro h
    apply ne
    exact injective d xs pairs (fun t ht => Classical.byContradiction fun he => h ⟨t, ht, he⟩)
  obtain ⟨z, hz, diff⟩ := witness
  have nz : f z ≠ 0 := by
    intro h
    unfold f at h
    rw [← hp z (regular z hz), ← hq z (regular z hz)] at h
    have prod : den z ^ (2^d) * (eval d a z - eval d b z) = 0 := by grind
    rcases Field.of_mul_eq_zero prod with c|c
    · exact regular z hz (Field.of_pow_eq_zero _ _ c)
    · grind
  have small : (xs.filter fun t => decide (eval d a t = eval d b t)).length ≤ 2 * 2^d := by
    apply roots df nz (uniq.sublist List.filter_sublist)
    intro t ht
    obtain ⟨mem, eq⟩ := List.mem_filter.mp ht
    have same := _root_.of_decide_eq_true eq
    unfold f
    rw [← hp t (regular t mem), ← hq t (regular t mem), same]
    grind
  have size := partition xs (fun t => eval d a t = eval d b t)
  rw [Nat.pow_succ]
  unfold Ne
  omega

-- Linearity is over the challenge field, including for stacks of rows.
private def linear (a b : K) : (d : Nat) → Row K d → Row K d → Row K d
  | 0, u, v => a * (show K from u) + b * (show K from v)
  | d+1, (u,v), (w,z) => (linear a b d u w, linear a b d v z)

private theorem rest_linear (a b : K) (d : Nat) (u v : Row K d) (x : K) :
    rest d (linear a b d u v) x = a * rest d u x + b * rest d v x := by
  induction d generalizing x with
  | zero => rfl
  | succ d ih =>
    obtain ⟨a₀,a₁⟩ := u
    obtain ⟨b₀,b₁⟩ := v
    simp only [linear, rest, ih]
    grind

variable {J : Type}

def Code (d : Nat) (w : K → J → K) :=
  ∀ j, ∃ c, ∀ t, w t j = eval d c t

def fold (r : K) (x y : J → K) : J → K :=
  fun j => (1-r) * x j + r * y j

private theorem combination {d : Nat} {x y : K → J → K}
    (a b : K) (hx : Code d x) (hy : Code d y) :
    Code d (fun t j => a * x t j + b * y t j) := by
  intro j
  obtain ⟨⟨u,v⟩, h⟩ := hx j
  obtain ⟨⟨w,z⟩, k⟩ := hy j
  refine ⟨(linear a b d u w, linear a b d v z), fun t => ?_⟩
  simp only [h t, k t, eval, rest_linear]
  grind

private theorem separate {r s : K} {x y a b : J → K} (ne : r ≠ s)
    (hr : fold r x y = fold r a b) (hs : fold s x y = fold s a b) :
    x = a ∧ y = b := by
  have point (j : J) : x j = a j ∧ y j = b j := by
    have h := congrFun hr j
    have k := congrFun hs j
    unfold fold at h k
    have p : x j + r * (y j - x j) = a j + r * (b j - a j) := by grind
    have q : x j + s * (y j - x j) = a j + s * (b j - a j) := by grind
    obtain ⟨px, dy⟩ := splitPair ne p q
    grind
  exact ⟨funext (fun j => (point j).1), funext (fun j => (point j).2)⟩

private theorem interpolate {r s : K} {x y : K → J → K} {d : Nat}
    (ne : r ≠ s) (hx : Code d x) (hy : Code d y) :
    ∃ a b, Code d a ∧ Code d b ∧ Policy3.mix fold r a b = x ∧ Policy3.mix fold s a b = y := by
  let v := (s-r)⁻¹
  have inv : (s-r)*v = 1 := Field.mul_inv_cancel (by grind)
  refine ⟨_, _, combination (s*v) ((-r)*v) hx hy, combination ((s-1)*v) ((1-r)*v) hx hy,
    ?_, ?_⟩ <;> funext t j <;> unfold Policy3.mix fold <;> grind

/-- An unavailable column counts as a disagreement with every word.
The complete domain retains its twiddle pairs even if the known part does not. -/
theorem partial_column_fold [DecidableEq K] [DecidableEq (J → K)]
    (d e : Nat) (known missing : List K) (uniq : (known ++ missing).Nodup)
    (regular : ∀ t ∈ known ++ missing, den t ≠ 0)
    (pairs : Paired d (YPair (known ++ missing)))
    (radius : 3 * e < (known ++ missing).length - 2^(d+1))
    (x y : K → J → K)
    (far : ∀ a b, Code d a → Code d b →
      e < (Policy3.errors known x y a b).length + missing.length)
    (good : List K) (distinct : good.Nodup)
    (near : ∀ r ∈ good, ∃ z, Code d z ∧
      Policy3.distance known (Policy3.mix fold r x y) z + missing.length ≤ e) :
    good.length ≤ e - missing.length + 1 := by
  have avail : good = [] ∨ missing.length ≤ e := by
    cases good with
    | nil => exact .inl rfl
    | cons r rs =>
      obtain ⟨_, _, h⟩ := near r (by simp)
      exact .inr (by omega)
  rcases avail with rfl|h
  · simp
  refine Policy3.affine_fold known (e - missing.length) (Code d) fold separate
    (fun r _ _ hx hy => combination (1-r) r hx hy)
    interpolate ?_ x y ?hfar good distinct ?hnear
  case hfar =>
    intro a b ca cb
    have := far a b ca cb
    omega
  case hnear =>
    intro r hr
    obtain ⟨z, cz, hz⟩ := near r hr
    exact ⟨z, cz, by omega⟩
  intro a b ca cb close
  let cols := known ++ missing
  change 3 * e < cols.length - 2^(d+1) at radius
  have closeAll : Policy3.distance cols a b ≤ 3 * e := by
    unfold cols Policy3.distance
    rw [List.filter_append, List.length_append]
    have := List.length_filter_le (fun t => decide (a t ≠ b t)) missing
    unfold Policy3.distance at close
    omega
  funext t j
  obtain ⟨u, hu⟩ := ca j
  obtain ⟨v, hv⟩ := cb j
  rw [hu t, hv t]
  by_cases eq : u = v
  · rw [eq]
  have sep := distance d cols uniq regular pairs eq
  have le : (cols.filter fun s => decide (eval d u s ≠ eval d v s)).length ≤
      Policy3.distance cols a b := by
    unfold Policy3.distance
    apply List.Nodup.length_le_of_subset (uniq.sublist List.filter_sublist)
    intro s hs
    obtain ⟨mem, h⟩ := List.mem_filter.mp hs
    refine List.mem_filter.mpr ⟨mem, decide_eq_true (fun same => ?_)⟩
    exact (_root_.of_decide_eq_true h) (by rw [← hu s, ← hv s, same])
  omega

/-- A column error counts once regardless of the number of components. -/
theorem column_fold [DecidableEq K] [DecidableEq (J → K)]
    (d e : Nat) (cols : List K) (uniq : cols.Nodup)
    (regular : ∀ t ∈ cols, den t ≠ 0) (pairs : Paired d (YPair cols))
    (radius : 3 * e < cols.length - 2^(d+1))
    (x y : K → J → K)
    (far : ∀ a b, Code d a → Code d b → e < (Policy3.errors cols x y a b).length)
    (good : List K) (distinct : good.Nodup)
    (near : ∀ r ∈ good, ∃ z, Code d z ∧
      Policy3.distance cols (Policy3.mix fold r x y) z ≤ e) :
    good.length ≤ e + 1 := by
  exact partial_column_fold d e cols [] (by simpa) (by simpa)
    (by simpa) (by simpa) x y far good distinct near

end CircleDistance
