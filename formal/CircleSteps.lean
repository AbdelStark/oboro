import IndexedSteps
import CircleDistance

/-! A recursive coordinate on a partial Circle table. A missing column
has a nonzero marker in both halves. Its marker stays nonzero at every
slope, whereas the code has zero markers. These are proof variables. -/

namespace CircleSteps

open Finset IndexedSteps
variable {K I J : Type} [Field K] [Fintype I] {d e : ℕ}

abbrev Rows (K J : Type) (d : ℕ) := J → CircleDistance.Row K d × CircleDistance.Row K d
abbrev Pair (T : Type) := T × T

noncomputable def cols (x : I → K) := (univ : Finset I).toList.map x

structure Domain (x : I → K) (d e : ℕ) : Prop where
  inj : Function.Injective x
  regular : ∀ t ∈ cols x, CircleDistance.den t ≠ 0
  paired : CircleDistance.Paired d (CircleDistance.YPair (cols x))
  radius : 3 * e < Fintype.card I - 2^(d+1)

def book (x : I → K) (a : Rows K J d) (i : I) (j : J) :=
  CircleDistance.eval d (a j) (x i)

def both (x : I → K) (a : Pair (Rows K J d)) (i : I) :=
  (book x a.1 i, book x a.2 i)

def combine (r s : K) (a b : Rows K J d) : Rows K J d :=
  fun j => (CircleDistance.linear r s d (a j).1 (b j).1,
    CircleDistance.linear r s d (a j).2 (b j).2)

def symbol (r : K) (ab : Pair (J → K)) := CircleDistance.fold r ab.1 ab.2
def code (r : K) (a : Pair (Rows K J d)) := combine (1-r) r a.1 a.2

omit [Fintype I] in
private theorem lin (x : I → K) (a b : Rows K J d) (r s : K) (i : I) (j : J) :
    book x (combine r s a b) i j = r * book x a i j + s * book x b i j := by
  simp only [book, combine, CircleDistance.eval, CircleDistance.rest_linear]
  ring

omit [Fintype I] in
theorem compatible (x : I → K) (r : K) (a : Pair (Rows K J d)) (i : I) :
    symbol r (both x a i) = book x (code r a) i := by
  funext j
  exact (lin _ _ _ _ _ _ _).symm

private theorem complements (p : I → Prop) [DecidablePred p] :
    ((univ : Finset I).toList.filter (fun i => decide (¬p i))).length +
      (univ.filter p).card = Fintype.card I := by
  classical
  have nd := (nodup_toList (univ : Finset I)).sublist
    (List.filter_sublist (p := fun i => decide (¬p i)))
  rw [← List.toFinset_card_of_nodup nd, List.toFinset_filter, toList_toFinset]
  simp only [decide_eq_true_eq]
  rw [Nat.add_comm, card_filter_add_card_filter_not, card_univ]

/-- Joint agreement on all rows, with room for three radius budgets. -/
theorem apart {x : I → K} (dom : Domain x d e)
    (a b : Rows K J d) (g : Finset I) (size : Fintype.card I ≤ g.card + 3*e)
    (equal : ∀ i ∈ g, book x a i = book x b i) : a = b := by
  classical
  funext j
  by_contra ne
  have nd : (cols x).Nodup := List.Nodup.map dom.inj (nodup_toList _)
  have le := CircleDistance.distance d _ nd dom.regular dom.paired ne
  unfold cols at le
  rw [List.filter_map, List.length_map, List.length_map, length_toList, card_univ] at le
  let p := fun i => book x a i j = book x b i j
  have sub : g ⊆ univ.filter p :=
    fun i hi => mem_filter.mpr ⟨mem_univ _, congrFun (equal i hi) j⟩
  have bound := card_le_card sub
  have count := complements p
  have := dom.radius
  change Fintype.card I - 2^(d+1) ≤
    ((univ : Finset I).toList.filter (fun i => decide (¬p i))).length at le
  omega

theorem separated {x : I → K} (dom : Domain x d e) :
    Separated (book x : Rows K J d → I → J → K) e :=
  fun a b g size => apart dom a b g (by omega)

private def tag : Option (J → K) → Option J → K
  | none, _ => 1
  | some _, none => 0
  | some v, some j => v j

private def full (x : I → K) (a : Rows K J d) (i : I) := tag (some (book x a i))

private def Word (x : I → K) (d : ℕ) (u : I → Option J → K) :=
  ∃ a : Rows K J d, u = full x a

private theorem eq_tag {u : Option (J → K)} {v : J → K}
    (h : tag u = tag (some v)) : u = some v := by
  cases u with
  | none => exact False.elim (one_ne_zero (congrFun h none))
  | some a => exact congrArg some (funext fun j => congrFun h (some j))

omit [Fintype I] in
private theorem tagged_linear (x : I → K) (a b : Rows K J d) (r s : K) (i : I) (j : Option J) :
    full x (combine r s a b) i j = r * full x a i j + s * full x b i j := by
  cases j with
  | none => simp [full, tag]
  | some j => exact lin _ _ _ _ _ _ _

omit [Fintype I] in
private theorem closed {x : I → K} (r : K) (u v : I → Option J → K)
    (hu : Word x d u) (hv : Word x d v) :
    Word x d (Policy3.mix CircleDistance.fold r u v) := by
  obtain ⟨a, rfl⟩ := hu
  obtain ⟨b, rfl⟩ := hv
  exact ⟨combine (1-r) r a b, funext fun i =>
    funext fun j => (tagged_linear x a b (1-r) r i j).symm⟩

omit [Fintype I] in
private theorem interpolate {x : I → K} {r s : K} {u v : I → Option J → K}
    (ne : r ≠ s) (hu : Word x d u) (hv : Word x d v) :
    ∃ a b, Word x d a ∧ Word x d b ∧ Policy3.mix CircleDistance.fold r a b = u ∧
      Policy3.mix CircleDistance.fold s a b = v := by
  obtain ⟨a, rfl⟩ := hu
  obtain ⟨b, rfl⟩ := hv
  have hn : s-r ≠ 0 := sub_ne_zero.mpr ne.symm
  let c := combine (s/(s-r)) (-r/(s-r)) a b
  let f := combine ((s-1)/(s-r)) ((1-r)/(s-r)) a b
  refine ⟨full x c, full x f, ⟨c,rfl⟩, ⟨f,rfl⟩, ?_, ?_⟩ <;>
    funext i j <;> simp only [Policy3.mix, CircleDistance.fold, c, f, tagged_linear] <;>
    field_simp <;> ring

private theorem joint {x : I → K} (dom : Domain x d e)
    [DecidableEq (Option J → K)] (u v : I → Option J → K) (hu : Word x d u) (hv : Word x d v)
    (h : Policy3.distance (univ : Finset I).toList u v ≤ 3 * e) : u = v := by
  classical
  obtain ⟨a, rfl⟩ := hu
  obtain ⟨b, rfl⟩ := hv
  have same : a = b := by
    let p := fun i => full x a i = full x b i
    apply apart dom a b (univ.filter p)
    · have := complements p
      change ((univ : Finset I).toList.filter (fun i => decide (¬p i))).length ≤ 3 * e at h
      omega
    · intro i hi
      have eq : full x a i = full x b i := (mem_filter.mp hi).2
      exact Option.some.inj (eq_tag eq)
  rw [same]

private def side (w : Table I (Pair (J → K))) (part : Pair (J → K) → J → K) (i : I) :=
  tag ((w i).map part)

/-- Missing columns count once each in the *joint* error set. The marker
is constant one on both halves of a missing column, for all slopes. -/
theorem far_count {x : I → K} (dom : Domain x d e)
    (w : Table I (Pair (J → K)))
    (far : ∀ a : Pair (Rows K J d), ¬ Near (both x) e w a)
    (good : List K) (nd : good.Nodup)
    (near : ∀ r ∈ good, ∃ b : Rows K J d,
      Near (book x) e (fun i => (w i).map (symbol r)) b) :
    good.length ≤ e + 1 := by
  classical
  let l := side w Prod.fst
  let h := side w Prod.snd
  refine Policy3.affine_fold (univ : Finset I).toList e (Word (J := J) x d)
    CircleDistance.fold CircleDistance.separate closed interpolate (joint dom) l h
    ?_ good nd ?_
  · rintro _ _ ⟨a, rfl⟩ ⟨b, rfl⟩
    let p := fun i => ¬(l i ≠ full x a i ∨ h i ≠ full x b i)
    have count := complements p
    have eq : ∀ i ∈ univ.filter p, w i = some (both x (a,b) i) := by
      intro i hi
      have ha := eq_tag (not_not.mp (not_or.mp ((mem_filter.mp hi).2)).1)
      have hb := eq_tag (not_not.mp (not_or.mp ((mem_filter.mp hi).2)).2)
      change Option.map Prod.fst (w i) = some (book x a i) at ha
      change Option.map Prod.snd (w i) = some (book x b i) at hb
      cases hw : w i with
      | none => simp [hw] at ha
      | some ab =>
        rw [hw] at ha hb
        exact congrArg some (Prod.ext (Option.some.inj ha) (Option.some.inj hb))
    have small : (univ.filter p).card + e < Fintype.card I := by
      by_contra! big
      exact far (a,b) ⟨_, big, eq⟩
    have length : ((univ : Finset I).toList.filter (fun i => decide (¬p i))).length =
        (Policy3.errors (univ : Finset I).toList l h (full x a) (full x b)).length := by
      simp only [p, not_not, Policy3.errors]
    omega
  · intro r hr
    obtain ⟨b, g, size, eq⟩ := near r hr
    let u := Policy3.mix CircleDistance.fold r l h
    let p := fun i => u i = full x b i
    have sub : g ⊆ univ.filter p := by
      intro i hi
      have at_i := eq i hi
      refine mem_filter.mpr ⟨mem_univ _, ?_⟩
      cases hw : w i with
      | none => simp [hw] at at_i
      | some ab =>
        simp only [hw, Option.map_some] at at_i
        have truth := Option.some.inj at_i
        change Policy3.mix CircleDistance.fold r (side w Prod.fst) (side w Prod.snd) i = _
        funext j
        cases j with
        | none => simp [Policy3.mix, CircleDistance.fold, side, hw, tag, full]
        | some j =>
          simpa only [Policy3.mix, side, hw, Option.map_some, CircleDistance.fold,
            full, tag, symbol] using congrFun truth j
    refine ⟨full x b, ⟨b, rfl⟩, ?_⟩
    change ((univ : Finset I).toList.filter (fun i => decide (¬p i))).length ≤ e
    have := complements p
    have := card_le_card sub
    omega

/-- The first coordinate is the low bit. Keep every high coefficient. -/
def entry : (n : ℕ) → CircleDistance.Row K n → ℕ → K
  | 0, c, _ => c
  | n+1, (a,b), i => entry n (if i % 2 = 0 then a else b) (i / 2)

private theorem entry_linear (r s : K) (n : ℕ) (u v : CircleDistance.Row K n) (i : ℕ) :
    entry n (CircleDistance.linear r s n u v) i =
      r * entry n u i + s * entry n v i := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    obtain ⟨a,b⟩ := u
    obtain ⟨c,d⟩ := v
    simp only [entry, CircleDistance.linear]
    split <;> apply ih

abbrev Cells (J : Type) (d : ℕ) := J × Fin (2^(d+1))

def unpack (a : Rows K J d) (i : Cells J d) : K := entry (d+1) (a i.1) i.2.val

omit [Field K] in
private theorem same_row {n : ℕ} (a b : CircleDistance.Row K n)
    (same : ∀ i < 2 ^ n, entry n a i = entry n b i) : a = b := by
  induction n with
  | zero => exact same 0 (by decide)
  | succ n ih =>
    obtain ⟨a₀,a₁⟩ := a
    obtain ⟨b₀,b₁⟩ := b
    apply Prod.ext
    · apply ih
      intro i hi
      have h := same (2*i) (by rw [pow_succ]; omega)
      simpa only [entry, show 2*i % 2 = 0 by omega, ite_true, show 2*i / 2 = i by omega] using h
    · apply ih
      intro i hi
      have h := same (2*i+1) (by rw [pow_succ]; omega)
      simpa only [entry, show ¬ (2*i+1) % 2 = 0 by omega, ite_false, show (2*i+1) / 2 = i by omega] using h

omit [Field K] in
theorem unpack_injective :
    Function.Injective (unpack : Rows K J d → Cells J d → K) := by
  intro a b h
  funext j
  apply same_row (n := d+1)
  exact fun i hi => congrFun h (j, ⟨i, hi⟩)

theorem unpack_fold (a b : Rows K J d) (r : K) (i : Cells J d) :
    unpack (combine (1-r) r a b) i = IndexedSteps.fold (unpack a i) (unpack b i) r :=
  entry_linear (1-r) r (d+1) (a i.1) (b i.1) i.2.val

variable [Fintype J]

def value (u v : Cells J d → K) (r : K) (a : Rows K J d) :=
  ∑ i, unpack a i * IndexedSteps.fold (u i) (v i) r

theorem layout (u v : Cells J d → K) (r : K) (a : Pair (Rows K J d)) :
    value u v r (code r a) = product (unpack a.1) (unpack a.2) u v r := by
  simp only [value, code, unpack_fold, product]

/-- At one binding, the actual dyadic basis supplies the separation,
fold linearity, far count and coefficient layout needed by row_cover. -/
theorem descent [Fintype K] (two : (2 : K) ≠ 0) {x : I → K} (dom : Domain x d e)
    (w : Table I (Pair (J → K))) (p q t : K) (u v : Cells J d → K)
    (wrong : ∀ a : Pair (Rows K J d), Near (both x) e w a →
      p + q ≠ (∑ i, unpack a.1 i * u i) + (∑ i, unpack a.2 i * v i)) :
    ∃ roots : Finset K, roots.card ≤ max 2 (e+1) ∧
      ∀ r tab b, Extends tab (fun i => (w i).map (symbol r)) →
        Near (book x) e tab b → (poly p q t).eval r = value u v r b → r ∈ roots := by
  refine row_cover two (both x) (book x) e w symbol code (value u v) (separated dom)
    (compatible x) (far_count dom w) p q t
    (fun a => unpack a.1) (fun a => unpack a.2) u v (layout u v) ?_
  intro a ha
  simpa only [product, IndexedSteps.fold, sub_zero, one_mul, zero_mul, add_zero, sub_self, zero_add]
    using wrong a ha

end CircleSteps
