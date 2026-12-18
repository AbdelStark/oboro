import IndexedClaims
import Mathlib.Tactic.FieldSimp

open Finset Polynomial

/-! Local positive tests on partial authenticated tables. A smaller support can
leave more columns unknown, but cannot disagree about any known symbol. -/

namespace IndexedSteps

variable {I J A B S T Y K : Type} [Fintype I] [Fintype J] [Field K]

abbrev Table (I S : Type) := I → Option S

def Extends (d e : Table I S) := ∀ i v, d i = some v → e i = some v

/-- Count a column only when every required row has its authenticated value. -/
def Near (book : A → I → S) (e : ℕ) (d : Table I S) (a : A) :=
  ∃ g : Finset I, Fintype.card I ≤ g.card + e ∧ ∀ i ∈ g, d i = some (book a i)

def Separated (book : A → I → S) (e : ℕ) :=
  ∀ a b (g : Finset I), Fintype.card I ≤ g.card + 2 * e →
    (∀ i ∈ g, book a i = book b i) → a = b

theorem persist {book : A → I → S} {e : ℕ} {a : A} {d f : Table I S}
    (ext : Extends d f) (near : Near book e d a) : Near book e f a := by
  obtain ⟨g, size, good⟩ := near
  exact ⟨g, size, fun i h => ext i _ (good i h)⟩

theorem unique {book : A → I → S} {e : ℕ} {a b : A} {d : Table I S}
    (sep : Separated book e) (ha : Near book e d a) (hb : Near book e d b) : a = b := by
  classical
  obtain ⟨g, size, good⟩ := ha
  obtain ⟨h, size', good'⟩ := hb
  apply sep a b (g ∩ h)
  · have := card_union_add_card_inter g h
    have := card_le_univ (g ∪ h)
    omega
  · intro i hi
    exact Option.some.inj ((good i (mem_inter.mp hi).1).symm.trans (good' i (mem_inter.mp hi).2))

/-- The good seed set is bounded for every choice of support at once.
Take succ to be equality to a fixed candidate for the last level. -/
theorem seed_cover (book : A → I → S) (e : ℕ) (d : Table I S) (right : A → Prop)
    (wrong : ∀ a, Near book e d a → ¬ right a)
    (succ : A → Prop) (single : ∀ a b, succ a → succ b → a = b)
    (draws : Y → List I) (budget : ℕ)
    (miss : ∀ g : Finset I, g.card + e < Fintype.card I →
      ∃ s : Finset Y, s.card ≤ budget ∧ ∀ y, (∀ i ∈ draws y, i ∈ g) → y ∈ s) :
    ∃ s : Finset Y, s.card ≤ budget ∧ ∀ y a w, Extends w d →
      succ a → right a → (∀ i ∈ draws y, w i = some (book a i)) → y ∈ s := by
  classical
  by_cases found : ∃ a, succ a ∧ right a
  · obtain ⟨a, ha, ok⟩ := found
    let g : Finset I := univ.filter (fun i => d i = some (book a i))
    have small : g.card + e < Fintype.card I := by
      by_contra! h
      exact wrong a ⟨g, h, fun i hi => (mem_filter.mp hi).2⟩ ok
    obtain ⟨s, size, cover⟩ := miss g small
    refine ⟨s, size, ?_⟩
    intro y b w ext hb _ agree
    obtain rfl := single a b ha hb
    exact cover y fun i hi => mem_filter.mpr ⟨mem_univ i, ext i _ (agree i hi)⟩
  · exact ⟨∅, by simp, fun _ a _ _ h ok _ => False.elim (found ⟨a,h,ok⟩)⟩

section Batch

variable [DecidableEq I]

def dot (x y : J → K) := ∑ j, x j * y j

def selector (i : Option I) (j : I) := decide (some j = i)

omit [Fintype I] in
theorem injective : Function.Injective (selector (I := I)) := by
  intro u v h
  have eq (i : I) : some i = u ↔ some i = v := by
    simpa [selector] using congrFun h i
  cases u with
  | some i => exact (eq i).mp rfl
  | none =>
    cases v with
    | none => rfl
    | some i => exact ((eq i).mpr rfl).symm

def residual (rhs : K) (w u : J → K) (symbols : I → K) (g : I → J → K) : Option I → K
  | none => rhs - dot w u
  | some i => symbols i - dot (g i) u

/-- Transpose the sampled generator rows onto the running weights. -/
theorem batch (rhs : K) (w u : J → K) (symbols : I → K) (g : I → J → K) (β : I → K) :
    IndexedClaims.mix (fun _ => false) selector (residual rhs w u symbols g) β =
      (rhs + ∑ i, symbols i * β i) -
      dot (fun j => w j + ∑ i, β i * g i j) u := by
  unfold IndexedClaims.mix IndexedClaims.weight
  rw [Fintype.sum_option]
  simp [selector, IndexedClaims.factor, residual, dot, add_mul, sum_add_distrib,
    sub_mul, sum_sub_distrib, sum_mul]
  have commute : (∑ i, ∑ j, g i j * u j * β i) = ∑ j, ∑ i, β i * g i j * u j := by
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [commute]
  ring

/-- A false batched statement that becomes true has a first killing weight.
An unsatisfied constant or any sampled mismatch is enough. -/
theorem batch_loss (rhs : K) (w u : J → K) (symbols : I → K) (g : I → J → K)
    (β : I → K) (order : List I) (all : ∀ i, i ∈ order)
    (wrong : rhs ≠ dot w u ∨ ∃ i, symbols i ≠ dot (g i) u)
    (ok : rhs + ∑ i, symbols i * β i = dot (fun j => w j + ∑ i, β i * g i j) u) :
    let f := IndexedClaims.mix (fun _ => false) selector (residual rhs w u symbols g)
    ∃ l i r, order = l ++ i :: r ∧ IndexedClaims.Live f β l ∧
      ∀ v, IndexedClaims.Kills f β l i v ↔ v = β i := by
  have nz : ∃ t, residual rhs w u symbols g t ≠ 0 := by
    rcases wrong with h|⟨i,h⟩
    · exact ⟨none, sub_ne_zero.mpr h⟩
    · exact ⟨some i, sub_ne_zero.mpr h⟩
  obtain ⟨_, h⟩ := nz
  apply IndexedClaims.first_loss _ injective h order all β
  rw [batch, ok, sub_self]

end Batch

section Product

/-- Newton form used for the messages at 0, 1, 2. -/
noncomputable def poly (a b c : K) : K[X] :=
  C a + X * (C (b-a) + (X-1) * C ((c-b-(b-a))/2))

/-- The indexed power basis and the recursive Newton form agree. -/
theorem power_basis (a b c r : K) :
    let c2 := (c-(b+b)+a)/2
    a + r * ((b-a-c2) + r*c2) = (poly a b c).eval r := by
  simp only [poly, eval_add, eval_mul, eval_sub, eval_C, eval_X, eval_one]
  ring

private theorem degree (a b c : K) : (poly a b c).natDegree ≤ 2 := by
  apply (natDegree_add_le _ _).trans
  refine max_le (by simp) (natDegree_mul_le.trans (Nat.add_le_add natDegree_X_le (show _ ≤ 1 from ?_)))
  apply (natDegree_add_le _ _).trans
  refine max_le (by simp) (natDegree_mul_le.trans ?_)
  rw [natDegree_C, Nat.add_zero]
  exact (natDegree_sub_le _ _).trans (max_le natDegree_X_le (by simp))

def fold (a b r : K) := (1-r)*a+r*b

def product (a b c d : J → K) (r : K) :=
  ∑ j, fold (a j) (b j) r * fold (c j) (d j) r

private theorem interpolate (two : (2 : K) ≠ 0) (a b c d : J → K) (r : K) :
    (poly (product a b c d 0) (product a b c d 1) (product a b c d 2)).eval r =
      product a b c d r := by
  simp only [poly, eval_add, eval_mul, eval_sub, eval_C, eval_X, eval_one, product]
  simp_rw [← sum_sub_distrib, div_eq_mul_inv, sum_mul, mul_sum, ← sum_add_distrib, mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  unfold fold
  field_simp
  ring

/-- Whenever the incoming sum is false, one coordinate can repair it at at
most two field values. This uses the exact interpolation at all three points. -/
theorem product_cover (two : (2 : K) ≠ 0) (a b c d : J → K) (p q t : K)
    (diff : p+q ≠ product a b c d 0 + product a b c d 1) :
    ∃ roots : Finset K, roots.card ≤ 2 ∧
      ∀ z, (poly p q t).eval z = product a b c d z → z ∈ roots := by
  let f := product a b c d
  have wrong : (poly p q t).eval 0 + (poly p q t).eval 1 ≠
      (poly (f 0) (f 1) (f 2)).eval 0 + (poly (f 0) (f 1) (f 2)).eval 1 := by
    simpa [poly, f] using diff
  obtain ⟨s, count, h⟩ := IndexedClaims.coordinate (degree _ _ _) (degree _ _ _) wrong
  exact ⟨s, count, fun z ok => h z (ok.trans (interpolate two a b c d z).symm)⟩

end Product

/-- Take the union over every compatible supporting subtable after the fold.
The far-case hypothesis is the counting conclusion of partial_column_fold. -/
theorem row_cover [Fintype K] (two : (2 : K) ≠ 0) (book : A → I → S)
    (next : B → I → T) (e : ℕ) (d : Table I S)
    (symbol : K → S → T) (code : K → A → B) (value : K → B → K)
    (sep : Separated next e)
    (linear : ∀ r a i, symbol r (book a i) = next (code r a) i)
    (far : (∀ a, ¬ Near book e d a) → ∀ good : List K, good.Nodup →
      (∀ r ∈ good, ∃ b, Near next e (fun i => (d i).map (symbol r)) b) →
      good.length ≤ e+1)
    (p q t : K) (left right : A → J → K) (u v : J → K)
    (layout : ∀ r a, value r (code r a) = product (left a) (right a) u v r)
    (wrong : ∀ a, Near book e d a →
      p+q ≠ product (left a) (right a) u v 0 + product (left a) (right a) u v 1) :
    ∃ roots : Finset K, roots.card ≤ max 2 (e+1) ∧
      ∀ r w b, Extends w (fun i => (d i).map (symbol r)) →
        Near next e w b → (poly p q t).eval r = value r b → r ∈ roots := by
  classical
  by_cases found : ∃ a, Near book e d a
  · obtain ⟨a, ha⟩ := found
    obtain ⟨s, size, cover⟩ := product_cover two _ _ _ _ _ _ t (wrong _ ha)
    refine ⟨s, size.trans (le_max_left _ _), ?_⟩
    intro r w b ext hb he
    have honest : Near next e (fun i => (d i).map (symbol r)) (code r a) := by
      obtain ⟨g, count, h⟩ := ha
      exact ⟨g, count, fun i hi => by simp [h i hi, linear]⟩
    rw [unique sep (persist ext hb) honest, layout] at he
    exact cover r he
  · let s := univ.filter (fun r => ∃ b, Near next e (fun i => (d i).map (symbol r)) b)
    have size := far (not_exists.mp found) s.toList s.nodup_toList
      (fun r hr => (mem_filter.mp (mem_toList.mp hr)).2)
    rw [length_toList] at size
    refine ⟨s, size.trans (le_max_right _ _), ?_⟩
    intro r w b ext hb _
    exact mem_filter.mpr ⟨mem_univ _, b, persist ext hb⟩

/-- Optional near witnesses from different supports do not multiply the number
of exceptional mixing challenges. The already fixed prefix must still be live
for every candidate in the full partial table. -/
theorem mixing_cover [DecidableEq J] {L : Type} [Fintype L]
    (book : A → I → S) (e : ℕ) (d : Table I S) (sep : Separated book e)
    (row : J → Bool) (bits : L → J → Bool) (data : A → L → K)
    (x : J → K) (done : List J) (i : J)
    (live : ∀ a, Near book e d a →
      IndexedClaims.Live (IndexedClaims.mix row bits (data a)) x done) :
    ∃ roots : Finset K, roots.card ≤ 1 ∧ ∀ w a v, Extends w d → Near book e w a →
      IndexedClaims.Kills (IndexedClaims.mix row bits (data a)) x done i v → v ∈ roots := by
  classical
  by_cases found : ∃ a v, Near book e d a ∧
      IndexedClaims.Kills (IndexedClaims.mix row bits (data a)) x done i v
  · obtain ⟨a, v, near, hv⟩ := found
    obtain ⟨y, eq, nz⟩ := live a near
    refine ⟨{v}, by simp, ?_⟩
    intro w b u ext hb hu
    obtain rfl := unique sep (persist ext hb) near
    exact mem_singleton.mpr (IndexedClaims.one_exception _ _ _ nz i (hu y eq) (hv y eq))
  · exact ⟨∅, by simp, fun _ a v ext h k => False.elim (found ⟨a,v,persist ext h,k⟩)⟩

section Terminal

variable {H L P : Type} [Fintype H] [Fintype L] [Fintype P]

private theorem commute (f : J → H → L → P → K) :
    (∑ i, ∑ h, ∑ l, ∑ p, f i h l p) = ∑ h, ∑ l, ∑ p, ∑ i, f i h l p := by
  rw [sum_comm]
  apply sum_congr rfl
  intro _ _
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_comm

/-- Expand the original weight opening. Its row is (digit, high row)
and its column is (low row, input). The position coefficients here are
the terminal equality weights alone, with no second position mixing. -/
theorem terminal_dot (z : K) (a : H → K) (b : L → K) (c : P → K)
    (w : Fin 8 → H → L → I → K) (x : P → Fin 8 → I → K) :
    (∑ i : Fin 8, ∑ h, (z^i.val * a h) *
      ∑ l, ∑ k, w i h l k * (b l * ∑ p, c p * ∑ j : Fin 8, z^j.val * x p j k)) =
    ∑ h, ∑ l, ∑ p, a h * b l * c p *
      ∑ i : Fin 8, ∑ j : Fin 8, z^(i.val + j.val) * dot (w i h l) (x p j) := by
  simp_rw [dot, mul_sum]
  let f := fun (i : Fin 8) h l k p (j : Fin 8) =>
    (z^i.val * a h) * (w i h l k * (b l * (c p * (z^j.val * x p j k))))
  have inner (i h l) : (∑ k, ∑ p, ∑ j, f i h l k p j) =
      ∑ p, ∑ j, ∑ k, f i h l k p j := by
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_comm
  change (∑ i, ∑ h, ∑ l, ∑ k, ∑ p, ∑ j, f i h l k p j) = _
  simp_rw [inner]
  rw [commute (fun i h l p => ∑ j, ∑ k, f i h l k p j)]
  repeat' refine sum_congr rfl ?_; intro _ _
  unfold f
  rw [pow_add]
  ring

end Terminal

/-- Grouping by rank preserves every row's assigned multiplier. -/
theorem mask_dot [DecidableEq J] (rank : I → J) (w : I → K) (m : J → K) :
    (∑ j, m j * ∑ i, if rank i = j then w i else 0) = ∑ i, m (rank i) * w i := by
  simp_rw [mul_sum]
  rw [sum_comm]
  simp [mul_ite]

/-- Collect the 8 by 8 padded digit grid on exactly 15 diagonals. -/
theorem convolution (z : K) (w x : Fin 8 → I → K) :
    (∑ n ∈ range 15, z^n * ∑ i : Fin 8, ∑ j : Fin 8,
      if i.val + j.val = n then dot (w i) (x j) else 0) =
    ∑ i : Fin 8, ∑ j : Fin 8, z^(i.val + j.val) * dot (w i) (x j) := by
  simp_rw [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  simp [mul_ite, show i.val + j.val < 15 by omega]

end IndexedSteps
