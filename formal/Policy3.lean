import Std

/-! A single public row binding of the Policy 3 proximity argument.
A symbol can be a vector of rows. Distances count columns.
The code and two-point interpolation laws are explicit hypotheses. -/

namespace Policy3

variable {K I S : Type} [DecidableEq S]
abbrev Word (I S : Type) := I → S

def mix (f : K → S → S → S) (r : K) (u v : Word I S) : Word I S :=
  fun i => f r (u i) (v i)

def distance (cols : List I) (x y : Word I S) : Nat :=
  (cols.filter fun i => decide (x i ≠ y i)).length

def errors (cols : List I) (x y a b : Word I S) : List I :=
  cols.filter fun i => decide (x i ≠ a i ∨ y i ≠ b i)

private theorem cover {p q r s : I → Bool} (cols : List I)
    (h : ∀ i, p i = true → q i = true ∨ r i = true ∨ s i = true) :
    (cols.filter p).length ≤
      (cols.filter q).length + (cols.filter r).length + (cols.filter s).length := by
  induction cols with
  | nil => simp
  | cons i cols ih =>
    have := h i
    simp only [List.filter_cons]
    split <;> split <;> split <;> split <;> simp_all <;> omega

/-- Each challenge needs a witness column and no two can use the same one. -/
private theorem count_witnesses {good : List K} {cols : List I} (R : K → I → Prop)
    (distinct : good.Nodup)
    (exists_col : ∀ k ∈ good, ∃ i ∈ cols, R k i)
    (unique : ∀ i ∈ cols, ∀ k l, R k i → R l i → k = l) :
    good.length ≤ cols.length := by
  classical
  cases cols with
  | nil =>
    cases good with
    | nil => simp
    | cons k ks =>
      obtain ⟨_, h, _⟩ := exists_col k (by simp)
      simp at h
  | cons i is =>
    let w (k : K) := if h : k ∈ good then (exists_col k h).choose else i
    have hw (k : K) (hk : k ∈ good) : w k ∈ i :: is ∧ R k (w k) := by
      simpa [w, hk] using (exists_col k hk).choose_spec
    have nd : (good.map w).Nodup := by
      apply List.pairwise_map.mpr
      refine List.Pairwise.imp_of_mem ?_ distinct
      intro k l hk hl ne eq
      exact ne (unique _ (hw k hk).1 k l (hw k hk).2 (eq.symm ▸ (hw l hl).2))
    have sub : good.map w ⊆ i :: is := by
      intro j hj
      obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hj
      exact (hw k hk).1
    simpa only [List.length_map] using nd.length_le_of_subset sub

/-- For a jointly far pair, at most e + 1 distinct challenges can give
a word within e columns of the code. No independence of rows is assumed. -/
theorem affine_fold (cols : List I) (e : Nat) (C : Word I S → Prop)
    (f : K → S → S → S)
    (separate : ∀ {r s : K} {x y a b : S}, r ≠ s →
      f r x y = f r a b → f s x y = f s a b → x = a ∧ y = b)
    (closed : ∀ r x y, C x → C y → C (mix f r x y))
    (interpolate : ∀ {r s : K} {x y : Word I S}, r ≠ s → C x → C y →
      ∃ a b, C a ∧ C b ∧ mix f r a b = x ∧ mix f s a b = y)
    (apart : ∀ x y, C x → C y → distance cols x y ≤ 3 * e → x = y)
    (x y : Word I S) (far : ∀ a b, C a → C b → e < (errors cols x y a b).length)
    (good : List K) (distinct : good.Nodup)
    (near : ∀ r ∈ good, ∃ z, C z ∧ distance cols (mix f r x y) z ≤ e) :
    good.length ≤ e + 1 := by
  match good with
  | [] => simp
  | [_] => simp
  | r :: s :: rest =>
    have rs : r ≠ s := fun h => (List.nodup_cons.mp distinct).1 (by simp [h])
    obtain ⟨u, cu, hu⟩ := near r (by simp)
    obtain ⟨v, cv, hv⟩ := near s (by simp)
    obtain ⟨a, b, ca, cb, rfl, rfl⟩ := interpolate rs cu cv
    -- All other nearby codewords lie on the same line by the distance gap.
    have line (t : K) (ht : t ∈ r :: s :: rest) :
        distance cols (mix f t x y) (mix f t a b) ≤ e := by
      obtain ⟨z, cz, hz⟩ := near t ht
      have eq : mix f t a b = z := by
        apply apart _ _ (closed t _ _ ca cb) cz
        suffices distance cols (mix f t a b) z ≤
            distance cols (mix f r x y) (mix f r a b) +
            distance cols (mix f s x y) (mix f s a b) +
            distance cols (mix f t x y) z by omega
        apply cover
        intro i
        simp only [decide_eq_true_eq]
        unfold mix
        intro bad
        by_cases hr : f r (x i) (y i) = f r (a i) (b i)
        · by_cases hs : f s (x i) (y i) = f s (a i) (b i)
          · obtain ⟨hx, hy⟩ := separate rs hr hs
            exact .inr (.inr (by rwa [hx, hy]))
          · exact .inr (.inl hs)
        · exact .inl hr
      rwa [eq]
    -- Every good challenge must erase an error among the first e + 1.
    let bad := (errors cols x y a b).take (e + 1)
    have size : bad.length = e + 1 :=
      List.length_take.trans (Nat.min_eq_left (far a b ca cb))
    rw [← size]
    apply count_witnesses (fun t i => mix f t x y i = mix f t a b i) distinct
    · intro t ht
      apply Classical.byContradiction
      intro h
      let differs (i : I) := decide (mix f t x y i ≠ mix f t a b i)
      have all : bad.filter differs = bad := by
        apply List.filter_eq_self.mpr
        exact fun i hi => decide_eq_true (fun eq => h ⟨i, hi, eq⟩)
      have sub : bad.Sublist cols := (List.take_sublist _ _).trans List.filter_sublist
      have le := (List.Sublist.filter differs sub).length_le
      rw [all, size] at le
      exact Nat.not_succ_le_self e (Nat.le_trans le (line t ht))
    · intro i hi k l hk hl
      apply Classical.byContradiction
      intro ne
      have err := (List.mem_filter.mp (List.mem_of_mem_take hi)).2
      obtain ⟨hx, hy⟩ := separate ne hk hl
      simp [hx, hy] at err

/-- If the physical folded word is near the true codeword, every
different codeword disagrees with it in at least D - e columns. -/
theorem wrong_candidate (cols : List I) (x u v : Word I S) (e D : Nat)
    (near : distance cols x u ≤ e) (separated : D ≤ distance cols u v) :
    D - e ≤ distance cols x v := by
  have triangle : distance cols u v ≤ distance cols x u + distance cols x v +
      (cols.filter fun _ => false).length := by
    apply cover
    intro i
    simp only [decide_eq_true_eq]
    intro h
    by_cases hx : x i = u i
    · exact .inr (.inl (by rwa [hx]))
    · exact .inl hx
  rw [List.filter_eq_nil_iff.mpr (by simp), List.length_nil] at triangle
  omega

-- Count full challenge strings, stopping at their first escape. The state
-- may include the whole prefix and an adaptive prover's deterministic tape.
variable {State : Type}

def escaping (alphabet : List K) (step : State → K → State)
    (bad : State → K → Bool) : Nat → State → Nat
  | 0, _ => 0
  | n + 1, s =>
    (alphabet.map fun k =>
      if bad s k then alphabet.length ^ n else escaping alphabet step bad n (step s k)).sum

private theorem sum_branches (xs : List K) (p : K → Bool) (f : K → Nat)
    (N B T : Nat) (bound : ∀ k, N * f k ≤ B) :
    N * (xs.map fun k => if p k then T else f k).sum ≤
      xs.length * B + (xs.filter p).length * (N * T) := by
  induction xs with
  | nil => simp
  | cons k ks ih =>
    have := bound k
    cases h : p k <;>
      simp only [List.map_cons, List.sum_cons, List.filter_cons, h, Bool.false_eq_true,
        ↓reduceIte, List.length_cons, Nat.mul_add, Nat.add_mul, Nat.one_mul] <;> omega

/-- After n independent uniform draws there are at most n * E / |K|
escaping strings as a fraction of all strings, given at most E choices
at each node. A far-to-near row fold has E = e + 1 by affine_fold. -/
theorem repeated (alphabet : List K) (step : State → K → State)
    (bad : State → K → Bool) (E : Nat)
    (each : ∀ s, (alphabet.filter (bad s)).length ≤ E) (n : Nat) (s : State) :
    alphabet.length * escaping alphabet step bad n s ≤ n * E * alphabet.length ^ n := by
  induction n generalizing s with
  | zero => simp [escaping]
  | succ n ih =>
    rw [escaping]
    let N := alphabet.length
    have h := sum_branches alphabet (bad s)
      (fun k => escaping alphabet step bad n (step s k)) N (n * E * N ^ n) (N ^ n)
      (fun k => ih (step s k))
    refine Nat.le_trans h ?_
    have le := Nat.mul_le_mul_right (N * N ^ n) (each s)
    refine Nat.le_trans (Nat.add_le_add_left le _) ?_
    rw [Nat.pow_succ, Nat.add_mul, Nat.one_mul, Nat.add_mul]
    apply Nat.le_of_eq
    unfold N
    ac_rfl

-- At 3e = D = 3 the length-three repetition code over F₃ fails the bound.
-- Every possible interpolating challenge is good for a jointly far pair.
private def a (i : Fin 3) : Fin 3 := if i = 2 then 1 else 0
private def b (i : Fin 3) : Fin 3 := if i = 1 then 1 else 0
private def line (r x y : Fin 3) := (1 - r) * x + r * y

theorem boundary :
    (∀ u v : Fin 3, u ≠ v →
       distance [0,1,2] (fun _ : Fin 3 => u) (fun _ => v) = 3) ∧
    (∀ u v : Fin 3, 1 < (errors [0,1,2] a b (fun _ => u) (fun _ => v)).length) ∧
    (∀ r : Fin 3, ∃ z : Fin 3, distance [0,1,2] (mix line r a b) (fun _ => z) ≤ 1) := by
  decide

end Policy3
