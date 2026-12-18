import HashDependencies
import FieldPrefix

/-! Recoverable prefixes in a partial oracle. Use only records connected
to the final address by raw or chain links. A support may be smaller
than this slice, but cannot resolve a pointer differently in it. -/

namespace HashDependencies
open Layout
variable {X Y P : Type}

def Functional (d : List (Record X Y)) :=
  ∀ a ∈ d, ∀ b ∈ d, a.1 = b.1 → a.2 = b.2

inductive Pointer (Y : Type) where
  | raw : Y → Pointer Y
  | chain : Y → Pointer Y

variable (s : Layout X Y)

def Refers : Pointer Y → Record X Y → Prop
  | .raw t, a => a.2 = t
  | .chain t, a => s.output a = t

/-- An adaptive deterministic parser. A missing preimage gives no result. -/
inductive Decoder (X Y P : Type) where
  | done : P → Decoder X Y P
  | fail
  | lookup : Pointer Y → (Record X Y → Decoder X Y P) → Decoder X Y P

inductive Runs (d : List (Record X Y)) : Decoder X Y P → P → Prop where
  | done (p) : Runs d (.done p) p
  | lookup {ptr next a p} : a ∈ d → Refers s ptr a →
      Runs d (next a) p → Runs d (.lookup ptr next) p

theorem Runs.grow {d e : List (Record X Y)} {c : Decoder X Y P} {p : P}
    (h : Runs s d c p) (sub : d ⊆ e) : Runs s e c p := by
  induction h with
  | done => exact .done _
  | lookup mem ptr _ ih => exact .lookup (sub mem) ptr ih

theorem Runs.unique {d : List (Record X Y)} {c : Decoder X Y P} {p q : P}
    (fn : Functional d) (safe : ¬ s.Collides d)
    (h : Runs s d c p) (g : Runs s d c q) : p = q := by
  induction h generalizing q with
  | done => cases g; rfl
  | @lookup ptr next a p ha pa _ ih =>
    cases g with
    | @lookup _ _ b _ hb pb rest =>
      have addr : a.1 = b.1 := by
        apply Classical.byContradiction
        intro ne
        apply safe
        refine ⟨a, ha, b, hb, ne, ?_⟩
        cases ptr with
        | raw => exact .inl (Eq.trans pa (Eq.symm pb))
        | chain => exact .inr (Eq.trans pa (Eq.symm pb))
      obtain rfl := Prod.ext addr (fn _ ha _ hb addr)
      exact ih rest

/-- Dependencies reachable from one address, without following a pointer
from an unrelated component or requiring a global ordering of records. -/
inductive Reaches (d : List (Record X Y)) (x : X) : Record X Y → Prop where
  | root {a} : a ∈ d → s.Reads x a → Reaches d x a
  | step {a b} : Reaches d x b → a ∈ d → s.Reads b.1 a → Reaches d x a

open Classical in
noncomputable def slice (d : List (Record X Y)) (x : X) : List (Record X Y) :=
  d.filter fun a => Reaches s d x a

theorem mem_slice {x : X} {d : List (Record X Y)} {a : Record X Y} :
    a ∈ slice s d x ↔ Reaches s d x a := by
  simp only [slice, List.mem_filter, decide_eq_true_eq]
  exact ⟨And.right, fun h => ⟨by cases h <;> assumption, h⟩⟩

theorem slice_sub (d : List (Record X Y)) (x : X) : slice s d x ⊆ d :=
  fun _ h => (List.mem_filter.mp h).1

theorem slice_mono {d e : List (Record X Y)} (sub : d ⊆ e) (x : X) :
    slice s d x ⊆ slice s e x := by
  intro a ha
  apply (mem_slice s).mpr
  replace ha := (mem_slice s).mp ha
  induction ha with
  | root h p => exact .root (sub h) p
  | step _ h p ih => exact .step ih (sub h) p

theorem slice_linked (d : List (Record X Y)) (x : X) (a : Record X Y)
    (ha : a ∈ slice s d x) : s.Reads x a ∨ ∃ b ∈ slice s d x, s.Reads b.1 a := by
  cases (mem_slice s).mp ha with
  | root _ link => exact .inl link
  | step mem _ link => exact .inr ⟨_, (mem_slice s).mpr mem, link⟩

theorem slice_again (d : List (Record X Y)) (x : X) :
    slice s d x ⊆ slice s (slice s d x) x := by
  intro a ha
  apply (mem_slice s).mpr
  have reached := (mem_slice s).mp ha
  clear ha
  induction reached with
  | root h p => exact .root ((mem_slice s).mpr (.root h p)) p
  | step prior h p ih => exact .step ih ((mem_slice s).mpr (.step prior h p)) p

/-- All records available through an earlier bound digest are still
linked from the later address. -/
theorem subslice {d : List (Record X Y)} {x : X} {a : Record X Y}
    (ha : a ∈ slice s d x) : slice s d a.1 ⊆ slice s d x := by
  intro b hb
  apply (mem_slice s).mpr
  replace hb := (mem_slice s).mp hb
  induction hb with
  | root h p => exact .step ((mem_slice s).mp ha) h p
  | step _ h p ih => exact .step ih h p

/-- A parse yields the pre-challenge state, whose positive tests can
read authenticated columns. No negative test for a missing record. -/
structure Checkpoints (X Y P : Type) where
  parse : Fin 336 → X → Decoder X Y P
  test : P → List (Record X Y) → Y → Prop
  positive : ∀ {p d e y}, d ⊆ e → test p d y → test p e y

variable (c : Checkpoints X Y P)

def check (d : List (Record X Y)) (x : X) (y : Y) :=
  ∃ i p, Runs s d (c.parse i x) p ∧ c.test p d y

def mark (d : List (Record X Y)) (x : X) (y : Y) := check s c (slice s d x) x y

theorem check_grows {d e : List (Record X Y)} {x : X} {y : Y}
    (sub : d ⊆ e) (h : check s c d x y) : check s c e x y := by
  obtain ⟨i, p, run, hit⟩ := h
  exact ⟨i, p, Runs.grow s run sub, c.positive sub hit⟩

/-- All supporting subgraphs together are equivalent to one test on
the entire reachable slice. This holds even in a cyclic database. -/
theorem one_slice (d : List (Record X Y)) (x : X) (y : Y) :
    s.Possible (mark s c) d x y ↔ check s c (slice s d x) x y := by
  constructor
  · rintro ⟨w, sub, _, h⟩
    exact check_grows s c (slice_mono s sub x) h
  · intro h
    exact ⟨_, slice_sub s d x, slice_linked s d x, check_grows s c (slice_again s d x) h⟩

/-- Every checkable earlier event is unmarked in a good database. -/
theorem prior {d : List (Record X Y)} {a : Record X Y} {i : Fin 336} {p : P}
    (good : ¬ s.Bad (mark s c) d) (ha : a ∈ d)
    (run : Runs s (slice s d a.1) (c.parse i a.1) p) :
    ¬ c.test p (slice s d a.1) a.2 := by
  intro hit
  exact good (.inr ⟨a, ha, (one_slice s c _ _ _).mpr ⟨i, p, run, hit⟩⟩)

open FieldPrefix
set_option exponentiation.threshold 512

/-- Budget for one parsed checkpoint. Fields and seeds may overlap. -/
def LocalCover (test : FieldPrefix.Digest → Prop) : Prop :=
  ∃ (fields : List (List Nat)) (seeds : List FieldPrefix.Digest),
    fields.length ≤ 87382 ∧ seeds.length ≤ 2 ^ 118 ∧
    ∀ y, test y → y ∈ seeds ∨ ∃ t ∈ fields, accepted y <+: t

theorem combine (cases : Fin 336 → FieldPrefix.Digest → Prop)
    (bounds : ∀ i, LocalCover (cases i)) : FieldPrefix.Cover fun y => ∃ i, cases i y := by
  let fields := fun i => Classical.choose (bounds i)
  have rest (i) := Classical.choose_spec (bounds i)
  let seeds := fun i => Classical.choose (rest i)
  have h (i) : (fields i).length ≤ 87382 ∧ (seeds i).length ≤ 2 ^ 118 ∧
      ∀ y, cases i y → y ∈ seeds i ∨ ∃ t ∈ fields i, accepted y <+: t :=
    Classical.choose_spec (rest i)
  let ids := List.ofFn (fun i : Fin 336 => i)
  have size : ids.length = 336 := List.length_ofFn
  refine ⟨ids.flatMap fields, ids.flatMap seeds, ?_, ?_, ?_⟩
  · simpa only [size] using flat_bound fields 87382 (fun i => (h i).1) ids
  · simpa only [size] using flat_bound seeds (2 ^ 118) (fun i => (h i).2.1) ids
  · rintro y ⟨i, hit⟩
    have mem : i ∈ ids := List.mem_ofFn.mpr ⟨i, rfl⟩
    rcases (h i).2.2 y hit with seed|⟨t, ht, hp⟩
    · exact .inl (List.mem_flatMap.mpr ⟨i, mem, seed⟩)
    · exact .inr ⟨t, List.mem_flatMap.mpr ⟨i, mem, ht⟩, hp⟩

/-- Reduce the quantum insertion hypothesis to a bound at a single
resolved checkpoint of one tile. No factor for the number of supports. -/
theorem reachable_cover (layout : Layout X FieldPrefix.Digest)
    (program : Checkpoints X FieldPrefix.Digest P)
    (d : List (Record X FieldPrefix.Digest)) (x : X)
    (fn : Functional d) (good : ¬ layout.Bad (mark layout program) d)
    (bound : ∀ i p, Runs layout (slice layout d x) (program.parse i x) p →
      LocalCover (program.test p (slice layout d x))) :
    FieldPrefix.Cover (layout.Possible (mark layout program) d x) := by
  let w := slice layout d x
  let cases := fun i y => ∃ p, Runs layout w (program.parse i x) p ∧ program.test p w y
  have safe : ¬ layout.Collides d := fun h => good (.inl h)
  have combined : FieldPrefix.Cover (fun y => ∃ i, cases i y) := by
    apply combine
    intro i
    by_cases found : ∃ p, Runs layout w (program.parse i x) p
    · obtain ⟨p, hp⟩ := found
      obtain ⟨fields, seeds, nf, ns, h⟩ := bound i p hp
      refine ⟨fields, seeds, nf, ns, ?_⟩
      rintro y ⟨q, hq, hit⟩
      have sub := slice_sub layout d x
      obtain rfl := Runs.unique layout fn safe
        (Runs.grow layout hp sub) (Runs.grow layout hq sub)
      exact h y hit
    · exact ⟨[], [], Nat.zero_le _, Nat.zero_le _, fun _ ⟨p, r, _⟩ =>
        False.elim (found ⟨p, r⟩)⟩
  obtain ⟨fields, seeds, nf, ns, h⟩ := combined
  refine ⟨fields, seeds, nf, ns, ?_⟩
  intro y hit
  exact h y ((one_slice layout program d x y).mp hit)

end HashDependencies
#print axioms HashDependencies.reachable_cover
