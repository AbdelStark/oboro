import ReachableColumns
import CircleSteps

/-! Local answer bounds for the public indexed checkpoints.
The test can witness any collection of available columns. Its incoming
invariant is used only to count answers, never to define the mark. -/

namespace CheckpointCovers

open HashDependencies FieldPrefix IndexedSteps
variable {X I J S A K : Type} {s : Layout X Digest}

abbrev DB (X : Type) := List (Record X Digest)
abbrev Reader (X I S : Type) := I → Decoder X Digest S

def Supports (s : Layout X Digest) (r : Reader X I S) (d : DB X) (w : Table I S) :=
  ∀ i v, w i = some v → Runs s d (r i) v

variable {d f : DB X} {r : Reader X I S} {w : Table I S}

theorem Supports.grow (h : Supports s r d w) (sub : d ⊆ f) : Supports s r f w :=
  fun i v eq => Runs.grow s (h i v eq) sub

open Classical in
noncomputable def snapshot (s : Layout X Digest) (r : Reader X I S) (d : DB X) : Table I S :=
  fun i => if h : ∃ v, Runs s d (r i) v then some h.choose else none

theorem available (s : Layout X Digest) (r : Reader X I S) (d : DB X) :
    Supports s r d (snapshot s r d) := by
  intro i v h
  unfold snapshot at h
  split at h
  · next yes => exact (Option.some.inj h) ▸ yes.choose_spec
  · cases h

theorem present (fn : Functional d) (safe : ¬ s.Collides d)
    {i : I} {v : S} (found : Runs s d (r i) v) : snapshot s r d i = some v := by
  unfold snapshot
  split
  · next yes => exact congrArg some (Runs.unique s fn safe yes.choose_spec found)
  · next no => exact (no ⟨v, found⟩).elim

theorem maximal (fn : Functional d) (safe : ¬ s.Collides d) (h : Supports s r d w) :
    Extends w (snapshot s r d) :=
  fun i v eq => present fn safe (h i v eq)

open ReachableColumns in
/-- Use all the evidence visible at an earlier linked root, including
an authenticated column which was only supplied by a later query. -/
theorem localize (wire : X → List Bool) (leaf : I → X → Option S)
    (slots : ∀ a, s.inputs a = pointers (wire a)) {x : X} {root : Digest}
    (seen : ∀ a ∈ d, a.2 = root → a ∈ slice s d x) (dirs : I → List Bool)
    (h : Supports s (fun i => path wire (leaf i) (dirs i) root) d w) :
    Supports s (fun i => path wire (leaf i) (dirs i) root) (slice s d x) w :=
  fun i v eq => ReachableColumns.localize s wire (leaf i) slots seen (h i v eq)

structure Probe (s : Layout X Digest) where
  pre : DB X → Prop
  test : DB X → Digest → Prop
  grow : ∀ {d f y}, d ⊆ f → test d y → test f y
  cover : ∀ d, Functional d → ¬ s.Collides d → pre d → LocalCover (test d)

abbrev Parser (s : Layout X Digest) := Fin 336 → X → Decoder X Digest (Probe s)

def program (parse : Parser s) : Checkpoints X Digest (Probe s) where
  parse := parse
  test p := p.test
  positive := fun {p _ _ _} => p.grow

/-- It suffices to establish the incoming invariant on the entire
database. Restricting the positive test to the slice costs nothing. -/
theorem cover {p : Probe s} {x : X} (fn : Functional d) (safe : ¬ s.Collides d)
    (ready : p.pre d) : LocalCover (p.test (slice s d x)) := by
  obtain ⟨fs, ys, nf, ny, hit⟩ := p.cover d fn safe ready
  exact ⟨fs, ys, nf, ny, fun y h => hit y (p.grow (slice_sub s d x) h)⟩

/-- Rejection sampling can continue on any later block. -/
def field (s : Layout X Digest) (encode : K → List ℕ)
    (pre : DB X → Prop) (escape : DB X → K → Prop)
    (positive : ∀ {d f v}, d ⊆ f → escape d v → escape f v)
    (count : ∀ d, Functional d → ¬ s.Collides d → pre d →
      ∃ roots : Finset K, roots.card ≤ 87382 ∧ ∀ z, escape d z → z ∈ roots) : Probe s where
  pre := pre
  test d y := ∃ z, accepted y <+: encode z ∧ escape d z
  grow sub := fun ⟨z, h, k⟩ => ⟨z, h, positive sub k⟩
  cover d fn safe ready := by
    obtain ⟨roots, size, hit⟩ := count d fn safe ready
    refine ⟨roots.toList.map encode, [], ?_, Nat.zero_le _, ?_⟩
    · simpa only [List.length_map, Finset.length_toList] using size
    · rintro y ⟨z, h, k⟩
      exact .inr ⟨encode z, List.mem_map.mpr ⟨z, Finset.mem_toList.mpr (hit z k), rfl⟩, h⟩

/-- For the final seed the successor is known. At earlier seeds it
is the flattening of a uniquely decodable successor. -/
structure Candidate (s : Layout X Digest) (A : Type) where
  has : DB X → A → Prop
  grow : ∀ {d f a}, d ⊆ f → has d a → has f a
  single : ∀ {d a b}, Functional d → ¬ s.Collides d → has d a → has d b → a = b

def fixed (s : Layout X Digest) (a : A) : Candidate s A where
  has _ b := b = a
  grow _ h := h
  single _ _ eq eq' := eq.trans eq'.symm

variable [Fintype I]

def decoded {B : Type} (s : Layout X Digest) (r : Reader X I S)
    (book : B → I → S) (e : ℕ) (sep : Separated book e) (flatten : B → A) :
    Candidate s A where
  has d a := ∃ w b, Supports s r d w ∧ Near book e w b ∧ a = flatten b
  grow sub := fun ⟨w, b, h, near, eq⟩ => ⟨w, b, h.grow sub, near, eq⟩
  single fn safe := by
    rintro ⟨w, a, h, ha, rfl⟩ ⟨u, b, k, hb, rfl⟩
    exact congrArg flatten (IndexedSteps.unique sep (persist (maximal fn safe h) ha)
      (persist (maximal fn safe k) hb))

set_option exponentiation.threshold 512

def seed (s : Layout X Digest) (r : Reader X I S)
    (book : A → I → S) (e : ℕ) (right : A → Prop)
    (next : Candidate s A) (draws : Digest → List I)
    (miss : ∀ g : Finset I, g.card + e < Fintype.card I →
      ∃ ys : Finset Digest, ys.card ≤ 2 ^ 118 ∧ ∀ y, (∀ i ∈ draws y, i ∈ g) → y ∈ ys) :
    Probe s where
  pre d := ∀ a, Near book e (snapshot s r d) a → ¬ right a
  test d y := ∃ w a, Supports s r d w ∧ next.has d a ∧ right a ∧
    ∀ i ∈ draws y, w i = some (book a i)
  grow sub := fun ⟨w, a, h, u, ok, agree⟩ => ⟨w, a, h.grow sub, next.grow sub u, ok, agree⟩
  cover d fn safe wrong := by
    obtain ⟨ys, count, hit⟩ := seed_cover book e _ right wrong (next.has d)
      (fun _ _ => next.single fn safe) draws _ miss
    refine ⟨[], ys.toList, Nat.zero_le _, ?_, ?_⟩
    · simpa only [Finset.length_toList] using count
    · rintro y ⟨w, a, h, u, ok, agree⟩
      exact .inl (Finset.mem_toList.mpr (hit y a w (maximal fn safe h) u ok agree))

variable [Field K] [Fintype J]

section
open IndexedClaims
variable [DecidableEq I]

/-- Initial group separation and the later mixing of sampled constraints
have the same event. Only the source and residual functions differ. -/
def mixing (s : Layout X Digest) (encode : K → List ℕ) (src : Candidate s A)
    (row : I → Bool) (bits : J → I → Bool) (data : A → J → K)
    (x : I → K) (done : List I) (i : I) : Probe s :=
  field s encode (fun d => ∀ a, src.has d a → Live (mix row bits (data a)) x done)
    (fun d z => ∃ a, src.has d a ∧ Kills (mix row bits (data a)) x done i z)
    (fun sub ⟨a, h, k⟩ => ⟨a, src.grow sub h, k⟩) (by
      classical
      intro d fn safe live
      by_cases found : ∃ a z, src.has d a ∧ Kills (mix row bits (data a)) x done i z
      · obtain ⟨a, z, ha, kz⟩ := found
        obtain ⟨y, eq, nz⟩ := live a ha
        refine ⟨{z}, by simp, ?_⟩
        rintro v ⟨b, hb, kv⟩
        obtain rfl := src.single fn safe ha hb
        exact Finset.mem_singleton.mpr (one_exception row bits _ nz i (kv y eq) (kz y eq))
      · exact ⟨∅, by simp, fun z ⟨a, ha, k⟩ => (found ⟨a, z, ha, k⟩).elim⟩)

open Polynomial in
def point (s : Layout X Digest) (encode : K → List ℕ)
    (row : I → Bool) (bits : J → I → Bool) (x : I → K)
    (w m : J → K[X]) (reported : J → K) (q : K[X])
    (degree : ∀ j, (w j).natDegree ≤ 14 ∧ (m j).natDegree ≤ 14)
    (bound : q.natDegree ≤ 28) (check : q.coeff 14 = mix row bits reported x) : Probe s :=
  field s encode (fun _ => mix row bits (fun j => reported j - groupSum (w j) (m j)) x ≠ 0)
    (fun _ z => q.eval z = (honestQ row bits x w m).eval z) (fun _ h => h)
    (fun _ _ _ live => by
      obtain ⟨roots, size, hit⟩ := IndexedClaims.point row bits x w m reported q degree bound check live
      exact ⟨roots, size.trans (by decide), hit⟩)

end

def productRound (s : Layout X Digest) (encode : K → List ℕ) (two : (2 : K) ≠ 0)
    (a b c g : J → K) (p q t : K) : Probe s :=
  field s encode (fun _ => p+q ≠ product a b c g 0 + product a b c g 1)
    (fun _ z => (poly p q t).eval z = product a b c g z) (fun _ h => h)
    (fun _ _ _ wrong => by
      obtain ⟨roots, size, hit⟩ := product_cover two a b c g p q t wrong
      exact ⟨roots, size.trans (by decide), hit⟩)

section Mapping
variable {T : Type}

def map (g : S → T) : Decoder X Digest S → Decoder X Digest T
  | .fail => .fail
  | .done v => .done (g v)
  | .lookup ptr next => .lookup ptr (fun a => map g (next a))

theorem mapped (c : Decoder X Digest S) (g : S → T) (v : T) :
    Runs s d (map g c) v ↔ ∃ u, Runs s d c u ∧ v = g u := by
  induction c with
  | fail =>
    rw [map]
    constructor
    · intro h; cases h
    · rintro ⟨_, h, _⟩; cases h
  | done a =>
    rw [map]
    constructor
    · intro h; cases h; exact ⟨_, .done _, rfl⟩
    · rintro ⟨_, h, rfl⟩; cases h; exact .done _
  | lookup ptr next ih =>
    rw [map]
    constructor
    · intro h
      cases h with
      | @lookup _ _ a _ mem eq rest =>
        obtain ⟨u, h, rfl⟩ := (ih a).mp rest
        exact ⟨u, .lookup mem eq h, rfl⟩
    · rintro ⟨u, h, rfl⟩
      cases h with
      | @lookup _ _ a _ mem eq rest =>
        exact .lookup mem eq ((ih a).mpr ⟨_, rest, rfl⟩)

omit [Fintype I] in
theorem map_extends (fn : Functional d) (safe : ¬ s.Collides d)
    {g : S → T} {w : Table I T} (hw : Supports s (fun i => map g (r i)) d w) :
    Extends w (fun i => (snapshot s r d i).map g) := by
  intro i v hv
  obtain ⟨u, run, rfl⟩ := (mapped (r i) g v).mp (hw i v hv)
  exact congrArg (Option.map g) (present (r := r) (i := i) fn safe run)

end Mapping

open CircleSteps in
def rowRound [Fintype K] (s : Layout X Digest) (encode : K → List ℕ)
    (two : (2 : K) ≠ 0) {n e : ℕ} {x : I → K} (dom : Domain x n e) (cap : e < 87382)
    (r : Reader X I (Pair (J → K))) (p q t : K) (u v : Cells J n → K) : Probe s :=
  field s encode
    (fun d => ∀ a : Pair (Rows K J n), Near (both x) e (snapshot s r d) a →
      p + q ≠ (∑ i, unpack a.1 i * u i) + (∑ i, unpack a.2 i * v i))
    (fun d z => ∃ w b, Supports s (fun i => map (symbol z) (r i)) d w ∧
      Near (book x) e w b ∧ (poly p q t).eval z = value u v z b)
    (fun sub ⟨w, b, h, near, eq⟩ => ⟨w, b, h.grow sub, near, eq⟩) (by
      intro d fn safe wrong
      obtain ⟨roots, size, hit⟩ := descent two dom _ p q t u v wrong
      refine ⟨roots, size.trans (by omega), ?_⟩
      rintro z ⟨w, b, h, near, eq⟩
      exact hit z w b (map_extends fn safe h) near eq)

/-- A prior answer from the same database. All the evidence used at
this checkpoint must also be visible from its own address. -/
def Recorded (parse : Parser s) (d : DB X) (p : Probe s) (y : Digest) :=
  ∃ x i, (x, y) ∈ d ∧ Runs s (slice s d x) (parse i x) p ∧
    (p.test d y → p.test (slice s d x) y)

inductive Replay (parse : Parser s) (d : DB X) : Prop → Prop where
  | start {a : Prop} : a → Replay parse d a
  | step {p : Probe s} {y : Digest} {a : Prop} :
      Replay parse d (p.pre d) → Recorded parse d p y →
      (p.pre d → ¬ p.test d y → a) → Replay parse d a

variable {parse : Parser s} {a : Prop}

theorem progress (trace : Replay parse d a) :
    a ∨ ∃ b ∈ d, check s (program parse) (slice s d b.1) b.1 b.2 := by
  induction trace with
  | start init => exact .inl init
  | @step p y _ _ recorded next ih =>
    rcases ih with ok | hit
    · by_cases escaped : p.test d y
      · obtain ⟨x, i, mem, run, localize⟩ := recorded
        exact .inr ⟨(x, y), mem, i, p, run, localize escaped⟩
      · exact .inl (next ok escaped)
    · exact .inr hit

theorem finish (trace : Replay parse d False) :
    ∃ b ∈ d, check s (program parse) (slice s d b.1) b.1 b.2 :=
  (progress trace).resolve_left id

/-- This is the last-answer hypothesis of reachable512 with a
trace obligation in place of a cardinality assumption. -/
theorem bounded {x : X} (fn : Functional d)
    (good : ¬ s.Bad (mark s (program parse)) d)
    (trace : ∀ i p, Runs s (slice s d x) (parse i x) p → Replay parse d (p.pre d))
    {i : Fin 336} {p : Probe s} (run : Runs s (slice s d x) (parse i x) p) :
    LocalCover (p.test (slice s d x)) := by
  apply cover fn (fun bad => good (.inl bad))
  rcases progress (trace i p run) with ok | ⟨b, mem, hit⟩
  · exact ok
  · exact (good (.inr ⟨b, mem, (one_slice s (program parse) _ _ _).mpr hit⟩)).elim

end CheckpointCovers

#print axioms CheckpointCovers.bounded
#print axioms CheckpointCovers.rowRound
#print axioms CheckpointCovers.finish
