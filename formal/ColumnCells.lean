import Q44Paths
import FieldDraw

/-! Canonical Ext16M31 successor columns at linked Q44 roots. -/

namespace ColumnCells
open ReachableColumns M31Tower Q44Paths CheckpointCovers FieldPrefix
open HashDependencies (Layout Record Runs Functional slice)
noncomputable section

set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def cells (zs : List E16) := zs.flatMap fun z => List.ofFn (FieldDraw.wire z)

@[simp] theorem size (zs : List E16) : (cells zs).length = 32 * (16 * zs.length) := by
  induction zs with
  | nil => rfl
  | cons z zs ih =>
    change (List.ofFn (FieldDraw.wire z) ++ cells zs).length = _
    rw [List.length_append, List.length_ofFn, ih, List.length_cons]
    omega

def read : Nat → List Bool → Option (List E16)
  | 0, xs => if xs.isEmpty then some [] else none
  | r+1, xs =>
    if xs.length < 512 then none else do
      let z ← FieldDraw.fromWire (get xs 0)
      let zs ← read r (xs.drop 512)
      return z :: zs

theorem roundtrip (zs : List E16) : read zs.length (cells zs) = some zs := by
  induction zs with
  | nil => rfl
  | cons z zs ih =>
    let head := List.ofFn (FieldDraw.wire z)
    have h : head.length = 512 := List.length_ofFn
    have hg : get (head ++ cells zs) 0 = FieldDraw.wire z :=
      get_at 0 [] (cells zs) rfl (FieldDraw.wire z)
    have hd : (head ++ cells zs).drop 512 = cells zs := by rw [← h, List.drop_left]
    have big : ¬(head ++ cells zs).length < 512 := by rw [List.length_append, h]; omega
    change read (zs.length + 1) (head ++ cells zs) = _
    rw [read, ite_eq_right big, hg, FieldDraw.wire_decode, hd, ih]
    rfl

theorem canonical {r : Nat} {xs : List Bool} {zs : List E16} (ok : read r xs = some zs) :
    zs.length = r ∧ cells zs = xs := by
  induction r generalizing xs zs with
  | zero =>
    cases xs with
    | nil =>
      change some [] = some zs at ok
      cases ok
      exact ⟨rfl, rfl⟩
    | cons => cases ok
  | succ r ih =>
    rw [read] at ok
    split at ok
    · cases ok
    next large =>
      cases h : FieldDraw.fromWire (get xs 0) with
      | none => rw [h] at ok; cases ok
      | some z =>
        rw [h] at ok
        cases h' : read r (xs.drop 512) with
        | none => rw [h'] at ok; cases ok
        | some more =>
          rw [h'] at ok
          change some (z :: more) = some zs at ok
          cases ok
          obtain ⟨len, tail⟩ := ih h'
          have pre : List.ofFn (get xs 0) = xs.take 512 := by
            apply List.ext_getElem
            · rw [List.length_ofFn, List.length_take]; omega
            intro i hi _
            rw [List.getElem_ofFn, List.getElem_take]
            rw [List.length_ofFn] at hi
            change ((xs.drop 0)[i]?).getD false = _
            rw [List.drop_zero, List.getElem?_eq_getElem (show i < xs.length by omega)]
            rfl
          refine ⟨by rw [List.length_cons, len], ?_⟩
          change List.ofFn (FieldDraw.wire z) ++ cells more = xs
          rw [FieldDraw.decode_wire h, pre, tail, List.take_append_drop]

abbrev Column (r : Nat) := Fin r → E16

def parse (r : Nat) (xs : List Bool) : Option (Column r) := do
  let zs ← read r xs
  if h : zs.length = r then some (fun i => zs.get (i.cast h.symm)) else none

theorem packed {r : Nat} (z : Column r) (xs : List Bool) :
    parse r xs = some z ↔ cells (List.ofFn z) = xs := by
  constructor
  · intro h
    unfold parse at h
    cases t : read r xs with
    | none => rw [t] at h; cases h
    | some zs =>
      rw [t] at h
      obtain ⟨len, eq⟩ := canonical t
      subst r
      change (if h : zs.length = zs.length then some (fun i => zs.get (i.cast h.symm)) else none) = some z at h
      rw [dite_eq_left rfl] at h
      have e : zs.get = z := Option.some.inj h
      rw [← e, List.ofFn_get, eq]
  · rintro rfl
    have h := roundtrip (List.ofFn z)
    rw [List.length_ofFn] at h
    unfold parse
    rw [h]
    simp only [Option.bind_eq_bind, Option.bind_some, List.length_ofFn, ↓reduceDIte, List.get_ofFn]
    rfl

def u32 (v : Nat) : U32 := fun i => v.testBit i.val
def u64 (v : Nat) : U64 := fun i => v.testBit i.val

variable {X : Type} {s : Layout X Digest}
variable {d : DB X} {r n : Nat} {xs ys : Nodes} {todo : Siblings}
variable {source : Nat} {root : Digest} {queries : List Nat} {bitstring : X → List Bool}

def leaf (bitstring : X → List Bool) (source r i : Nat) (x : X) :=
  leafValue (u32 source) (u32 (r * 16)) (u64 i) (r * 16) (parse r) (bitstring x)

theorem salted_leaf (j : Nat) (v : Digest) (z : Column r) (salt : Digest) (a : X)
    (mem : (a,v) ∈ d) (eq : bitstring a =
      salted (u32 source) (u32 (r*16)) (u64 j) salt (cells (List.ofFn z))) :
    Opened bitstring (leaf bitstring source r j) d [] v z := by
  refine .leafNode mem ?_
  have len : (cells (List.ofFn z)).length = 32 * (r*16) := by
    rw [size, List.length_ofFn, Nat.mul_comm 16]
  rw [leaf, eq, leaf_payload _ _ _ _ _ _ len]
  exact (packed z _).mpr rfl

def reader (bitstring : X → List Bool) (source r n : Nat) (root : Digest) :
    Reader X (Fin (2^n)) (Column r) :=
  fun i => path bitstring (leaf bitstring source r i.val) (directions i.val n) root

def Present (bitstring : X → List Bool) (source : Nat) (d : DB X)
    (values : Nat → Column r) (xs : Nodes) :=
  ∀ j v, (j,v) ∈ xs → ∃ a salt, (a,v) ∈ d ∧ bitstring a =
    salted (u32 source) (u32 (r*16)) (u64 j) salt (cells (List.ofFn (values j)))

variable {values : Nat → Column r}

structure Bundle (bitstring : X → List Bool) (source : Nat) (d : DB X)
    (n : Nat) (root : Digest) (values : Nat → Column r) (queries : List Nat) : Prop where
  proof : ∃ xs ys todo, (∀ j, j ∈ queries ↔ j ∈ xs.map Prod.fst) ∧
    Ordered 0 xs ∧ (∀ a ∈ xs, a.1 < 2^n) ∧ Present bitstring source d values xs ∧
    Walk bitstring d n xs todo ys ∧ ys.head?.map Prod.snd = some root

theorem individual (s : Layout X Digest)
    (valid : Bundle bitstring source d n root values queries) (i : Fin (2^n))
    (query : i.val ∈ queries) :
    Runs s d (reader bitstring source r n root i) (values i.val) := by
  obtain ⟨_,_,_,indices,ok,bound,opened,walk,check⟩ := valid.proof
  refine authenticated s (leaf bitstring source r) values indices ok bound ?_ walk check query
  intro j v mem
  obtain ⟨a,salt,ha,eq⟩ := opened _ _ mem
  exact salted_leaf j v (values j) salt a ha eq

theorem known (fn : Functional d) (safe : ¬ s.Collides d)
    (valid : Bundle bitstring source d n root values queries) (i : Fin (2^n))
    (query : i.val ∈ queries) :
    snapshot s (reader bitstring source r n root) d i = some (values i.val) :=
  present fn safe (individual s valid i query)

theorem symbol {S : Type} (fn : Functional d) (safe : ¬ s.Collides d)
    (valid : Bundle bitstring source d n root values queries) (g : Column r → S)
    (i : Fin (2^n)) (query : i.val ∈ queries) :
    snapshot s (fun j => CheckpointCovers.map g (reader bitstring source r n root j)) d i =
      some (g (values i.val)) :=
  present fn safe ((mapped _ _ _).mpr ⟨_, individual s valid i query, rfl⟩)

theorem ordered_bundle {sorted : List Nat}
    (perm : sorted.Perm queries) (asc : sorted.Pairwise (· ≤ ·))
    (range : ∀ j ∈ queries, j < 2^n) (labels : xs.map Prod.fst = dedup sorted)
    (opened : Present bitstring source d values xs) (walk : Walk bitstring d n xs todo ys)
    (check : ys.head?.map Prod.snd = some root) :
    Bundle bitstring source d n root values queries := by
  obtain ⟨mem, ok, bound⟩ := plan perm asc range labels
  exact ⟨xs, ys, todo, mem, ok, bound, opened, walk, check⟩

theorem visible {x : X} {hist : DB X} {initial : X → Bool} {a : Record X Digest}
    (slots : ∀ a, s.inputs a = pointers (bitstring a))
    (chain : TranscriptHistory.Prefix s initial d x hist) (member : a ∈ hist)
    (link : root ∈ s.inputs a.1) :
    Visible s (reader bitstring source r n root) d x :=
  merkle bitstring (fun i : Fin (2^n) => leaf bitstring source r i.val) slots chain member link
    (fun i => directions i.val n)

/-- A column opened by a later query is already recoverable in the
database slice for the current challenge if its root is linked. -/
theorem earlier {x : X} (fn : Functional d) (safe : ¬ s.Collides d)
    (valid : Bundle bitstring source d n root values queries)
    (seen : Visible s (reader bitstring source r n root) d x)
    (i : Fin (2^n)) (query : i.val ∈ queries) :
    snapshot s (reader bitstring source r n root) (slice s d x) i = some (values i.val) := by
  have sub := HashDependencies.slice_sub s d x
  have f : Functional (slice s d x) := fun a ha b hb => fn a (sub ha) b (sub hb)
  have no : ¬ s.Collides (slice s d x) := by
    rintro ⟨a,ha,b,hb,h⟩
    exact safe ⟨a,sub ha,b,sub hb,h⟩
  exact present f no (seen i _ (individual s valid i query))

end
end ColumnCells
