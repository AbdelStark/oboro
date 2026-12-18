import Reachable

/-! A salted Merkle path in the linked-record model. Bits within each
byte are in little-endian order. The pointer count does not depend on
an adversary's maximum query length. -/

namespace ReachableColumns

open HashDependencies FieldPrefix

variable {X Y S : Type}

def get (bits : List Bool) (start : Nat) : Digest :=
  fun i => ((bits.drop (8 * start))[i.val]?).getD false

def pointers (bits : List Bool) := (List.range (2 ^ 16)).map (get bits)

theorem pointer_count (bits : List Bool) : (pointers bits).length = 2 ^ 16 := by
  rw [pointers, List.length_map, List.length_range]

theorem get_at (start : Nat) (pre post : List Bool) (h : pre.length = 8 * start)
    (value : Digest) : get (pre ++ (List.ofFn value ++ post)) start = value := by
  funext i
  have fit : i.val < (List.ofFn value).length := by rw [List.length_ofFn]; exact i.isLt
  unfold get
  rw [← h, List.drop_left, List.getElem?_append_left fit,
    List.getElem?_eq_getElem fit, List.getElem_ofFn]
  rfl

theorem included {start : Nat} (pre post : List Bool) (h : pre.length = 8 * start)
    (small : start < 2 ^ 16) (value : Digest) :
    value ∈ pointers (pre ++ (List.ofFn value ++ post)) :=
  List.mem_map.mpr ⟨start, List.mem_range.mpr small, get_at start pre post h value⟩

private def one := true :: List.replicate 7 false

def parent (left right : Digest) := one ++ (List.ofFn left ++ List.ofFn right)

def child (side : Bool) (bits : List Bool) : Option Digest :=
  if bits.length = 8 * 129 ∧ bits.take 8 = one then
    some (get bits (if side then 65 else 1))
  else none

theorem children (l r : Digest) :
    child false (parent l r) = some l ∧ child true (parent l r) = some r := by
  have len : (parent l r).length = 8 * 129 := by
    rw [parent, List.length_append, List.length_append, List.length_ofFn, List.length_ofFn]; rfl
  have tag : (parent l r).take 8 = one := List.take_left (l₁ := one) (l₂ := List.ofFn l ++ List.ofFn r)
  have left := get_at 1 one (List.ofFn r) rfl l
  have right := get_at 65 (one ++ List.ofFn l) [] (by rw [List.length_append, List.length_ofFn]; rfl) r
  simp only [List.append_nil, List.append_assoc] at right
  have ok := And.intro len tag
  unfold child
  simp only [ok, ↓reduceIte]
  exact ⟨congrArg some left, congrArg some right⟩

theorem linked (side : Bool) (bits : List Bool) (v : Digest)
    (ok : child side bits = some v) : v ∈ pointers bits := by
  unfold child at ok
  split at ok
  · have eq := Option.some.inj ok
    apply List.mem_map.mpr
    exact ⟨_, List.mem_range.mpr (by split <;> decide), eq⟩
  · contradiction

/-- A fixed leaf decoder checks the source, index, active height
and payload. A path is ordered from root to leaf, false for left. -/
def path (wire : X → List Bool) (leaf : X → Option S) :
    List Bool → Digest → Decoder X Digest S
  | [], t => .lookup (.raw t) fun a =>
      match leaf a.1 with
      | none => .fail
      | some v => .done v
  | dir :: more, t => .lookup (.raw t) fun a =>
      match child dir (wire a.1) with
      | none => .fail
      | some next => path wire leaf more next

variable (s : Layout X Digest) (wire : X → List Bool) (leaf : X → Option S)

/-- A bottom-up path needs the hash records of its own leaf and
each visited parent. A sibling digest need not have a preimage. -/
inductive Opened (d : List (Record X Digest)) : List Bool → Digest → S → Prop where
  | leafNode {x t v} : (x,t) ∈ d → leaf x = some v → Opened d [] t v
  | branch {x t l r dir more v} : (x,t) ∈ d → wire x = parent l r →
      Opened d more (if dir then r else l) v → Opened d (dir :: more) t v


/-- Once a root is linked from a checkpoint, searching the whole
database instead of the reachable slice yields no additional values. -/
theorem localize (slots : ∀ a, s.inputs a = pointers (wire a))
    {d : List (Record X Digest)} {x : X} {dirs : List Bool} {root : Digest} {v : S}
    (seen : ∀ a ∈ d, a.2 = root → a ∈ slice s d x)
    (run : Runs s d (path wire leaf dirs root) v) :
    Runs s (slice s d x) (path wire leaf dirs root) v := by
  induction dirs generalizing root with
  | nil =>
    rw [path] at run ⊢
    cases run with
    | @lookup _ _ a _ mem eq rest =>
      refine .lookup (seen a mem eq) eq ?_
      cases value : leaf a.1 <;> simp only [value] at rest ⊢ <;> cases rest
      exact .done _
  | cons dir more ih =>
    rw [path] at run ⊢
    cases run with
    | @lookup _ _ a _ mem eq rest =>
      have hit := seen a mem eq
      refine .lookup hit eq ?_
      cases next : child dir (wire a.1) with
      | none =>
        simp only [next] at rest
        cases rest
      | some t =>
        simp only [next] at rest ⊢
        apply ih _ rest
        intro b hb he
        apply (mem_slice s).mpr
        refine .step ((mem_slice s).mp hit) hb (.inl ?_)
        rw [he, slots]
        exact linked _ _ _ next

theorem decode_path {d : List (Record X Digest)} {dirs : List Bool} {root : Digest} {v : S}
    (cert : Opened wire leaf d dirs root v) :
    Runs s d (path wire leaf dirs root) v := by
  induction cert with
  | @leafNode a t v mem eq =>
    rw [path]
    refine .lookup mem rfl ?_
    simp only [eq]
    exact .done _
  | @branch a t l r dir more v mem eq _ ih =>
    rw [path]
    refine .lookup mem rfl ?_
    cases dir
    · simp only [eq, (children l r).1]
      exact ih
    · simp only [eq, (children l r).2]
      exact ih

theorem bound_root (slots : ∀ a, s.inputs a = pointers (wire a))
    {d : List (Record X Digest)} {x : X} {dirs : List Bool} {root : Digest} {v : S}
    (binding : root ∈ s.inputs x)
    (cert : Opened wire leaf d dirs root v) :
    Runs s (slice s d x) (path wire leaf dirs root) v := by
  refine localize s wire leaf slots ?_ (decode_path s wire leaf cert)
  intro a ha he
  exact (mem_slice s).mpr (.root ha (.inl (he.symm ▸ binding)))

theorem nested_root (slots : ∀ a, s.inputs a = pointers (wire a))
    {d : List (Record X Digest)} {x : X} {dirs : List Bool} {root : Digest} {v : S}
    {a : Record X Digest} (ancestor : a ∈ slice s d x)
    (binding : root ∈ s.inputs a.1)
    (cert : Opened wire leaf d dirs root v) :
    Runs s (slice s d x) (path wire leaf dirs root) v :=
  Runs.grow s (bound_root s wire leaf slots binding cert) (subslice s ancestor)

/-- Different linked histories cannot authenticate incompatible
columns at the same path without a recorded collision. -/
theorem unique (slots : ∀ a, s.inputs a = pointers (wire a))
    {d : List (Record X Digest)} {x : X} {dirs : List Bool} {root : Digest} {u v : S}
    (fn : Functional d) (safe : ¬ s.Collides d) (binding : root ∈ s.inputs x)
    (left : Opened wire leaf d dirs root u)
    (right : Opened wire leaf d dirs root v) : u = v := by
  have sub := slice_sub s d x
  exact Runs.unique s fn safe (Runs.grow s (bound_root s wire leaf slots binding left) sub)
    (Runs.grow s (bound_root s wire leaf slots binding right) sub)

abbrev U32 := Fin 32 → Bool
abbrev U64 := Fin 64 → Bool

-- OBORO-VZP1, followed by little-endian source, height and column.
def vzp (source rows : U32) (i : U64) :=
  [79,66,79,82,79,45,86,90,80,49].flatMap (fun n : Nat =>
    (List.range 8).map (fun b => n.testBit b)) ++
    List.ofFn source ++ List.ofFn rows ++ List.ofFn i

private theorem vzp_length (source rows : U32) (i : U64) :
    (vzp source rows i).length = 208 := by
  simp only [vzp, List.length_append, List.length_ofFn]
  rfl

def zeroes : List Bool := List.replicate 304 false

def salted (source rows : U32) (i : U64) (salt : Digest) (cells : List Bool) :=
  vzp source rows i ++ (List.ofFn salt ++ (zeroes ++ cells))

/-- The decoder of canonical cells is separate. The 512 salt bits
are evidence for the leaf hash, not part of the column's value. -/
def leafValue (source rows : U32) (i : U64) (words : Nat) (decode : List Bool → Option S)
    (bits : List Bool) : Option S :=
  if bits.take 208 = vzp source rows i ∧ (bits.drop 720).take 304 = zeroes ∧
      bits.length = 1024 + 32*words then decode (bits.drop 1024)
  else none

theorem leaf_payload (source rows : U32) (i : U64) (salt : Digest)
    (words : Nat) (cells : List Bool) (size : cells.length = 32 * words)
    (decode : List Bool → Option S) :
    leafValue source rows i words decode (salted source rows i salt cells) = decode cells := by
  let pre := vzp source rows i
  let header := pre ++ List.ofFn salt
  have hp : pre.length = 208 := vzp_length _ _ _
  have hh : header.length = 720 := by
    unfold header
    rw [List.length_append, hp, List.length_ofFn]
  have hz : zeroes.length = 304 := List.length_replicate
  let data := salted source rows i salt cells
  have first : data.take 208 = pre := by
    rw [← hp]
    exact List.take_left (l₁ := pre) (l₂ := List.ofFn salt ++ (zeroes ++ cells))
  have layout : data = header ++ (zeroes ++ cells) := by
    simp only [data, salted, header, pre, List.append_assoc]
  have second : data.drop 720 = zeroes ++ cells := by rw [layout, ← hh, List.drop_left]
  have z : (data.drop 720).take 304 = zeroes := by rw [second, ← hz, List.take_left]
  have total : data.length = 1024 + 32 * words := by
    rw [layout, List.length_append, hh, List.length_append, hz, size, ← Nat.add_assoc]
  have body : data.drop 1024 = cells := by
    rw [show 1024 = 720 + 304 by decide, ← List.drop_drop, second, ← hz, List.drop_left]
  change leafValue source rows i words decode data = _
  unfold leafValue
  simp only [first, pre, z, total, body, and_self, ↓reduceIte]

end ReachableColumns
