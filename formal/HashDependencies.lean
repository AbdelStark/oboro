import Std

/-! A certificate uses records identified by digest or by chain output.
The database carries no insertion order. The proof bounds a single
insertion in terms of a hypothesis on the possible final answers. -/

namespace HashDependencies

variable {X Y : Type}
abbrev Record (X Y : Type) := X × Y

structure Layout (X Y : Type) where
  chain : X → Y → Y
  inputs : X → List Y
  previous : X → Y
  fiber : X → Y → List Y
  contains : ∀ x y, y ∈ fiber x (chain x y)

namespace Layout

variable (s : Layout X Y)
abbrev output (a : Record X Y) := s.chain a.1 a.2

def Reads (consumer : X) (producer : Record X Y) :=
  producer.2 ∈ s.inputs consumer ∨ s.output producer = s.previous consumer

def Alias (a b : Record X Y) :=
  a.1 ≠ b.1 ∧ (a.2 = b.2 ∨ s.output a = s.output b)

def Collides (d : List (Record X Y)) :=
  ∃ a ∈ d, ∃ b ∈ d, s.Alias a b

variable (mark : List (Record X Y) → X → Y → Prop)

/-- Every supporting record must feed another input or the final query.
The mark can use the entire support, including shared subgraphs. -/
def Possible (d : List (Record X Y)) (x : X) (y : Y) :=
  ∃ w ⊆ d, (∀ a ∈ w, s.Reads x a ∨ ∃ b ∈ w, s.Reads b.1 a) ∧ mark w x y

def Bad (d : List (Record X Y)) :=
  s.Collides d ∨ ∃ a ∈ d, s.Possible mark d a.1 a.2

end Layout

open Layout
variable (s : Layout X Y) (mark : List (Record X Y) → X → Y → Prop)

theorem persistent {d e : List (Record X Y)} (sub : d ⊆ e) :
    s.Bad mark d → s.Bad mark e := by
  rintro (⟨a, ha, b, hb, h⟩|⟨a, ha, w, hw, links, cert⟩)
  · exact .inl ⟨a, sub ha, b, sub hb, h⟩
  · exact .inr ⟨a, sub ha, w, fun _ mem => sub (hw mem), links, cert⟩

private def collisions (x : X) (a : Record X Y) : List Y :=
  a.2 :: s.fiber x (s.output a)

private def targets (x a : X) : List Y :=
  s.inputs a ++ s.fiber x (s.previous a)

private theorem covers_alias (x : X) {a : Record X Y} {y : Y}
    (h : s.Alias (x,y) a) : y ∈ collisions s x a := by
  rcases h.2 with eq|eq
  · exact List.mem_cons.mpr (.inl eq)
  · have e : s.chain x y = s.output a := eq
    exact List.mem_cons.mpr (.inr (e ▸ s.contains x y))

private theorem covers_reads (x a : X) {y : Y}
    (h : s.Reads a (x,y)) : y ∈ targets s x a := by
  rcases h with mem|eq
  · exact List.mem_append.mpr (.inl mem)
  · have e : s.chain x y = s.previous a := eq
    exact List.mem_append.mpr (.inr (e ▸ s.contains x y))

private theorem flat_bound {A : Type} (f : A → List Y) (n : Nat)
    (h : ∀ a, (f a).length ≤ n) (xs : List A) :
    (xs.flatMap f).length ≤ xs.length * n := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    have := h a
    rw [List.flatMap_cons, List.length_append, List.length_cons, Nat.succ_mul]
    omega

/-- Only the last query uses a progress bound. A delayed preimage
must hit a pointer even if it completes multiple commitments at once. -/
theorem transition (d : List (Record X Y)) (x : X) (B L : Nat)
    (pointers : ∀ a, (s.inputs a).length ≤ B)
    (fibers : ∀ v, (s.fiber x v).length ≤ L)
    (good : ¬ s.Bad mark d) (last : List Y)
    (rare : ∀ y, s.Possible mark d x y → y ∈ last) :
    ∃ excluded : List Y,
      excluded.length ≤ d.length * (1+L) + (d.length+1) * (B+L) + last.length ∧
      ∀ y, s.Bad mark ((x,y)::d) → y ∈ excluded := by
  let alias := d.flatMap (collisions s x)
  let links := (x :: d.map Prod.fst).flatMap (targets s x)
  refine ⟨alias ++ links ++ last, ?_, ?_⟩
  · have a : alias.length ≤ d.length * (1+L) := by
      apply flat_bound
      intro b
      unfold collisions
      rw [List.length_cons]
      have := fibers (s.output b)
      omega
    have b : links.length ≤ (d.length+1) * (B+L) := by
      have h := flat_bound (targets s x) (B+L) (by
        intro u
        unfold targets
        rw [List.length_append]
        exact Nat.add_le_add (pointers u) (fibers _)) (x :: d.map Prod.fst)
      simpa only [List.length_cons, List.length_map] using h
    rw [List.length_append, List.length_append]
    omega
  intro y h
  simp only [List.mem_append]
  rcases h with ⟨a, ha, b, hb, cl⟩ | ⟨a, ha, w, hw, reads, cert⟩
  · rcases List.mem_cons.mp ha with rfl|ha <;> rcases List.mem_cons.mp hb with rfl|hb
    · exact False.elim (cl.1 rfl)
    · exact .inl (.inl (List.mem_flatMap.mpr ⟨b, hb, covers_alias s x cl⟩))
    · have rev : s.Alias (x,y) a := ⟨Ne.symm cl.1, cl.2.imp Eq.symm Eq.symm⟩
      exact .inl (.inl (List.mem_flatMap.mpr ⟨a, ha, covers_alias s x rev⟩))
    · exact False.elim (good (.inl ⟨a, ha, b, hb, cl⟩))
  · by_cases used : (x,y) ∈ w
    · have incoming : ∃ b ∈ (x,y)::d, s.Reads b.1 (x,y) := by
        rcases reads _ used with h|⟨b, hb, h⟩
        · exact ⟨a, ha, h⟩
        · exact ⟨b, hw hb, h⟩
      obtain ⟨b, hb, h⟩ := incoming
      have mem : b.1 ∈ x :: d.map Prod.fst := List.mem_map_of_mem hb
      exact .inl (.inr (List.mem_flatMap.mpr ⟨b.1, mem, covers_reads s x _ h⟩))
    · have small : w ⊆ d := by
        intro b hb
        exact (List.mem_cons.mp (hw hb)).resolve_left (fun eq => used (eq ▸ hb))
      have old : s.Possible mark d a.1 a.2 := ⟨w, small, reads, cert⟩
      rcases List.mem_cons.mp ha with rfl|ha
      · exact .inr (rare y old)
      · exact False.elim (good (.inr ⟨a, ha, old⟩))

end HashDependencies
