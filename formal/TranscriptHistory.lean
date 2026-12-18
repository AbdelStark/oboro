import ReachableColumns

/-! Framing and backward recovery for Transcript512. Ordinary calls
include the seed but omit the publicly expanded indices. The effective
output of that seed is the final state after the expansion. -/

namespace TranscriptHistory
open HashDependencies FieldPrefix

def u64 (n : Nat) := List.ofFn fun i : Fin 64 => n.testBit i.val

private theorem fixed {n : Nat} {f g : Fin n → Bool}
    (h : List.ofFn f = List.ofFn g) : f = g := by
  funext i
  have a : i.val < (List.ofFn f).length := by rw [List.length_ofFn]; exact i.isLt
  have b : i.val < (List.ofFn g).length := by rw [List.length_ofFn]; exact i.isLt
  have eq : (List.ofFn f)[i.val] = (List.ofFn g)[i.val] := by simp only [h]
  simpa only [List.getElem_ofFn] using eq

theorem counter {n m : Nat} (hn : n < 2 ^ 64) (hm : m < 2 ^ 64)
    (eq : u64 n = u64 m) : n = m := by
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases small : i < 64
  · exact congrFun (fixed eq) ⟨i, small⟩
  · have le : 2 ^ 64 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
    rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn le),
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hm le)]

def Valid (w : List Bool) := w.length = 8 * (w.length / 8) ∧ w.length / 8 < 2 ^ 64
def sized (w tail : List Bool) := u64 (w.length / 8) ++ (w ++ tail)

private theorem separate {w v r t : List Bool} (hw : Valid w) (hv : Valid v)
    (eq : sized w r = sized v t) : w = v ∧ r = t := by
  unfold sized at eq
  have same : (u64 (w.length / 8)).length = (u64 (v.length / 8)).length := by
    simp only [u64, List.length_ofFn]
  have count := counter hw.2 hv.2 (List.append_inj_left eq same)
  have size := hw.1.trans ((congrArg (8 * ·) count).trans hv.1.symm)
  have rest := List.append_inj_right eq same
  exact ⟨List.append_inj_left rest size, List.append_inj_right rest size⟩

structure Event where
  previous : Digest
  seq : Nat
  tag : List Bool
  label : List Bool
  data : List Bool

def Event.valid (m : Event) :=
  m.seq < 2 ^ 64 ∧ Valid m.tag ∧ Valid m.label ∧ Valid m.data

def Event.wire (m : Event) := List.ofFn m.previous ++
  (u64 m.seq ++ sized m.tag (sized m.label (sized m.data [])))

theorem previous (m : Event) : ReachableColumns.get m.wire 0 = m.previous := by
  have h := ReachableColumns.get_at 0 []
    (u64 m.seq ++ sized m.tag (sized m.label (sized m.data []))) rfl m.previous
  rw [List.nil_append] at h
  exact h

/-- All three lengths are in bytes, unlike the bit-list representation. -/
theorem injective {a b : Event} (ha : a.valid) (hb : b.valid)
    (h : a.wire = b.wire) : a = b := by
  unfold Event.wire at h
  have n : (List.ofFn a.previous).length = (List.ofFn b.previous).length := by
    simp only [List.length_ofFn]
  have pe := fixed (List.append_inj_left h n)
  have rest := List.append_inj_right h n
  have m : (u64 a.seq).length = (u64 b.seq).length := by simp only [u64, List.length_ofFn]
  have se := counter ha.1 hb.1 (List.append_inj_left rest m)
  obtain ⟨te, body⟩ := separate ha.2.1 hb.2.1 (List.append_inj_right rest m)
  obtain ⟨le, payload⟩ := separate ha.2.2.1 hb.2.2.1 body
  have de := (separate ha.2.2.2 hb.2.2.2 payload).1
  cases a; cases b
  simp_all only

variable {X P : Type}

abbrev Log (X : Type) := List (Record X Digest)

variable (s : Layout X Digest) (initial : X → Bool)

/-- Follow effective output pointers until initialization, then pass
the chronological log to the check of the event grammar. The final
event counter bounds the number of ordinary predecessors. -/
def backward (check : Log X → Decoder X Digest P) :
    Nat → X → Log X → Decoder X Digest P
  | 0, _, _ => .fail
  | fuel + 1, x, tail => .lookup (.chain (s.previous x)) fun a =>
      if initial a.1 then check (a :: tail) else backward check fuel a.1 (a :: tail)

inductive Prefix (d : Log X) : X → Log X → Prop where
  | first {a : Record X Digest} {x} :
      a ∈ d → s.output a = s.previous x → initial a.1 = true → Prefix d x [a]
  | more {a : Record X Digest} {x h} :
      a ∈ d → s.output a = s.previous x → initial a.1 = false →
      Prefix d a.1 h → Prefix d x (h ++ [a])

variable {s initial} {x : X} {d h : Log X} {fuel : Nat}

/-- Every ordinary event consumes at least one sequence number.
There may be a gap for the expanded hash calls. -/
theorem budget (seq : X → Nat) (path : Prefix s initial d x h)
    (strict : ∀ a ∈ h, seq a.1 < seq x)
    (ordered : h.Pairwise fun a b => seq a.1 < seq b.1) : h.length ≤ seq x := by
  induction path with
  | @first a x _ _ _ =>
    have := strict a (List.mem_singleton_self _)
    exact Nat.le_trans (Nat.succ_le_succ (Nat.zero_le _)) this
  | @more a x h _ _ _ _ ih =>
    have step := strict a (List.mem_append.mpr (.inr (List.mem_singleton_self _)))
    obtain ⟨prior, _, before⟩ := List.pairwise_append.mp ordered
    have le := ih (fun b hb => before b hb a (List.mem_singleton_self _)) prior
    rw [List.length_append]
    exact Nat.le_trans (Nat.succ_le_succ le) step

theorem visible (path : Prefix s initial d x h) : h ⊆ slice s d x := by
  induction path with
  | first mem ptr _ =>
    intro b hb
    obtain rfl := List.mem_singleton.mp hb
    exact (mem_slice s).mpr (.root mem (.inr ptr))
  | @more a x h mem ptr _ _ ih =>
    have root : a ∈ slice s d x := (mem_slice s).mpr (.root mem (.inr ptr))
    intro b hb
    rcases List.mem_append.mp hb with prev | last
    · exact subslice s root (ih prev)
    · exact (List.mem_singleton.mp last).symm ▸ root

theorem recover (path : Prefix s initial d x h) (bound : h.length ≤ fuel)
    {w : Log X} (sub : h ⊆ w)
    {check : Log X → Decoder X Digest P} {v : P} {tail : Log X}
    (ok : Runs s w (check (h ++ tail)) v) :
    Runs s w (backward s initial check fuel x tail) v := by
  induction path generalizing fuel tail with
  | @first a x _ ptr yes =>
    cases fuel with
    | zero => simp at bound
    | succ n =>
      rw [backward]
      refine .lookup (sub (List.mem_singleton_self a)) ptr ?_
      simpa only [yes, ↓reduceIte, List.cons_append, List.nil_append] using ok
  | @more a x h _ ptr no _ ih =>
    simp only [List.length_append, List.length_cons, List.length_nil] at bound
    cases fuel with
    | zero => omega
    | succ n =>
      rw [backward]
      refine .lookup (sub (List.mem_append.mpr (.inr (List.mem_singleton_self a)))) ptr ?_
      simp only [no, Bool.false_eq_true, ↓reduceIte]
      exact ih (by omega) (fun _ m => sub (List.mem_append.mpr (.inl m)))
        (by simpa only [List.append_assoc, List.cons_append, List.nil_append] using ok)

theorem resolved {check : Log X → Decoder X Digest P} {v : P} {tail : Log X}
    (run : Runs s d (backward s initial check fuel x tail) v) :
    ∃ h, Prefix s initial d x h ∧ h.length ≤ fuel ∧ Runs s d (check (h ++ tail)) v := by
  induction fuel generalizing x tail with
  | zero => rw [backward] at run; cases run
  | succ n ih =>
    rw [backward] at run
    cases run with
    | @lookup _ _ a _ mem ptr rest =>
      cases init : initial a.1 with
      | true =>
        simp only [init, ↓reduceIte] at rest
        exact ⟨[a], .first mem ptr init, Nat.succ_le_succ (Nat.zero_le _), rest⟩
      | false =>
        simp only [init, Bool.false_eq_true, ↓reduceIte] at rest
        obtain ⟨h, p, bound, ok⟩ := ih rest
        refine ⟨h ++ [a], .more mem ptr init p, ?_, ?_⟩
        · rw [List.length_append]; exact Nat.succ_le_succ bound
        · simpa only [List.append_assoc, List.cons_append, List.nil_append] using ok

/-- An unrelated component cannot give a second history for the same
state, even if a different limit on the walk was used. -/
theorem unique (fn : Functional d) (safe : ¬ s.Collides d)
    {k : Log X} (left : Prefix s initial d x h) (right : Prefix s initial d x k) : h = k := by
  let check := fun z : Log X => (Decoder.done z : Decoder X Digest (Log X))
  have read (z : Log X) (p : Prefix s initial d x z) (n : z.length ≤ h.length + k.length) :
      Runs s d (backward s initial check (h.length + k.length) x []) z := by
    refine recover p n (fun _ m => slice_sub s d x (visible p m)) ?_
    rw [List.append_nil]
    exact .done _
  exact Runs.unique s fn safe (read h left (by omega)) (read k right (by omega))

open ReachableColumns in
/-- A commitment within any recovered event can supply the root
for an authenticated column. -/
theorem column {S : Type} (wire : X → List Bool) (leaf : X → Option S)
    (slots : ∀ a, s.inputs a = pointers (wire a)) (path : Prefix s initial d x h)
    {a : Record X Digest} (member : a ∈ h) {root : Digest} (link : root ∈ s.inputs a.1)
    {dirs : List Bool} {v : S} (cert : Opened wire leaf d dirs root v) :
    Runs s (slice s d x) (ReachableColumns.path wire leaf dirs root) v :=
  nested_root s wire leaf slots (visible path member) link cert

end TranscriptHistory

#print axioms TranscriptHistory.injective
#print axioms TranscriptHistory.unique
#print axioms TranscriptHistory.resolved
