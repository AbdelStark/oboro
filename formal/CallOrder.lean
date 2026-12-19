import AttemptReplay

/-! Recover accounting bins from a chronological receiver tape. A decision
    partitions the ordered physical occurrences, including repeated messages. -/
namespace CallOrder
open AttemptCounts
open FieldStream (Block Tape)
open ChallengeReplay (log fits)
open JointInputs (History)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

abbrev Source := Option (Fin 5)
abbrev Request := ByteArray × Block
abbrev Visit := Source × Request

structure Batch where
  accepted : Bool
  steps : List Visit

def bucket (k : Source) (xs : List Visit) : Tape :=
  xs.filterMap fun v => if v.1 = k then some v.2 else none

def bins (b : Batch) : Attempt :=
  ⟨b.accepted,bucket none b.steps,fun i => bucket (some i) b.steps⟩

def sequence (b : Batch) : Tape := b.steps.map Prod.snd

private theorem move {α : Type} {x : α} {l r s : List α}
    (h : r.Perm (x :: s)) : (l ++ r).Perm (x :: (l ++ s)) :=
  (h.append_left l).trans List.perm_middle

theorem partition (b : Batch) : (bins b).entries.Perm (sequence b) := by
  obtain ⟨flag,xs⟩ := b
  induction xs with
  | nil => simp [bins, Attempt.entries, sequence, bucket, List.ofFn_succ]
  | cons v xs ih =>
    obtain ⟨k,t⟩ := v
    refine List.Perm.trans ?_ (List.Perm.cons t ih)
    cases k with
    | none =>
      simp [bins, Attempt.entries, bucket, List.ofFn_succ]
    | some i =>
      fin_cases i <;>
        simp [bins, Attempt.entries, bucket, List.ofFn_succ, Fin.succ] <;>
        repeat' first | exact List.Perm.refl _ | apply move

def trace (setup : Tape) (xs : List Batch) : Tape :=
  setup ++ (xs.map sequence).flatten

theorem perm (setup : Tape) (xs : List Batch) :
    (tape setup (xs.map bins)).Perm (trace setup xs) := by
  unfold tape trace
  apply List.Perm.append_left
  induction xs with
  | nil => exact List.Perm.refl _
  | cons b xs ih =>
    simp only [List.map_cons,List.flatten_cons]
    exact (partition b).append ih

structure Witness (setup : Tape) (xs : List Batch) (u : History) : Prop where
  ok : check setup.length ((xs.map bins).map Attempt.report) = true
  room : fits (trace setup xs)
  covered : List.Sublist (log (trace setup xs)) u

variable {setup : Tape} {xs : List Batch} {u : History}

theorem recorded (seen : Witness setup xs u) : Recorded setup (xs.map bins) u := by
  refine ⟨seen.ok,?_,?_⟩
  · intro t h
    exact seen.room t ((perm setup xs).mem_iff.mp h)
  · unfold log
    exact ((perm setup xs).map _).subperm.trans seen.covered.subperm

theorem totalCalls (seen : Witness setup xs u) {adv : Nat} (h : adv ≤ 2^100) :
    adv + 2 + (trace setup xs).length ≤ HashDependencies.Calls ∧
    (trace setup xs).length ≤ u.length := by
  rw [← (perm setup xs).length_eq]
  exact paid (recorded seen) h

abbrev Span := Batch × History

def wall (ps : List Span) := (ps.map Prod.snd).flatten

def holds (ps : List Span) : Prop :=
  ∀ p ∈ ps, List.Sublist (log (sequence p.1)) p.2

private theorem pieces (xs : List Batch) {u : History}
    (seen : List.Sublist (log ((xs.map sequence).flatten)) u) :
    ∃ (ps : List Span) (rest : History),
      ps.map Prod.fst = xs ∧ u = wall ps ++ rest ∧ holds ps := by
  induction xs generalizing u with
  | nil => exact ⟨[],u,rfl,rfl,by simp [holds]⟩
  | cons b xs ih =>
    simp only [List.map_cons,List.flatten_cons,log,List.map_append] at seen
    obtain ⟨v,w,e,l,r⟩ := List.append_sublist_iff.mp seen
    obtain ⟨ps,tail,eq,parts,ok⟩ := ih r
    refine ⟨(b,v) :: ps,tail,?_,?_,?_⟩
    · simp only [List.map_cons,eq]
    · simp only [e,parts,wall,List.map_cons,List.flatten_cons,List.append_assoc]
    · intro p hp
      rcases List.mem_cons.mp hp with rfl|q
      · exact l
      · exact ok p q

/-- A single choice of disjoint segments works for all boundaries at once. -/
theorem split (seen : Witness setup xs u) :
    ∃ (first : History) (ps : List Span) (rest : History),
      ps.map Prod.fst = xs ∧ u = first ++ wall ps ++ rest ∧
      List.Sublist (log setup) first ∧ holds ps := by
  have s := seen.covered
  simp only [trace,log,List.map_append] at s
  obtain ⟨v,w,e,l,r⟩ := List.append_sublist_iff.mp s
  obtain ⟨ps,tail,eq,parts,ok⟩ := pieces xs r
  exact ⟨v,ps,tail,eq,by rw [e,parts,List.append_assoc],l,ok⟩

theorem spanOrder {ps : List Span} (ok : holds ps) :
    List.Sublist (log (((ps.map Prod.fst).map sequence).flatten)) (wall ps) := by
  induction ps with
  | nil => exact List.Sublist.slnil
  | cons p ps ih =>
    have h := ih (fun q hq => ok q (List.mem_cons_of_mem _ hq))
    simp only [List.map_cons,List.flatten_cons,log,List.map_append,wall]
    exact (ok p (List.mem_cons_self ..)).append h

theorem initialPart (seen : Witness setup xs u) {prior later : List Batch}
    (cut : xs = prior ++ later) {v : History}
    (before : List.Sublist (log (trace setup prior)) v) : Witness setup prior v := by
  subst xs
  refine ⟨?_,?_,before⟩
  · have c := seen.ok
    simp only [check,List.map_append,List.length_append,List.all_append,
      Bool.and_eq_true,decide_eq_true_eq] at c ⊢
    exact ⟨⟨c.1.1,by have := c.1.2; omega⟩,c.2.1⟩
  · intro t h
    apply seen.room t
    simp only [trace,List.map_append,List.flatten_append,List.mem_append] at h ⊢
    exact h.imp_right Or.inl

theorem segment (seen : Witness setup xs u) {left right : List Span} {v : History}
    (cut : (left ++ right).map Prod.fst = xs) (pre : List.Sublist (log setup) v)
    (ok : holds (left ++ right)) :
    Witness setup (left.map Prod.fst) (v ++ wall left) ∧
    List.Sublist (log (((right.map Prod.fst).map sequence).flatten)) (wall right) := by
  rw [List.map_append] at cut
  constructor
  · refine initialPart seen cut.symm ?_
    simp only [trace,log,List.map_append]
    exact pre.append (spanOrder (ps := left) (fun p h => ok p (List.mem_append_left _ h)))
  · exact spanOrder (fun p h => ok p (List.mem_append_right _ h))

end
end CallOrder
