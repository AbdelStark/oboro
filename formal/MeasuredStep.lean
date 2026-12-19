import DecisionCut

/-! Read full answers from the measured slots of one oracle branch. -/
namespace MeasuredStep
open OracleAddress
open CallOrder
open FieldStream (Block Tape)
open ChallengeReplay (log fits key)
open JointInputs (History)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

open HashDependencies (Digest)
open ChallengeFrames (digest)
variable {q : ℕ}

abbrev Branch (q : ℕ) := LoggedOracle.Tape Address Digest q

structure Read (q : ℕ) where
  step : Fin q
  raw : ByteArray

variable (t : Branch q) (b : MeasurementBit.Tags q)

def answer (r : Read q) : Request :=
  (r.raw,BarrierChain.block (t r.step).2)

def hit (r : Read q) : Prop :=
  Interleaved.measured r.step b = true ∧ r.raw.size < 2^64 ∧
  (t r.step).1 = key r.raw

def entry (i : Fin q) : Option (Address × Digest) :=
  if Interleaved.measured i b then some (t i) else none

def portion (p : Fin q → Bool) : History :=
  ((List.finRange q).filter p).filterMap (entry t b)

variable {t b}

theorem agrees {r : Read q} (ok : hit t b r) :
    entry t b r.step = some (key (answer t r).1,digest (answer t r).2) ∧
    OracleAddress.wire (t r.step).1 = WireOctets.view r.raw := by
  obtain ⟨sel,len,same⟩ := ok
  constructor
  · simp [entry,sel,answer,BarrierChain.decoded,← same]
  · rw [same,ChallengeReplay.at_key len]

theorem within {rs : List (Read q)} (ok : ∀ r ∈ rs, hit t b r) :
    fits (rs.map (answer t)) := by
  intro x hx
  obtain ⟨r,h,rfl⟩ := List.mem_map.mp hx
  exact (ok r h).2.1

theorem ordered {rs : List (Read q)} {p : Fin q → Bool}
    (sorted : (rs.map Read.step).Pairwise (· < ·)) (ok : ∀ r ∈ rs, hit t b r)
    (part : ∀ r ∈ rs, p r.step = true) :
    (log (rs.map (answer t))).Sublist (portion t b p) := by
  have nodup : (rs.map Read.step).Nodup := sorted.imp (fun h => ne_of_lt h)
  have ss : rs.map Read.step ⊆ (List.finRange q).filter p := by
    intro i hi
    obtain ⟨r,h,rfl⟩ := List.mem_map.mp hi
    exact List.mem_filter.mpr ⟨List.mem_finRange _,part r h⟩
  have sl := List.sublist_of_subperm_of_pairwise (nodup.subperm ss) sorted
    ((List.pairwise_lt_finRange q).filter p)
  have eq : (rs.map Read.step).filterMap (entry t b) = log (rs.map (answer t)) := by
    rw [List.filterMap_map,log,List.map_map,← List.filterMap_eq_map]
    exact List.filterMap_congr rfl fun r h => (agrees (ok r h)).1
  rw [← eq]
  exact sl.filterMap (entry t b)

theorem inside {p : Fin q → Bool} : (portion t b p).Sublist (Interleaved.log t b) :=
  List.filter_sublist.filterMap (entry t b)

structure Invocation (q : ℕ) where
  accepted : Bool
  steps : List (Source × Read q)

def Invocation.calls (v : Invocation q) := v.steps.map Prod.snd

def batch (t : Branch q) (v : Invocation q) : Batch :=
  ⟨v.accepted,v.steps.map fun w => (w.1,answer t w.2)⟩

def requests (vs : List (Invocation q)) := (vs.map Invocation.calls).flatten

theorem issued (t : Branch q) (vs : List (Invocation q)) :
    ((vs.map (batch t)).map sequence).flatten = (requests vs).map (answer t) := by
  induction vs with
  | nil => rfl
  | cons v vs ih =>
    simp only [requests,List.map_cons,List.flatten_cons,List.map_append] at *
    rw [ih]
    simp [CallOrder.sequence,batch,Invocation.calls,Function.comp_def]

theorem history (t : Branch q) (base : List (Read q)) (vs : List (Invocation q)) :
    trace (base.map (answer t)) (vs.map (batch t)) =
      (base ++ requests vs).map (answer t) := by
  rw [trace,issued,List.map_append]

/-- The selected prefix must spend the calls in its own time window.
    The exclusive cutoff also rules out borrowing from a later attempt. -/
structure Cut (t : Branch q) (b : MeasurementBit.Tags q) (base : List (Read q))
    (prior later : List (Invocation q)) (n : ℕ) : Prop where
  limit : n ≤ q
  budget : AttemptCounts.check base.length
    ((((prior ++ later).map (batch t)).map bins).map AttemptCounts.Attempt.report) = true
  early : ∀ r ∈ base ++ requests prior, r.step.val < n
  late : ∀ r ∈ requests later, n ≤ r.step.val
  sorted : ((base ++ requests prior ++ requests later).map Read.step).Pairwise (· < ·)
  ok : ∀ r ∈ base ++ requests prior ++ requests later, hit t b r

variable {base : List (Read q)} {prior later : List (Invocation q)} {n : ℕ}

theorem full (c : Cut t b base prior later n) :
    Witness (base.map (answer t)) ((prior ++ later).map (batch t)) (Interleaved.log t b) := by
  have eq : base ++ requests (prior ++ later) = base ++ requests prior ++ requests later := by
    simp [requests]
  constructor
  · simpa only [List.length_map] using c.budget
  · rw [history,eq]
    exact within c.ok
  · rw [history,eq]
    exact (ordered (p := fun _ => true) c.sorted c.ok (fun _ _ => rfl)).trans inside

def past (t : Branch q) (b : MeasurementBit.Tags q) (n : ℕ) :=
  portion t b (fun i => decide (i.val < n))

def future (t : Branch q) (b : MeasurementBit.Tags q) (n : ℕ) :=
  portion t b (fun i => decide (n ≤ i.val))

theorem temporal (c : Cut t b base prior later n) :
    Witness (base.map (answer t)) (prior.map (batch t)) (past t b n) ∧
    (log (((later.map (batch t)).map sequence).flatten)).Sublist (future t b n) := by
  have s := c.sorted
  rw [List.map_append,List.pairwise_append] at s
  constructor
  · refine initialPart (full c) (List.map_append ..) ?_
    rw [history]
    exact ordered s.1 (fun r h => c.ok r (List.mem_append_left _ h))
      (fun r h => decide_eq_true (c.early r h))
  · rw [issued]
    exact ordered s.2.1 (fun r h => c.ok r (List.mem_append_right _ h))
      (fun r h => decide_eq_true (c.late r h))

private theorem splitTimes (n : ℕ) {l : List (Fin q)} (s : l.Pairwise (· < ·)) :
    l.filter (fun i => decide (i.val < n)) ++ l.filter (fun i => decide (n ≤ i.val)) = l := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [List.pairwise_cons] at s
    by_cases h : i.val < n
    · simp [h,Nat.not_le.mpr h,ih s.2]
    · have he : l.filter (fun j => decide (j.val < n)) = [] := by
        apply List.filter_eq_nil_iff.mpr
        intro j hj
        have lt : i.val < j.val := s.1 j hj
        simp [show ¬ j.val < n by omega]
      have ht := ih s.2
      rw [he,List.nil_append] at ht
      simp [h,Nat.le_of_not_lt h,he,ht]

theorem clock (t : Branch q) (b : MeasurementBit.Tags q) (n : ℕ) :
    past t b n ++ future t b n = Interleaved.log t b := by
  unfold past future portion
  rw [← List.filterMap_append,splitTimes n (List.pairwise_lt_finRange q)]
  rfl

def scan (t : Branch q) (b : MeasurementBit.Tags q) (hi : ℕ) :
    ℕ → List (Read q) → Bool
  | lo,[] => decide (lo ≤ hi)
  | lo,r::rs =>
    decide (lo ≤ r.step.val ∧ r.step.val < hi) && Interleaved.measured r.step b &&
    decide (r.raw.size < 2^64 ∧ (t r.step).1 = key r.raw) &&
    scan t b hi (r.step.val+1) rs

theorem scanned {lo hi : ℕ} {rs : List (Read q)} (pass : scan t b hi lo rs = true) :
    (rs.map Read.step).Pairwise (· < ·) ∧
    ∀ r ∈ rs, lo ≤ r.step.val ∧ r.step.val < hi ∧ hit t b r := by
  induction rs generalizing lo with
  | nil => simp
  | cons r rs ih =>
    simp only [scan,Bool.and_eq_true,decide_eq_true_eq] at pass
    obtain ⟨⟨⟨⟨lower,higher⟩,meas⟩,matchKey⟩,tail⟩ := pass
    obtain ⟨s,a⟩ := ih tail
    constructor
    · rw [List.map_cons,List.pairwise_cons]
      refine ⟨?_,s⟩
      intro i h
      obtain ⟨x,hx,rfl⟩ := List.mem_map.mp h
      exact (a x hx).1
    · intro x hx
      rcases List.mem_cons.mp hx with e|m
      · subst x
        exact ⟨lower,higher,meas,matchKey⟩
      · exact ⟨lower.trans ((Nat.le_succ _).trans (a x m).1),(a x m).2⟩

def check (t : Branch q) (b : MeasurementBit.Tags q) (base : List (Read q))
    (prior later : List (Invocation q)) (n : ℕ) : Bool :=
  decide (n ≤ q) && AttemptCounts.check base.length
    ((((prior ++ later).map (batch t)).map bins).map AttemptCounts.Attempt.report) &&
  scan t b n 0 (base ++ requests prior) && scan t b q n (requests later)

theorem checked (ok : check t b base prior later n = true) : Cut t b base prior later n := by
  simp only [check,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨limit,budget⟩,early⟩,late⟩ := ok
  obtain ⟨s,a⟩ := scanned early
  obtain ⟨u,z⟩ := scanned late
  refine ⟨limit,budget,fun r h => (a r h).2.1,fun r h => (z r h).1,?_,?_⟩
  · rw [List.map_append,List.pairwise_append]
    refine ⟨s,u,?_⟩
    intro i hi j hj
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hi
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hj
    exact Nat.lt_of_lt_of_le (a x hx).2.1 (z y hy).1
  · intro r hr
    exact (List.mem_append.mp hr).elim (fun h => (a r h).2.2) (fun h => (z r h).2.2)

end
end MeasuredStep
