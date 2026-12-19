import SessionSchedule

/-! Restrict to actual visits, without expanding repeated use into extra queries. -/
namespace SharedSelection
open OracleAddress HashDependencies
open CallOrder
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open JointInputs (History)
open TileInputs (Tile model)
open SessionInputs (Files Pins Entries)
open SessionScan (Reports collect)
open ModelInputs (Data weights)
open CausalReceipt (Proposal Output)
open QueryStream (Hash)
open MeasuredStep EnrollmentCut
open SessionSchedule (Book Paid Mark)
open Cslib Cslib.Quantum Cslib.Crypto.QROM
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1800000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

open AttemptReplay (oracle)
open ReceiptSchedule (native)
open SelectedEntry (isolated)
variable {W : Type} [Fintype W]

structure Chosen (s : Book) (xs : List Mark) (setup : Tape) (v : Batch)
    (base : Tape) (w : Batch) : Prop where
  before : base.Sublist setup
  booked : base.Perm (PaidSelection.upfront s.bill)
  steps : w.steps.Sublist v.steps
  status : w.accepted = v.accepted
  pins : (bins w).pins = (bins v).pins
  billed : native w = xs.map Prod.snd

theorem choose {s : Book} {xs : List Mark} {setup : Tape} {v : Batch}
    (paid : Paid s setup v xs) : ∃ base w, Chosen s xs setup v base w := by
  obtain ⟨base,paidSetup,sub⟩ := paid.first
  obtain ⟨steps,ordered,pins,same⟩ := PaidSelection.keep (xs := v.steps) paid.sub
  exact ⟨base,⟨v.accepted,steps⟩,sub,paidSetup,ordered,rfl,pins,same⟩

theorem earlier {s : Book} {xs : List Mark} {setup base : Tape} {v w : Batch}
    (c : Chosen s xs setup v base w) (vs : List Batch) :
    (base ++ sequence w).Sublist (CallOrder.trace setup (vs ++ [v])) := by
  simp only [CallOrder.trace,List.map_append,List.map_singleton,List.flatten_append,
    List.flatten_cons,List.flatten_nil,List.append_nil]
  exact c.before.append ((c.steps.map Prod.snd).trans (List.sublist_append_right ..))

theorem assemble {s : Book} {marks : List Mark} {setup base : Tape} {v u : Batch}
    (cut : Chosen s marks setup v base u) {hash : Hash} {files : WeightRows.Files}
    (complete : SessionEntry.Complete files hash (isolated base u) base u)
    {a : Files} {p : Pins} {h : a.registry.size = 569653} {w : Data}
    {inv : Block} {salt : ℕ → Block} {proposals : Fin 336 → Proposal} {xs : Fin 336 → Output}
    {entries : Entries} {ids : Fin 5 → List ℕ}
    {rs : Reports a p (weights w) h (isolated base u) (tiles xs) hash}
    (same : weights w = files) (pin : s.bill.setup = enrollment hash a p h w inv salt)
    (parts : Parts hash a p h w inv salt (isolated base u) setup v proposals xs entries ids rs) :
    v.accepted = true ∧ CausalReceipt.register hash a p h w inv (isolated base u) salt proposals =
      some (xs,⟨tiles xs,entries,ids,rs⟩) := by
  have booked : (enrollment hash a p h w inv salt).Subperm base := by
    rw [← pin]
    exact (List.sublist_append_left ..).subperm.trans cut.booked.symm.subperm
  have now : EnrollmentCut.pins u (requests a p) = true := by
    simpa only [EnrollmentCut.pins,cut.pins,cut.status] using parts.now
  have ok := complete.2.2.2 a p h w inv salt proposals xs entries ids rs same
    ⟨booked,now,parts.embedding,parts.modelOK,parts.header,parts.issue,parts.tile,parts.exactCalls⟩
  exact ⟨cut.status.symm.trans ok.1,ok.2⟩

def Local (files : WeightRows.Files) (h : Address → Digest)
    (t : Branch Calls) (b : MeasurementBit.Tags Calls)
    (base : List (MeasuredStep.Read Calls)) (prior : List (Invocation Calls))
    (current : Invocation Calls) (n : ℕ) : Prop :=
  let setup := base.map (answer t)
  let v := batch t current
  let done := log (trace setup (prior.map (batch t) ++ [v]))
  ∀ (book : Book) (marks : List Mark), Paid book setup v marks →
    (∃ front w, Chosen book marks setup v front w) ∧
    marks.length + 1053050 = (PaidSelection.localCalls book.bill).length ∧
    marks.length ≤ (native v).length ∧
    ∀ front w, Chosen book marks setup v front w →
      (isolated front w).Sublist done ∧ (isolated front w).Sublist (past t b n) ∧
      (∀ i, (ReceiptSchedule.receipt (book.bill.plans i)).Subperm (native w)) ∧
      SessionEntry.Complete files (oracle h) (isolated front w) front w

def Failed (files : WeightRows.Files) (h : Address → Digest)
    (t : Branch Calls) (b : MeasurementBit.Tags Calls) : Prop :=
  ∃ base prior current later n, MeasuredStep.check t b base (prior ++ [current]) later n = true ∧
    ¬ (SessionEntry.Outcome files h t b base prior current later n ∧
      Local files h t b base prior current n)

variable (w0 : W) (take : Interleaved.Plan Address Digest W Calls)
    (g : Interleaved.Work Address Digest W Calls) (h : Address → Digest)

theorem included {t : Branch Calls} {b : MeasurementBit.Tags Calls}
    (live : Interleaved.state initial w0 take g h Calls t b ≠ 0)
    {files : WeightRows.Files} (bad : Failed files h t b) :
    FixedModel.Failed files (Interleaved.log t b) := by
  obtain ⟨base,prior,v,later,n,pass,loss⟩ := bad
  by_contra good
  refine loss ⟨?_,?_⟩
  · by_contra missed
    exact good (SessionEntry.included w0 take g h live ⟨base,prior,v,later,n,pass,missed⟩)
  · intro book marks paid
    refine ⟨choose paid,(SessionSchedule.charge paid).1,(SessionSchedule.charge paid).2.2,?_⟩
    intro front w picked
    have old := (temporal (checked pass)).1.covered
    rw [List.map_append,List.map_singleton] at old
    have pos := (earlier picked (prior.map (batch t))).map
      (fun (x,y) => (ChallengeReplay.key x,digest y))
    have before := pos.trans old
    have first : (past t b n).Sublist (Interleaved.log t b) := inside
    have right : FixedModel.Correct files (isolated front w) :=
      Classical.byContradiction fun err => good ⟨_,(before.trans first).subset,err⟩
    have each (i : Fin 336) : (ReceiptSchedule.receipt (book.bill.plans i)).Subperm (native w) := by
      rw [picked.billed]
      exact SessionSchedule.covered paid i
    refine ⟨pos,before,each,SessionEntry.complete (vs := []) right ?_⟩
    simpa only [trace,List.nil_append,List.map_singleton,List.flatten_cons,List.flatten_nil,
      List.append_nil,isolated] using (List.Subset.refl (isolated front w))

open Classical in
def mass (files : WeightRows.Files) : ℝ :=
  ∑ z : Branch Calls × MeasurementBit.Tags Calls,
    if Failed files h z.1 z.2 then ‖Interleaved.state initial w0 take g h Calls z.1 z.2‖^2 else 0

open Classical in
theorem bound (files : WeightRows.Files) :
    (𝔼 k : Address → Digest, mass w0 take g k files) < 1 / 2^179 := by
  refine lt_of_le_of_lt ?_ (FixedModel.bound files w0 take g)
  apply Finset.expect_le_expect
  intro k _
  unfold mass Interleaved.probability
  apply Finset.sum_le_sum
  intro z _
  split
  next bad =>
    by_cases zero : Interleaved.state initial w0 take g k Calls z.1 z.2 = 0
    · simp [zero]
    · rw [ite_eq_left (included w0 take g k zero bad)]
  next => split <;> first | exact sq_nonneg _ | exact le_rfl

end
end SharedSelection
