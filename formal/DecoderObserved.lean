import DecoderEntry
import EmbeddingReplay

/-! On a recorded session, run the graph from the path parser's
rows. Build the trace directly from the accepted answers and
the 512 predictions following the caller's prompt. -/
namespace DecoderObserved
open ArchiveSession (Program Trace)
open ArchiveTape (Session Answer)
open FrozenDecoder (Source)
open CausalEvaluation (Edge)
open QueryStream (Hash replay)
open ChallengeReplay (log)
open FieldStream (Tape)
open JointInputs (History)
open FrozenRelease (token)
open DecoderEntry (start divide feedback)
open Bf16Grid (exponent)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {src : Fin 336 → Source} {db : History}
    {s : Session src db} {R H : Type} {n : ℕ} {p : Program s n R H}
    {b : Fin 5} {parts : List ByteArray} {hash : Hash}

structure Scan (R H : Type) where
  input : List (List R)
  paths : Tape
  output : List (List R)
  states : List H
  queries : List (Edge × ℕ)

def run (p : Program s n R H) (hash : Hash) (b : Fin 5) (parts : List ByteArray)
    (us : List ℕ) : Option (Scan R H) := by
  classical
  exact do
    let (xs,t) ← start hash (BarrierChain.block (ModelImage.embeddingRoot s.x))
      (s.tokens b) parts p.init
    let (some (ys,ts),qs) ← ArchiveReplay.play (ArchiveReplay.batch p.steps p.fresh xs) us
      | none
    if feedback (s.tokens b) (ys.flatten.map (token p.logits)) = true ∧
        ∀ r ∈ ys.flatten.drop 511, ∀ i, exponent (p.logits r i) ≠ 255 then
      some ⟨xs,t,ys,ts,qs⟩
    else none

variable {us : List ℕ} {a : Scan R H}

theorem fields (ok : run p hash b parts us = some a) :
    start hash (BarrierChain.block (ModelImage.embeddingRoot s.x)) (s.tokens b) parts p.init =
      some (a.input,a.paths) ∧
    ArchiveReplay.play (ArchiveReplay.batch p.steps p.fresh a.input) us =
      some (some (a.output,a.states),a.queries) ∧
    feedback (s.tokens b) (a.output.flatten.map (token p.logits)) = true ∧
    ∀ r ∈ a.output.flatten.drop 511, ∀ i, exponent (p.logits r i) ≠ 255 := by
  unfold run at ok
  simp only [bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨xs,t⟩,h,⟨z,qs⟩,e,good⟩ := ok
  rcases z with _ | ⟨ys,ts⟩
  · cases good
  dsimp only at good
  split at good
  · rename_i pass
    cases good
    exact ⟨h,e,pass⟩
  · cases good

theorem answers {ids : List ℕ} {ys : List R} {win : R → ℕ}
    (pass : feedback ids (ys.map win) = true) (h : 511 < ids.length) :
    ys.length = 1023 ∧ ReplyFeedback.Feedback win (ids.take 511) ids[511] (ids.drop 512) ys := by
  have ⟨n,k,_⟩ := DecoderEntry.suffix.mp pass
  rw [List.length_map] at k
  have split : ids.take 511 ++ ids[511] :: ids.drop 512 = ids := by
    conv => rhs; rw [← List.take_append_drop 511 ids,List.drop_eq_getElem_cons h]
  refine ⟨k,fun i hi => ?_⟩
  rw [split,List.length_dropLast,n,List.length_take]
  refine ⟨by omega,fun lo => ?_⟩
  rw [DecoderEntry.atPosition pass i (by omega),List.getElem?_map,List.getElem?_eq_getElem hi]
  rfl

theorem trace (ok : run p hash b parts us = some a)
    (seen : log a.paths ⊆ db) (checked : ∀ q ∈ a.queries, Answer s b q.1 q.2) :
    parts.length = 1023 ∧ a.paths.length = 18414 ∧ replay hash a.paths = true ∧
    a.input.map List.length = List.replicate 31 32 ++ [31] ∧
    ∃ tr : Trace s p b, tr.input = a.input ∧ tr.output = a.output ∧
      tr.ts = a.states ∧ tr.pre = (s.tokens b).take 511 ∧
      tr.reply = (s.tokens b).drop 512 ∧ tr.observed.trace = a.queries := by
  obtain ⟨entry,ev,fb,finite⟩ := fields ok
  obtain ⟨rows,parsed,inputs⟩ := DecoderEntry.entered entry
  obtain ⟨len,k,played,read⟩ := EmbeddingReplay.reply s b parsed seen
  have n := (ArchiveTape.request s b).1
  have pos : 511 < (s.tokens b).length := by omega
  have split : (s.tokens b).take 511 ++ (s.tokens b)[511] :: (s.tokens b).drop 512 =
      s.tokens b := by
    conv => rhs; rw [← List.take_append_drop 511 (s.tokens b),List.drop_eq_getElem_cons pos]
  have pre : ((s.tokens b).take 511).length = 511 := by rw [List.length_take,n]; rfl
  have grouped : a.input.map List.length = List.replicate 31 32 ++ [31] := by
    rw [inputs]
    apply DecoderEntry.sizes
    rw [List.length_zipWith,← read.length_eq,List.length_dropLast,n]
    rfl
  obtain ⟨size,feed⟩ := answers fb pos
  have beginRows : a.input.flatten = List.zipWith p.init (s.tokens b).dropLast rows := by
    rw [inputs,DecoderEntry.ordered]
  let tr : Trace s p b :=
    ⟨(s.tokens b).take 511,(s.tokens b)[511],(s.tokens b).drop 512,split,pre,
      rows,read,a.input,beginRows,a.states,a.output,⟨us,a.queries,ev,checked⟩,
      size,finite,feed⟩
  exact ⟨len,k,played,grouped,tr,rfl,rfl,rfl,rfl,rfl,rfl⟩

end
end DecoderObserved
