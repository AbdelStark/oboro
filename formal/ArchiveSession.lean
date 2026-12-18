import ArchiveReplay

/-! Fixed 5 × (512 + 512). One shared program and a separate
initial history for each fresh run. The file pins are independent
of both the projected-answer stream and the prover. -/
namespace ArchiveSession
open OracleAddress HashDependencies
open JointInputs (History)
open FrozenDecoder (Source fromBytes)
open EmbeddingPaths (Row Checked Registered)
open ModelImage (embeddingRoot route)
open ArchiveTape (Session)
open ArchiveReplay (Observed)
open FrozenRelease (Vocabulary token Run Result)
open GroupReplay (Stripe)
open ReplyFeedback (Feedback)
open Bf16Grid (Word exponent)
open ReceiptLog (calls)
open LoggedOracle (Gate Inputs selected)
open Cslib Cslib.Crypto.QROM Cslib.Quantum
open scoped BigOperators
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {src : Fin 336 → Source} {tape : History} {W R H : Type} {n : ℕ}
    {s : Session src tape} {b : Fin 5}

structure Program (s : Session src tape) (n : ℕ) (R H : Type) where
  w : ℕ → Row
  weights : Registered tape (embeddingRoot s.x) w
  init : ℕ → Row → R
  steps : List (Stripe R H)
  fresh : List H
  logits : R → Vocabulary n → Word

structure Trace (s : Session src tape) (p : Program s n R H) (b : Fin 5) where
  pre : List ℕ
  last : ℕ
  reply : List ℕ
  split : pre ++ last::reply = s.tokens b
  promptSize : pre.length = 511
  words : List Row
  read : List.Forall₂ (Checked tape (embeddingRoot s.x)) (s.tokens b).dropLast words
  input : List (List R)
  beginRows : input.flatten = List.zipWith p.init (s.tokens b).dropLast words
  ts : List H
  output : List (List R)
  observed : Observed s b p.steps p.fresh input output ts
  size : output.flatten.length = 1023
  finite : ∀ r ∈ output.flatten.drop 511, ∀ i, exponent (p.logits r i) ≠ 255
  feedback : Feedback (token p.logits) pre last reply output.flatten

variable {p : Program s n R H}

theorem size (a : Trace s p b) :
    a.reply.length = 512 ∧ a.words.length = 1023 ∧ a.input.flatten.length = 1023 := by
  have n := (ArchiveTape.request s b).1
  have l := congrArg List.length a.split
  rw [List.length_append,List.length_cons,a.promptSize,n] at l
  have w := a.read.length_eq
  rw [List.length_dropLast,n] at w
  rw [a.beginRows,List.length_zipWith,List.length_dropLast,n]
  omega

def run (a : Trace s p b) : Run src route tape n R H where
  root := embeddingRoot s.x
  w := p.w
  weights := p.weights
  pre := a.pre
  last := a.last
  reply := a.reply
  promptSize := a.promptSize
  replySize := (size a).1
  words := a.words
  read := by rw [a.split]; exact a.read
  init := p.init
  input := a.input
  beginRows := by rw [a.split]; exact a.beginRows
  steps := p.steps
  hs := p.fresh
  ts := a.ts
  output := a.output
  checked := fun _ => ArchiveReplay.restrict a.observed
  size := a.size
  logits := p.logits
  finite := a.finite
  feedback := a.feedback

/-- A common conclusion for the five session traces. -/
def Audit (s : Session src tape) (p : Program s n R H)
    (traces : ∀ b, Trace s p b) :=
  CatalogWire.select s.data = CatalogRows.compute src ∧
  (∀ b, Result (run (traces b))) ∧
  (∀ b (t : Session src tape), s.inv = t.inv → s.req b = t.req b →
    s.files = t.files ∧ s.tokens b = t.tokens b) ∧
  ∀ t b g i, ∃ item : ArchiveTape.Item s t b g i,
    RequestBindings.Bound tape item.item.context s.m (s.req b) (ModelImage.slot (TileMap.locate t))
        (ModelImage.atRow (TileMap.locate t)) g (s.tokens b) ∧
      (s.panels t)[FrozenDecoder.ordinal (PositionOrder.position b g i)]? = some item.reading ∧
      ∀ other : ArchiveTape.Item s t b g i, item.packet = other.packet ∧ item.reading = other.reading

theorem ordered {p : Program s 128255 R H}
    (clean : ¬ FrozenRelease.Error src route tape) (traces : ∀ b, Trace s p b) :
    Audit s p traces := by
  have safe : ¬ AuthenticatedGraph.Alias tape := fun h => clean (.inl (.inl h))
  refine ⟨ArchiveTape.catalog s safe,?_,fun _ t => ArchiveTape.same s t safe,
    ArchiveTape.covered s safe⟩
  intro b
  by_contra bad
  exact clean (.inr (.inr ⟨R,H,run (traces b),bad⟩))

def Error (src : Fin 336 → Source) (tape : History) :=
  ReceiptLog.Bad src route tape ∨
    ∃ (s : Session src tape) (R H : Type) (p : Program s 128255 R H)
      (traces : ∀ b, Trace s p b), ¬ Audit s p traces

theorem sound (safe : HistorySupport.Safe route (fromBytes src) tape) :
    ¬ Error src tape := by
  have clean := FrozenRelease.sound safe
  rintro (raw | ⟨_,_,_,_,traces,bad⟩)
  · exact clean (.inl raw)
  · exact bad (ordered clean traces)

theorem correct (a : Inputs W) (fn : Functional (calls a))
    (ok : ¬ AuthenticatedGraph.win route (fromBytes src) a) :
    ¬ Error src (calls a) :=
  sound (HistorySupport.support a fn ok)

open Classical in
theorem bound [Fintype W] (src : Fin 336 → Source)
    (keep : Fin Calls → W → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls) :
    (𝔼 h : Address → Digest,
      Expose.chance (LoggedOracle.program (selected keep) initial work gates)
        (fun a => Error src (calls a)) h) < 1 / 2^179 := by
  exact ReceiptLog.bound_of src route (Error src) correct keep work gates

end
end ArchiveSession
