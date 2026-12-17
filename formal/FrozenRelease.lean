import CanonicalPanels

/-! One statement about errors on the original list of recorded calls.
The stripes may depend on every earlier answer. -/
namespace FrozenRelease
open OracleAddress HashDependencies
open JointInputs (History)
open FrozenDecoder (Source fromBytes)
open EmbeddingPaths (Row Checked Registered)
open GroupReplay (complete Groups Stripe)
open ReplyFeedback (start Feedback)
open LowestWinner (accepted lowest widened exp32)
open Bf16Grid (Word value exponent)
open ReceiptLog (calls Bad)
open LoggedOracle (Gate Inputs selected firstSlot saved)
open Cslib Cslib.Crypto.QROM Cslib.Quantum
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {W R H : Type} {tape : History} {src : Fin 336 → Source} {ids : IndexedParser.SourceId}

abbrev Vocabulary (n : ℕ) := Fin (n+1)

variable {n : ℕ}

def token (logits : R → Vocabulary n → Word) (r : R) := (lowest (logits r)).val

/-- All memberships use the original log. A row is supplied by
ReceiptLog.row for every allowed restriction to ordinary calls. -/
structure Run (src : Fin 336 → Source) (ids : IndexedParser.SourceId)
    (tape : History) (n : ℕ) (R H : Type) where
  root : Digest
  w : ℕ → Row
  weights : Registered tape root w
  pre : List ℕ
  last : ℕ
  reply : List ℕ
  promptSize : pre.length = 511
  replySize : reply.length = 512
  words : List Row
  read : List.Forall₂ (Checked tape root) (pre ++ last::reply).dropLast words
  init : ℕ → Row → R
  input : List (List R)
  beginRows : input.flatten = List.zipWith init (pre ++ last::reply).dropLast words
  steps : List (Stripe R H)
  hs : List H
  ts : List H
  output : List (List R)
  checked : ∀ db, OrdinaryCalls.Keeps tape db → db ⊆ tape → Functional tape →
    ¬ AuthenticatedGraph.Alias tape →
    Groups ids (fromBytes src) tape db steps hs input output ts
  size : output.flatten.length = 1023
  logits : R → Vocabulary n → Word
  finite : ∀ r ∈ output.flatten.drop 511, ∀ i, exponent (logits r i) ≠ 255
  feedback : Feedback (token logits) pre last reply output.flatten

def Result (run : Run src ids tape n R H) :=
  complete run.steps (start run.init run.w ∘ token run.logits) run.hs
    (run.pre.map (start run.init run.w)) (start run.init run.w run.last) 512 =
    some (run.output.flatten,run.ts) ∧
  List.Forall₂ (fun id r => ∃ k : Vocabulary n, id = k.val ∧ ∀ j,
    exp32 (widened (run.logits r j)) ≠ 255 ∧
    value (run.logits r j) ≤ value (run.logits r k) ∧
    (value (run.logits r k) = value (run.logits r j) → k ≤ j))
    run.reply (run.output.flatten.drop 511)

theorem replay (safe : HistorySupport.Safe ids (fromBytes src) tape)
    (run : Run src ids tape n R H) : Result run := by
  obtain ⟨fn,clean,db,keep,sub,consistent,correct⟩ := safe
  have rows : List.Forall₂ (Checked db run.root)
      (run.pre ++ run.last::run.reply).dropLast run.words :=
    run.read.imp fun _ _ h => OrdinaryCalls.checked keep h
  have ev := run.checked db keep sub fn clean
  have size : run.output.flatten.length = run.pre.length + run.reply.length := by
    rw [run.size,run.promptSize,run.replySize]
  have release := ReplyFeedback.verified correct consistent
    (OrdinaryCalls.registered keep run.weights) rows run.init run.beginRows ev size run.feedback
  have picks := release.1
  have serial := release.2
  rw [run.promptSize] at picks
  rw [run.replySize] at serial
  refine ⟨serial,LowestWinner.replies (n := n) run.logits (token run.logits) _ _ picks ?_⟩
  intro r hr
  refine ⟨lowest (run.logits r),?_,rfl⟩
  unfold accepted
  rw [ite_eq_left (run.finite r hr)]

theorem ordered (a : Inputs W)
    (fn : Functional (calls a))
    (ok : ¬ AuthenticatedGraph.win ids (fromBytes src) a)
    (run : Run src ids (calls a) n R H) : Result run :=
  replay (HistorySupport.support a fn ok) run

def Error (src : Fin 336 → Source) (ids : IndexedParser.SourceId) (tape : History) :=
  Bad src ids tape ∨
    (∃ v xs ys, EmbeddingPaths.Pin tape v xs ∧ EmbeddingPaths.Pin tape v ys ∧ xs ≠ ys) ∨
    ∃ (R H : Type) (run : Run src ids tape 128255 R H), ¬ Result run

theorem sound (safe : HistorySupport.Safe ids (fromBytes src) tape) :
    ¬ Error src ids tape := by
  rintro (raw | ⟨_,_,_,x,y,ne⟩ | ⟨_,_,run,bad⟩)
  · exact ReceiptLog.sound safe raw
  · exact ne (EmbeddingPaths.pinned safe.2.1 x y)
  · exact bad (replay safe run)

theorem correct (a : Inputs W)
    (fn : Functional (calls a))
    (ok : ¬ AuthenticatedGraph.win ids (fromBytes src) a) :
    ¬ Error src ids (calls a) :=
  sound (HistorySupport.support a fn ok)

open Classical in
theorem bound [Fintype W] (src : Fin 336 → Source) (ids : IndexedParser.SourceId)
    (keep : Fin Calls → W → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls) :
    (𝔼 h : Address → Digest,
      Expose.chance (LoggedOracle.program (selected keep) initial work gates)
        (fun a => Error src ids (calls a)) h) < 1 / 2^179 := by
  exact ReceiptLog.bound_of src ids (Error src ids) correct keep work gates

end
end FrozenRelease
