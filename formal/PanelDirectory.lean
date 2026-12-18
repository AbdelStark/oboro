import PanelBindings
import ReceiverDirectory

/-! The receiver's session premise from byte events, external registration,
actual hash records and successful per-panel bit reads. -/
namespace PanelDirectory
open PanelStream (Tile Panel)
open PanelMessages (anchor same bytes context)
open PrefixStream (Request)
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key log fits)
open JointInputs (History Bytes)
open FrozenDecoder (Source Reading cohort)
open CanonicalPanels (Recorded)
open ReceiverPosition (Record)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

/-- Execute the bit and row checks against the reconstructed context.
The log supplies the hash answers separately. -/
inductive Reads (d : Tile) (s : Source) (db : History) :
    List Request → List Panel → List Record → Prop where
  | stop : Reads d s db [] [] []
  | next {e p es ps rs more}
      (read : ∀ item : Recorded s (anchor d) db (PrefixReplay.request e) (bytes d p),
        item.context = context d p → ReceiverPanel.Accepted item rs)
      (rest : Reads d s db es ps more) :
      Reads d s db (e::es) (p::ps) (rs++more)

variable {d : Tile} {s : Source} {db : History} {ps : List Panel} {es : List Request}
    {rs : List Record} {cs : List (List Reading)} {bs : List Bytes}
    {l t : Tape} {last : Block}

theorem panels (trace : Reads d s db es ps rs)
    (auth : List.Forall₂ (PanelBindings.entry d s db) es ps) :
    ReceiverDirectory.Panels s (anchor d) db
      (es.map PrefixReplay.request) (ps.map (bytes d)) rs := by
  induction trace with
  | stop => exact .stop
  | next read _ ih =>
    cases auth with
    | cons h tail =>
      obtain ⟨item,pin⟩ := h
      exact .next (item := item) (read item pin) (ih tail)

def groups (s : Source) (bs : List Bytes) := bs.map fun b => (cohort s b).getD []

theorem unique (reads : List.Forall₂ (fun b ys => cohort s b = some ys) bs cs) :
    cs = groups s bs := by
  induction reads with
  | nil => rfl
  | cons h _ ih =>
    rw [groups,List.map_cons,h,Option.getD_some,ih]
    rfl

theorem session (agree : same d s) (height : 1024 ≤ s.rows) (width : 4096 ≤ s.k)
    (valid : fits l) (ok : PanelStream.check d ps l = some (es,last,t))
    (room : fits (PanelStream.inputs d ps)) (seen : log (PanelStream.inputs d ps) ⊆ db)
    (trace : Reads d s db es ps rs) :
    ReceiverDirectory.Session s (anchor d) db (es.map PrefixReplay.request)
      (ps.map (bytes d)) rs (groups s (ps.map (bytes d))) := by
  have auth := (PanelBindings.checked agree valid ok room seen).1
  obtain ⟨_,_,_,head,_,_⟩ := PrefixReplay.checked valid (PanelStream.checked ok).1
  obtain ⟨cs,observed⟩ := ReceiverDirectory.session height width head (panels trace auth)
  rwa [← unique observed.read]

theorem atPanel {j : ℕ} {p : Panel} (whereAt : ps[j]? = some p) (i : ℕ) :
    PanelStream.messages d (i+j) p ⊆ PanelStream.calls d i ps := by
  induction ps generalizing i j with
  | nil => simp at whereAt
  | cons u us ih =>
    rw [PanelStream.calls]
    cases j with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at whereAt
      subst u
      exact List.subset_append_left _ _
    | succ j =>
      rw [List.getElem?_cons_succ] at whereAt
      rw [show i+j.succ = i+1+j by omega]
      exact List.Subset.trans (ih whereAt (i+1)) (List.subset_append_right _ _)

theorem bound {j : ℕ} {p : Panel} {ids : List ℕ}
    (valid : fits l) (ok : PanelStream.check d ps l = some (es,last,t))
    (room : fits (PanelStream.inputs d ps)) (seen : log (PanelStream.inputs d ps) ⊆ db)
    (whereAt : ps[j]? = some p)
    (pin : ∃ bs, EmbeddingPaths.Pin db (digest (PanelStream.reply d j)) bs ∧
      RequestBindings.decode bs = some ids) :
    d.replies[j/32]? = some (PanelStream.reply d j) ∧
    RequestBindings.Bound db (context d p) (digest d.registry) (digest (PanelStream.reply d j))
      d.slot d.offset (PanelMessages.index j) ids := by
  obtain ⟨start,five,_,link⟩ := PanelStream.checked ok
  have count : es.length = 160 := (PrefixReplay.checked valid start).choose_spec.2.2.2.1
  have length : es.length = ps.length := by
    clear * - link
    induction es generalizing ps with
    | nil =>
      cases ps with
      | nil => rfl
      | cons => contradiction
    | cons e es ih =>
      cases ps with
      | nil => contradiction
      | cons p ps =>
        rw [PanelStream.links,Bool.and_eq_true] at link
        exact congrArg Nat.succ (ih link.2)
  obtain ⟨live,_⟩ := List.getElem?_eq_some_iff.mp whereAt
  have sub : PanelStream.messages d j p ⊆ PanelStream.inputs d ps := by
    have parts := atPanel (d := d) whereAt 0
    rw [Nat.zero_add] at parts
    exact fun _ hx => List.mem_cons_of_mem _ (parts hx)
  refine ⟨PanelMessages.requests five (by omega),PanelMessages.bound pin
    (fun z hz => room z (sub hz)) ?_⟩
  exact List.Subset.trans (List.map_subset _ sub) seen

end
end PanelDirectory
